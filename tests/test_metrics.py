"""Tests for skill_eval.metrics: confusion matrix, Wilson 95% CI, derived rates."""

import pytest

from skill_eval.dataset import Category, EvalCase
from skill_eval.metrics import (
    compute_metrics,
    compute_skill_metrics,
    is_record_correct,
    wilson_interval,
)
from skill_eval.orchestrator import CaseRunRecord
from skill_eval.runner import RunResult

# ---------- helpers ----------


def _case(skill: str = "X", category: Category = "positive") -> EvalCase:
    return EvalCase(prompt="x", skill=skill, category=category)


def _record(
    case: EvalCase,
    *,
    invoked: bool = False,
    invoked_skill: str | None = None,
    error: str | None = None,
) -> CaseRunRecord:
    return CaseRunRecord(
        case=case,
        repetition=1,
        result=RunResult(
            invoked=invoked,
            invoked_skill=invoked_skill,
            available_skills=[],
            duration_ms=100 if error is None else None,
            cost_usd=0.01 if error is None else None,
            error=error,
        ),
    )


# ---------- wilson_interval ----------


@pytest.mark.parametrize(
    ("successes", "trials", "lower", "upper"),
    [
        # Reference values computed against the published Wilson formula
        # using z = 1.959963984540054 (= Phi^-1(0.975)).
        (50, 100, 0.40383, 0.59617),
        (10, 100, 0.05522, 0.17436),
        (90, 100, 0.82564, 0.94478),
        (1, 1, 0.20654, 1.00000),
    ],
)
def test_wilson_interval_textbook_values(
    successes: int, trials: int, lower: float, upper: float
) -> None:
    actual_lower, actual_upper = wilson_interval(successes, trials)
    assert actual_lower == pytest.approx(lower, abs=0.001)
    assert actual_upper == pytest.approx(upper, abs=0.001)


def test_wilson_interval_zero_successes_has_zero_lower_bound() -> None:
    lower, upper = wilson_interval(0, 100)
    assert lower == 0.0
    assert upper > 0.0


def test_wilson_interval_all_successes_has_unit_upper_bound() -> None:
    lower, upper = wilson_interval(100, 100)
    assert upper == 1.0
    assert lower < 1.0


@pytest.mark.parametrize(
    ("successes", "trials"),
    [
        (0, 0),    # zero trials
        (-1, 10),  # negative successes
        (11, 10),  # successes > trials
    ],
)
def test_wilson_interval_raises_on_invalid_input(successes: int, trials: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, trials)


# ---------- compute_skill_metrics: confusion matrix ----------


def test_confusion_matrix_counts() -> None:
    case_pos = _case("X", "positive")
    case_neg = _case("X", "easy_negative")
    records = [
        # 2 TP: positive case, X invoked
        _record(case_pos, invoked=True, invoked_skill="X"),
        _record(case_pos, invoked=True, invoked_skill="X"),
        # 1 FN: positive case, no invocation
        _record(case_pos, invoked=False),
        # 1 TN: negative case, no invocation
        _record(case_neg, invoked=False),
        # 1 FP: negative case, X invoked
        _record(case_neg, invoked=True, invoked_skill="X"),
    ]
    m = compute_skill_metrics(records, "X")
    assert m.true_positives == 2
    assert m.false_positives == 1
    assert m.true_negatives == 1
    assert m.false_negatives == 1


def test_derived_rates_are_correct() -> None:
    """With TP=4, FP=1, TN=4, FN=1: accuracy=8/10, precision=4/5, recall=4/5, F1=4/5."""
    case_pos = _case("X", "positive")
    case_neg = _case("X", "easy_negative")
    records = (
        [_record(case_pos, invoked=True, invoked_skill="X") for _ in range(4)]
        + [_record(case_pos, invoked=False)]  # FN
        + [_record(case_neg, invoked=False) for _ in range(4)]
        + [_record(case_neg, invoked=True, invoked_skill="X")]  # FP
    )
    m = compute_skill_metrics(records, "X")
    assert m.accuracy is not None
    assert m.accuracy.value == pytest.approx(0.8)
    assert m.precision is not None
    assert m.precision.value == pytest.approx(0.8)
    assert m.recall is not None
    assert m.recall.value == pytest.approx(0.8)
    assert m.f1 == pytest.approx(0.8)


# ---------- compute_skill_metrics: errors and filtering ----------


def test_errored_runs_excluded_from_confusion_matrix() -> None:
    case = _case("X", "positive")
    records = [
        _record(case, invoked=True, invoked_skill="X"),  # successful TP
        _record(case, error="rate limit hit"),  # errored, not in CM
    ]
    m = compute_skill_metrics(records, "X")
    assert m.true_positives == 1
    assert m.false_positives == 0
    assert m.true_negatives == 0
    assert m.false_negatives == 0
    assert m.error_count == 1
    assert m.total_runs == 2


def test_filters_records_by_skill() -> None:
    case_x = _case("X", "positive")
    case_y = _case("Y", "positive")
    records = [
        _record(case_x, invoked=True, invoked_skill="X"),
        _record(case_y, invoked=True, invoked_skill="Y"),
    ]
    m = compute_skill_metrics(records, "X")
    assert m.total_runs == 1  # only the X record
    assert m.true_positives == 1


# ---------- compute_skill_metrics: stratification ----------


def test_per_category_invoke_rates_are_correct() -> None:
    pos = _case("X", "positive")
    easy = _case("X", "easy_negative")
    hard = _case("X", "hard_negative")
    records = [
        # positives: 2 invoked, 1 not → invoke rate 2/3
        _record(pos, invoked=True, invoked_skill="X"),
        _record(pos, invoked=True, invoked_skill="X"),
        _record(pos, invoked=False),
        # easy negatives: 0 invoked, 4 not → invoke rate 0/4
        _record(easy, invoked=False),
        _record(easy, invoked=False),
        _record(easy, invoked=False),
        _record(easy, invoked=False),
        # hard negatives: 1 invoked, 3 not → invoke rate 1/4
        _record(hard, invoked=True, invoked_skill="X"),
        _record(hard, invoked=False),
        _record(hard, invoked=False),
        _record(hard, invoked=False),
    ]
    m = compute_skill_metrics(records, "X")
    assert m.positive_invoke is not None
    assert m.positive_invoke.numerator == 2
    assert m.positive_invoke.denominator == 3
    assert m.easy_negative_invoke is not None
    assert m.easy_negative_invoke.numerator == 0
    assert m.easy_negative_invoke.denominator == 4
    assert m.hard_negative_invoke is not None
    assert m.hard_negative_invoke.numerator == 1
    assert m.hard_negative_invoke.denominator == 4


def test_wrong_skill_invocation_is_fn_for_target() -> None:
    """Claude invoked skill Y when X was expected: still counts as 'X did not fire' (FN)."""
    case_pos_x = _case("X", "positive")
    record = _record(case_pos_x, invoked=True, invoked_skill="Y")
    m = compute_skill_metrics([record], "X")
    assert m.true_positives == 0
    assert m.false_negatives == 1


# ---------- compute_skill_metrics: edge cases ----------


def test_rates_are_none_when_denominator_is_zero() -> None:
    """All-errored input → no successful runs → all rates undefined."""
    case = _case("X", "positive")
    records = [_record(case, error="rate limit") for _ in range(3)]
    m = compute_skill_metrics(records, "X")
    assert m.error_count == 3
    assert m.accuracy is None
    assert m.precision is None
    assert m.recall is None
    assert m.f1 is None
    assert m.positive_invoke is None
    assert m.easy_negative_invoke is None
    assert m.hard_negative_invoke is None


# ---------- compute_metrics convenience wrapper ----------


def test_compute_metrics_returns_one_entry_per_unique_skill() -> None:
    records = [
        _record(_case("X", "positive"), invoked=True, invoked_skill="X"),
        _record(_case("Y", "positive"), invoked=True, invoked_skill="Y"),
        _record(_case("X", "positive"), invoked=True, invoked_skill="X"),
    ]
    metrics = compute_metrics(records)
    skills = sorted(m.skill for m in metrics)
    assert skills == ["X", "Y"]


# ---------- is_record_correct ----------


def test_is_record_correct_true_positive() -> None:
    record = _record(_case("X", "positive"), invoked=True, invoked_skill="X")
    assert is_record_correct(record) is True


def test_is_record_correct_true_negative() -> None:
    record = _record(_case("X", "easy_negative"), invoked=False)
    assert is_record_correct(record) is True


def test_is_record_correct_false_positive() -> None:
    record = _record(_case("X", "easy_negative"), invoked=True, invoked_skill="X")
    assert is_record_correct(record) is False


def test_is_record_correct_false_negative_no_invocation() -> None:
    record = _record(_case("X", "positive"), invoked=False)
    assert is_record_correct(record) is False


def test_is_record_correct_false_negative_wrong_skill() -> None:
    """Claude invoked Y when X was expected: still counts as 'X didn't fire' = incorrect."""
    record = _record(_case("X", "positive"), invoked=True, invoked_skill="Y")
    assert is_record_correct(record) is False


def test_is_record_correct_returns_none_for_errored_run() -> None:
    record = _record(_case("X", "positive"), error="rate limit hit")
    assert is_record_correct(record) is None
