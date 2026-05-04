"""Metrics: aggregate CaseRunRecords into per-skill confusion matrix + rates with CIs.

Each (case, repetition) record is treated as an independent trial. Records
with errors are excluded from the confusion matrix and reported separately
in ``SkillMetrics.error_count`` so a low precision/recall can be distinguished
from an artifact of process failures.

Confidence intervals use the Wilson score method, which is more accurate than
the normal-approximation (Wald) interval — especially near proportions of 0 or
1 and with small ``n``. Only 95% confidence is supported in v1.
"""

import logging
import math
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from skill_eval.dataset import Category
    from skill_eval.orchestrator import CaseRunRecord

logger = logging.getLogger(__name__)

# z-score for a 95% two-sided confidence interval = Phi^-1(0.975).
# Hardcoded to avoid pulling in scipy for a single constant.
_Z_95 = 1.959963984540054


class Rate(BaseModel):
    """A binomial proportion with its Wilson 95% confidence interval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    ci_lower: float
    ci_upper: float
    numerator: int
    denominator: int


class SkillMetrics(BaseModel):
    """Aggregated metrics for one skill across all its records.

    Confusion-matrix counts and rates are computed only over successful
    runs (``error is None``). ``error_count`` reports how many additional
    runs failed.

    Rates are ``None`` when their denominator is 0 (e.g., no negatives in
    the dataset for that category, or all runs errored). Callers must handle
    the ``None`` case explicitly rather than silently coercing to 0.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    skill: str
    total_runs: int
    error_count: int

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

    accuracy: Rate | None
    precision: Rate | None
    recall: Rate | None
    f1: float | None

    positive_invoke: Rate | None
    easy_negative_invoke: Rate | None
    hard_negative_invoke: Rate | None


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Wilson 95% confidence interval for a binomial proportion.

    The Wilson score interval is more accurate than the Wald interval near
    extremes (proportions close to 0 or 1) and with small ``n``.

    Args:
        successes: Number of successes (must satisfy ``0 <= successes <= trials``).
        trials: Total trials (must be ``> 0``).

    Returns:
        ``(lower, upper)`` bounds, both clamped to ``[0, 1]``.

    Raises:
        ValueError: ``trials <= 0``, ``successes < 0``, or ``successes > trials``.
    """
    if trials <= 0:
        msg = f"trials must be > 0, got {trials}"
        raise ValueError(msg)
    if successes < 0 or successes > trials:
        msg = f"successes ({successes}) must be in [0, {trials}]"
        raise ValueError(msg)

    z = _Z_95
    n = trials
    p_hat = successes / n
    z_sq = z * z

    denominator = 1 + z_sq / n
    center = p_hat + z_sq / (2 * n)
    margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z_sq / (4 * n * n))

    lower = (center - margin) / denominator
    upper = (center + margin) / denominator

    # The endpoints are mathematically exact (e.g. lower == 0 when successes == 0)
    # but `sqrt` introduces ~1e-18 float drift; snap to the exact value.
    if successes == 0:
        lower = 0.0
    if successes == trials:
        upper = 1.0

    # Clamp: Wilson is analytically within [0, 1] but interior float math may drift.
    return (max(0.0, lower), min(1.0, upper))


def is_record_correct(record: CaseRunRecord) -> bool | None:
    """Return whether ``record`` matches its expected outcome.

    A record is *correct* iff the skill firing matches ``case.should_invoke``.
    Returns ``None`` for errored runs (no actual outcome to compare against).
    Records where the wrong skill fired count as "did not fire" for the target,
    and so are incorrect when a positive outcome was expected.

    Use this when you need a single per-record correctness flag (e.g., for the
    ``correct`` column in raw output, or for filtering failures in a notebook).
    """
    if record.result.error is not None:
        return None
    expected = record.case.should_invoke
    actual = record.result.invoked and record.result.invoked_skill == record.case.skill
    return expected == actual


def compute_skill_metrics(records: list[CaseRunRecord], skill: str) -> SkillMetrics:
    """Aggregate records for one skill into a SkillMetrics summary.

    Records whose ``case.skill`` differs from ``skill`` are silently filtered
    out — useful when ``records`` contains a mix of skills (e.g., a multi-skill
    eval run feeding several per-skill summaries).

    Args:
        records: All CaseRunRecord instances from an Orchestrator run.
        skill: The skill to compute metrics for.

    Returns:
        SkillMetrics with confusion matrix counts, derived rates with Wilson
        95% CIs, and per-category invoke rates.
    """
    relevant = [r for r in records if r.case.skill == skill]
    errored = [r for r in relevant if r.result.error is not None]
    successful = [r for r in relevant if r.result.error is None]

    tp = fp = tn = fn = 0
    for r in successful:
        expected = r.case.should_invoke
        actual = r.result.invoked and r.result.invoked_skill == skill
        if expected and actual:
            tp += 1
        elif expected:
            fn += 1
        elif actual:
            fp += 1
        else:
            tn += 1

    successful_count = len(successful)
    metrics = SkillMetrics(
        skill=skill,
        total_runs=len(relevant),
        error_count=len(errored),
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        accuracy=_safe_rate(tp + tn, successful_count),
        precision=_safe_rate(tp, tp + fp),
        recall=_safe_rate(tp, tp + fn),
        f1=_safe_f1(tp, fp, fn),
        positive_invoke=_invoke_rate(successful, "positive", skill),
        easy_negative_invoke=_invoke_rate(successful, "easy_negative", skill),
        hard_negative_invoke=_invoke_rate(successful, "hard_negative", skill),
    )
    logger.debug(
        "Computed metrics for skill %s: total=%d successful=%d errored=%d",
        skill,
        metrics.total_runs,
        successful_count,
        metrics.error_count,
    )
    return metrics


def compute_metrics(records: list[CaseRunRecord]) -> list[SkillMetrics]:
    """Compute SkillMetrics for every unique skill present in ``records``.

    Returns metrics in skill-name-sorted order for stable output.
    """
    skills = sorted({r.case.skill for r in records})
    return [compute_skill_metrics(records, s) for s in skills]


def _safe_rate(numerator: int, denominator: int) -> Rate | None:
    """Build a Rate with Wilson CI, returning None if denominator is 0."""
    if denominator == 0:
        return None
    lower, upper = wilson_interval(numerator, denominator)
    return Rate(
        value=numerator / denominator,
        ci_lower=lower,
        ci_upper=upper,
        numerator=numerator,
        denominator=denominator,
    )


def _safe_f1(tp: int, fp: int, fn: int) -> float | None:
    """Compute F1 directly from confusion matrix counts.

    Computed from raw counts (not from precision.value * recall.value) so F1
    is well-defined even when precision or recall is None due to a zero
    denominator in their respective formulas.
    """
    denom = 2 * tp + fp + fn
    if denom == 0:
        return None
    return 2 * tp / denom


def _invoke_rate(
    successful: list[CaseRunRecord], category: Category, skill: str
) -> Rate | None:
    """Invoke rate for records in a given category (None if no records in category)."""
    in_category = [r for r in successful if r.case.category == category]
    if not in_category:
        return None
    invoked = sum(
        1 for r in in_category if r.result.invoked and r.result.invoked_skill == skill
    )
    return _safe_rate(invoked, len(in_category))
