"""Tests for skill_eval.orchestrator: parallel case execution with N reps + retry."""

import asyncio
from typing import TYPE_CHECKING

from skill_eval.dataset import EvalCase
from skill_eval.orchestrator import Orchestrator
from skill_eval.runner import RunResult

if TYPE_CHECKING:
    from pathlib import Path


# ---------- helpers ----------


def _ok_result() -> RunResult:
    return RunResult(
        invoked=False,
        invoked_skill=None,
        available_skills=[],
        duration_ms=100,
        cost_usd=0.01,
        error=None,
    )


def _err_result(error: str) -> RunResult:
    return RunResult(
        invoked=False,
        invoked_skill=None,
        available_skills=[],
        duration_ms=None,
        cost_usd=None,
        error=error,
    )


def _case(prompt: str = "x") -> EvalCase:
    return EvalCase(prompt=prompt, skill="placeholder", category="positive")


# ---------- core orchestration ----------


async def test_runs_each_case_n_times(tmp_path: Path) -> None:
    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        return _ok_result()

    orch = Orchestrator(fake_run, repetitions=3, concurrency=2)
    records = await orch.run_all([_case("a"), _case("b")], tmp_path)
    assert len(records) == 6  # 2 cases x 3 reps


async def test_records_have_correct_case_and_repetition(tmp_path: Path) -> None:
    case_a = _case("a")
    case_b = _case("b")

    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        return _ok_result()

    orch = Orchestrator(fake_run, repetitions=2, concurrency=2)
    records = await orch.run_all([case_a, case_b], tmp_path)

    a_records = [r for r in records if r.case == case_a]
    b_records = [r for r in records if r.case == case_b]
    assert len(a_records) == 2
    assert len(b_records) == 2
    assert sorted(r.repetition for r in a_records) == [1, 2]
    assert sorted(r.repetition for r in b_records) == [1, 2]


async def test_concurrency_cap_is_respected(tmp_path: Path) -> None:
    current = 0
    max_seen = 0

    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        nonlocal current, max_seen
        current += 1
        max_seen = max(max_seen, current)
        # Sleep so other tasks have a chance to accumulate against the semaphore.
        await asyncio.sleep(0.01)
        current -= 1
        return _ok_result()

    orch = Orchestrator(fake_run, repetitions=3, concurrency=2)
    cases = [_case(f"c{i}") for i in range(5)]  # 15 total tasks
    await orch.run_all(cases, tmp_path)
    assert max_seen <= 2


# ---------- retry behavior ----------


async def test_retries_on_rate_limit_error_then_succeeds(tmp_path: Path) -> None:
    call_count = 0

    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _err_result("rate limit hit")
        return _ok_result()

    orch = Orchestrator(
        fake_run,
        repetitions=1,
        concurrency=1,
        max_retries=3,
        retry_initial_delay=0.0,
    )
    records = await orch.run_all([_case()], tmp_path)
    assert call_count == 2  # initial + 1 retry
    assert records[0].result.error is None


async def test_gives_up_after_max_retries_exhausted(tmp_path: Path) -> None:
    call_count = 0

    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        nonlocal call_count
        call_count += 1
        return _err_result("rate limit always")

    orch = Orchestrator(
        fake_run,
        repetitions=1,
        concurrency=1,
        max_retries=3,
        retry_initial_delay=0.0,
    )
    records = await orch.run_all([_case()], tmp_path)
    assert call_count == 4  # initial + 3 retries
    assert records[0].result.error == "rate limit always"


async def test_non_retryable_errors_do_not_retry(tmp_path: Path) -> None:
    call_count = 0

    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        nonlocal call_count
        call_count += 1
        return _err_result("some other error")

    orch = Orchestrator(
        fake_run,
        repetitions=1,
        concurrency=1,
        max_retries=3,
        retry_initial_delay=0.0,
    )
    records = await orch.run_all([_case()], tmp_path)
    assert call_count == 1
    assert records[0].result.error == "some other error"


# ---------- robustness ----------


async def test_unexpected_exceptions_are_caught_and_recorded(tmp_path: Path) -> None:
    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        msg = "boom"
        raise RuntimeError(msg)

    orch = Orchestrator(fake_run, repetitions=1, concurrency=1)
    records = await orch.run_all([_case()], tmp_path)
    assert len(records) == 1
    assert records[0].result.error is not None
    assert "boom" in records[0].result.error


async def test_empty_case_list_returns_empty(tmp_path: Path) -> None:
    async def fake_run(prompt: str, cwd: Path) -> RunResult:
        return _ok_result()

    orch = Orchestrator(fake_run, repetitions=3, concurrency=2)
    records = await orch.run_all([], tmp_path)
    assert records == []
