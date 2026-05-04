"""Orchestrator: parallel case execution with N repetitions and rate-limit retry.

Composes a run callable (typically :meth:`~skill_eval.runner.Runner.run`) with
a concurrency cap, N repetitions per case, and exponential-backoff retry on
retryable failures. Each ``(case, repetition)`` pair becomes one
:class:`CaseRunRecord`; downstream metrics aggregate the records into per-skill
confusion matrices and confidence intervals.
"""

import asyncio
import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

# EvalCase is used as a pydantic field annotation; pydantic introspects it at
# class-creation time via get_type_hints(), so it must be a runtime import.
from skill_eval.dataset import EvalCase  # noqa: TC001
from skill_eval.runner import RunResult

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

logger = logging.getLogger(__name__)

# Substrings (case-insensitive) that mark a RunResult.error as retryable.
# When the runner gains explicit rate-limit detection, its error message will
# include one of these tokens and retry will Just Work.
_RETRYABLE_ERROR_PATTERNS = ("rate limit", "rate_limit")


class CaseRunRecord(BaseModel):
    """One execution of one case at one repetition.

    Records are produced one per ``(case, repetition)`` by
    :meth:`Orchestrator.run_all`. Frozen so they can be safely shared across
    later analysis stages without defensive copying.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    case: EvalCase
    repetition: int
    result: RunResult


# Type alias for the run callable the orchestrator drives. In production this is
# ``Runner(...).run``; tests pass any matching async function.
type RunCaseFn = Callable[[str, Path], Awaitable[RunResult]]


class Orchestrator:
    """Drives a :data:`RunCaseFn` across many cases with concurrency, repetition, and retry.

    Args:
        run_case: Async callable invoked once per attempt.
        repetitions: Number of times each case is run (default ``3``).
        concurrency: Maximum concurrent in-flight ``run_case`` calls
            (default ``4``).
        max_retries: Number of retries on retryable errors (default ``3``);
            total attempts per repetition = ``max_retries + 1``.
        retry_initial_delay: Seconds to sleep before the first retry; doubles
            (or whatever ``retry_backoff_factor`` is) on each subsequent retry.
        retry_backoff_factor: Multiplier applied to the delay between retries
            (default ``2.0``).

    Raises:
        ValueError: ``repetitions < 1``, ``concurrency < 1``, or
            ``max_retries < 0``.
    """

    def __init__(
        self,
        run_case: RunCaseFn,
        *,
        repetitions: int = 3,
        concurrency: int = 4,
        max_retries: int = 3,
        retry_initial_delay: float = 1.0,
        retry_backoff_factor: float = 2.0,
    ) -> None:
        if repetitions < 1:
            msg = f"repetitions must be >= 1, got {repetitions}"
            raise ValueError(msg)
        if concurrency < 1:
            msg = f"concurrency must be >= 1, got {concurrency}"
            raise ValueError(msg)
        if max_retries < 0:
            msg = f"max_retries must be >= 0, got {max_retries}"
            raise ValueError(msg)

        self._run_case = run_case
        self._repetitions = repetitions
        self._concurrency = concurrency
        self._max_retries = max_retries
        self._retry_initial_delay = retry_initial_delay
        self._retry_backoff_factor = retry_backoff_factor
        # Per-run-all progress; reset in run_all. Single-event-loop assumption
        # makes the increment race-free (no preemption between Python statements).
        self._completed: int = 0
        self._total: int = 0

    async def run_all(self, cases: list[EvalCase], cwd: Path) -> list[CaseRunRecord]:
        """Run every ``(case, repetition)`` in parallel under the concurrency cap.

        Records are returned in submission order: ``cases[0]`` rep 1, ``cases[0]``
        rep 2, ..., ``cases[0]`` rep N, ``cases[1]`` rep 1, ...
        """
        self._total = len(cases) * self._repetitions
        self._completed = 0
        logger.info(
            "Starting orchestrator: %d cases x %d repetitions = %d runs (concurrency=%d)",
            len(cases),
            self._repetitions,
            self._total,
            self._concurrency,
        )
        # Semaphore is created here, not in __init__, so the orchestrator can
        # be reused across event loops without binding to a stale loop.
        semaphore = asyncio.Semaphore(self._concurrency)
        tasks = [
            self._run_one(case, repetition, cwd, semaphore)
            for case in cases
            for repetition in range(1, self._repetitions + 1)
        ]
        records = await asyncio.gather(*tasks)
        logger.info("Orchestrator complete: %d records collected", len(records))
        return records

    async def _run_one(
        self,
        case: EvalCase,
        repetition: int,
        cwd: Path,
        semaphore: asyncio.Semaphore,
    ) -> CaseRunRecord:
        async with semaphore:
            try:
                result = await self._run_with_retry(case.prompt, cwd)
            except Exception as exc:
                # Catch broadly: a single bad case must not poison the whole
                # eval (we may have hundreds in flight). CancelledError is a
                # BaseException and is correctly NOT caught here.
                logger.exception("Unexpected error during run_case")
                result = RunResult(
                    invoked=False,
                    invoked_skill=None,
                    available_skills=[],
                    duration_ms=None,
                    cost_usd=None,
                    error=f"unexpected error: {exc}",
                )
        self._completed += 1
        prompt_preview = case.prompt if len(case.prompt) <= 60 else case.prompt[:60] + "..."
        logger.info(
            "[%d/%d] %s invoked=%s | %s",
            self._completed,
            self._total,
            case.category,
            result.invoked,
            prompt_preview,
        )
        return CaseRunRecord(case=case, repetition=repetition, result=result)

    async def _run_with_retry(self, prompt: str, cwd: Path) -> RunResult:
        delay = self._retry_initial_delay
        total_attempts = self._max_retries + 1
        for attempt in range(total_attempts):
            result = await self._run_case(prompt, cwd)
            if not _is_retryable_error(result.error):
                return result
            if attempt == self._max_retries:
                return result  # exhausted retries; surface the failure
            logger.warning(
                "Retryable error on attempt %d/%d: %s; sleeping %.2fs",
                attempt + 1,
                total_attempts,
                result.error,
                delay,
            )
            await asyncio.sleep(delay)
            delay *= self._retry_backoff_factor
        # mypy can't prove total_attempts >= 1 statically; this asserts the
        # invariant and gives a clear error if our loop bookkeeping breaks.
        msg = "unreachable: retry loop exited without returning"
        raise AssertionError(msg)


def _is_retryable_error(error: str | None) -> bool:
    """Return ``True`` if ``error`` matches a known retryable pattern."""
    if error is None:
        return False
    lower = error.lower()
    return any(p in lower for p in _RETRYABLE_ERROR_PATTERNS)
