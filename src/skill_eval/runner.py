"""Runner: parses the `claude -p` stream-json event sequence into a structured RunResult.

The Runner is decoupled from :class:`~skill_eval.dataset.EvalCase` — it observes
one ``(prompt, cwd) -> result`` interaction. :class:`ClaudeProcess` is the
injection point: tests use a fake yielding canned events; production uses
:class:`SubprocessClaudeProcess`.
"""

import asyncio
import json
import logging
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

logger = logging.getLogger(__name__)

# Grace period after SIGTERM before SIGKILL on subprocess cleanup.
_TERMINATE_TIMEOUT_SECONDS = 5.0


class ClaudeEffort(StrEnum):
    """Valid values for the ``claude --effort`` flag.

    ``StrEnum`` (Python 3.11+) makes members serialize as their string values
    when passed to ``asyncio.create_subprocess_exec``.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class RunResult(BaseModel):
    """Outcome of a single :meth:`Runner.run` invocation.

    ``error`` is non-``None`` iff the run did not complete cleanly (typically
    because the process emitted no ``result`` event). When ``error`` is set,
    ``duration_ms`` and ``cost_usd`` are ``None``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    invoked: bool
    invoked_skill: str | None
    available_skills: list[str]
    duration_ms: int | None
    cost_usd: float | None
    error: str | None


class ClaudeProcess(Protocol):
    """Structural type for anything that can yield `claude -p` events.

    Any class with a matching ``stream`` method satisfies this Protocol —
    see :class:`SubprocessClaudeProcess` for the production implementation
    and the tests for a canned-event fake.
    """

    def stream(self, prompt: str, cwd: Path) -> AsyncIterator[dict[str, object]]:
        """Spawn the process and yield parsed JSON events as they arrive."""
        ...


class Runner:
    """Parses a single :class:`ClaudeProcess` event stream into a :class:`RunResult`."""

    def __init__(self, process: ClaudeProcess) -> None:
        self._process = process

    async def run(self, prompt: str, cwd: Path) -> RunResult:
        """Run the process and return what was observed.

        Records:
          - whether the Skill tool was invoked (and which skill — first wins
            if a session contains multiple invocations)
          - the available-skills list from the init event (used by the
            orchestrator to verify fixture isolation)
          - duration and cost from the final result event

        If the stream terminates without a result event the run is reported
        as a failure: ``error`` is populated; ``duration_ms`` and ``cost_usd``
        are ``None``.
        """
        available_skills: list[str] = []
        invoked_skill: str | None = None
        duration_ms: int | None = None
        cost_usd: float | None = None
        result_seen = False

        async for event in self._process.stream(prompt, cwd):
            event_type = event.get("type")

            if event_type == "system" and event.get("subtype") == "init":
                available_skills = _parse_init_skills(event)
            elif event_type == "assistant" and invoked_skill is None:
                invoked_skill = _parse_skill_invocation(event)
            elif event_type == "result":
                result_seen = True
                duration_ms, cost_usd = _parse_result(event)

        error = None if result_seen else "stream ended without a result event"
        result = RunResult(
            invoked=invoked_skill is not None,
            invoked_skill=invoked_skill,
            available_skills=available_skills,
            duration_ms=duration_ms,
            cost_usd=cost_usd,
            error=error,
        )
        if error:
            logger.warning("Run did not complete cleanly: %s", error)
        else:
            logger.debug(
                "Run complete: invoked=%s skill=%s cost=%s duration_ms=%s",
                result.invoked,
                result.invoked_skill,
                result.cost_usd,
                result.duration_ms,
            )
        return result


class SubprocessClaudeProcess:
    """ClaudeProcess implementation that spawns `claude -p` via :mod:`asyncio.subprocess`.

    On cleanup (natural completion or async cancellation), the subprocess is
    sent ``SIGTERM`` and then ``SIGKILL`` after a grace period if it does not
    exit promptly. ``stderr`` is captured and logged on non-zero exit.

    Note: stderr is read only after the process exits. This is safe in practice
    because ``claude -p`` does not emit large stderr volumes; if it ever did,
    the OS pipe buffer could fill and deadlock the run.
    """

    def __init__(
        self,
        *,
        claude_path: str = "claude",
        effort: ClaudeEffort | None = None,
        model: str | None = None,
    ) -> None:
        self._claude_path = claude_path
        self._effort = effort
        self._model = model

    async def stream(self, prompt: str, cwd: Path) -> AsyncIterator[dict[str, object]]:
        argv = _build_subprocess_argv(
            claude_path=self._claude_path,
            prompt=prompt,
            effort=self._effort,
            model=self._model,
        )
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            assert proc.stdout is not None  # PIPE was set above
            async for line_bytes in proc.stdout:
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed event line: %r", line)
                    continue
                if isinstance(event, dict):
                    yield event
        finally:
            await _cleanup_subprocess(proc)


def _build_subprocess_argv(
    *,
    claude_path: str,
    prompt: str,
    effort: ClaudeEffort | None,
    model: str | None,
) -> list[str]:
    """Build the argv list for ``claude -p``.

    Extracted from :meth:`SubprocessClaudeProcess.stream` so the flag-composition
    logic can be unit-tested without spawning a real subprocess.
    """
    argv = [
        claude_path,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    if effort is not None:
        argv.extend(["--effort", effort.value])
    if model is not None:
        argv.extend(["--model", model])
    return argv


async def _cleanup_subprocess(proc: asyncio.subprocess.Process) -> None:
    """Reap ``proc``: terminate then kill if still running, then log non-zero exits."""
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=_TERMINATE_TIMEOUT_SECONDS)
        except TimeoutError:
            logger.warning("claude subprocess did not terminate within grace period; killing")
            proc.kill()
            await proc.wait()
    if proc.returncode != 0 and proc.stderr is not None:
        stderr_bytes = await proc.stderr.read()
        if stderr_bytes:
            logger.warning(
                "claude exited %d: %s",
                proc.returncode,
                stderr_bytes.decode("utf-8", errors="replace").strip(),
            )


# ---------- event-parsing helpers ----------


def _parse_init_skills(event: dict[str, object]) -> list[str]:
    """Extract the skills list from a ``system/init`` event. Returns ``[]`` if malformed."""
    skills = event.get("skills")
    if not isinstance(skills, list):
        return []
    return [s for s in skills if isinstance(s, str)]


def _parse_skill_invocation(event: dict[str, object]) -> str | None:
    """Extract the first ``Skill`` tool-invocation from an assistant event, or ``None``.

    Looks for a content block with ``type == "tool_use"`` and ``name == "Skill"``,
    returning ``input.skill`` when it's a string.
    """
    message = event.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if not isinstance(content, list):
        return None
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") != "tool_use" or block.get("name") != "Skill":
            continue
        inp = block.get("input")
        if not isinstance(inp, dict):
            continue
        skill_name = inp.get("skill")
        if isinstance(skill_name, str):
            return skill_name
    return None


def _parse_result(event: dict[str, object]) -> tuple[int | None, float | None]:
    """Extract ``(duration_ms, cost_usd)`` from a ``result`` event."""
    duration = event.get("duration_ms")
    cost = event.get("total_cost_usd")
    return (
        duration if isinstance(duration, int) else None,
        float(cost) if isinstance(cost, (int | float)) else None,
    )
