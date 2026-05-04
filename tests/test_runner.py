"""Tests for skill_eval.runner: Runner event-stream parser.

The Runner is exercised against a FakeClaudeProcess that yields canned
event sequences — no actual subprocess. The real SubprocessClaudeProcess
is a thin adapter that's covered by the end-to-end test in step 7.
"""

from typing import TYPE_CHECKING

import pytest

from skill_eval.runner import ClaudeEffort, Runner
from skill_eval.runner import _build_subprocess_argv as build_argv

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


# ---------- test double ----------


class FakeClaudeProcess:
    """ClaudeProcess test double that yields a pre-canned event sequence.

    Satisfies the structural ClaudeProcess protocol; ``prompt`` and ``cwd``
    are accepted to match the contract but ignored by the fake.
    """

    def __init__(self, events: list[dict[str, object]]) -> None:
        self._events = events

    async def stream(self, prompt: str, cwd: Path) -> AsyncIterator[dict[str, object]]:
        for event in self._events:
            yield event


# ---------- event constructors (mirror the real claude -p stream-json shape) ----------


def _init_event(skills: list[str]) -> dict[str, object]:
    return {"type": "system", "subtype": "init", "skills": skills}


def _result_event(*, duration_ms: int = 1000, cost_usd: float = 0.01) -> dict[str, object]:
    return {
        "type": "result",
        "subtype": "success",
        "duration_ms": duration_ms,
        "total_cost_usd": cost_usd,
    }


def _assistant_text_event(text: str) -> dict[str, object]:
    return {
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": text}]},
    }


def _assistant_skill_invocation_event(skill_name: str) -> dict[str, object]:
    return {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "tool_use", "name": "Skill", "input": {"skill": skill_name}},
            ],
        },
    }


# ---------- happy-path tests ----------


async def test_records_skill_invocation(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event(["placeholder"]),
            _assistant_skill_invocation_event("placeholder"),
            _result_event(),
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="trigger me", cwd=tmp_path)
    assert result.invoked is True
    assert result.invoked_skill == "placeholder"
    assert result.error is None


async def test_records_no_invocation_when_only_text(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event(["placeholder"]),
            _assistant_text_event("just a chat response"),
            _result_event(),
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="hello", cwd=tmp_path)
    assert result.invoked is False
    assert result.invoked_skill is None
    assert result.error is None


async def test_captures_other_skill_when_wrong_one_fires(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event(["placeholder", "other"]),
            _assistant_skill_invocation_event("other"),
            _result_event(),
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="x", cwd=tmp_path)
    assert result.invoked is True
    assert result.invoked_skill == "other"


async def test_captures_available_skills_from_init(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event(["placeholder", "other-skill"]),
            _assistant_text_event("ok"),
            _result_event(),
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="x", cwd=tmp_path)
    assert result.available_skills == ["placeholder", "other-skill"]


async def test_captures_cost_and_duration_from_result(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event([]),
            _assistant_text_event("ok"),
            _result_event(duration_ms=1234, cost_usd=0.0567),
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="x", cwd=tmp_path)
    assert result.duration_ms == 1234
    assert result.cost_usd == pytest.approx(0.0567)


async def test_first_skill_invocation_wins_when_multiple(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event(["a", "b"]),
            _assistant_skill_invocation_event("a"),
            _assistant_skill_invocation_event("b"),
            _result_event(),
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="x", cwd=tmp_path)
    assert result.invoked_skill == "a"


# ---------- error-path tests ----------


async def test_error_when_stream_ends_without_result_event(tmp_path: Path) -> None:
    fake = FakeClaudeProcess(
        [
            _init_event(["placeholder"]),
            _assistant_text_event("incomplete"),
            # no result event
        ]
    )
    runner = Runner(process=fake)
    result = await runner.run(prompt="x", cwd=tmp_path)
    assert result.error is not None
    assert "result event" in result.error.lower()
    assert result.duration_ms is None
    assert result.cost_usd is None


async def test_error_when_stream_is_empty(tmp_path: Path) -> None:
    fake = FakeClaudeProcess([])
    runner = Runner(process=fake)
    result = await runner.run(prompt="x", cwd=tmp_path)
    assert result.error is not None


# ---------- _build_subprocess_argv ----------


def test_build_argv_with_no_optional_flags() -> None:
    """Baseline: minimum args for `claude -p ... --output-format stream-json --verbose`."""
    argv = build_argv(claude_path="claude", prompt="hi", effort=None, model=None)
    assert argv == ["claude", "-p", "hi", "--output-format", "stream-json", "--verbose"]


def test_build_argv_includes_effort_when_set() -> None:
    argv = build_argv(claude_path="claude", prompt="hi", effort=ClaudeEffort.HIGH, model=None)
    assert "--effort" in argv
    assert argv[argv.index("--effort") + 1] == "high"


def test_build_argv_includes_model_when_set() -> None:
    argv = build_argv(claude_path="claude", prompt="hi", effort=None, model="opus")
    assert "--model" in argv
    assert argv[argv.index("--model") + 1] == "opus"


def test_build_argv_includes_both_when_both_set() -> None:
    argv = build_argv(
        claude_path="claude", prompt="hi", effort=ClaudeEffort.MAX, model="claude-sonnet-4-6"
    )
    assert argv[argv.index("--effort") + 1] == "max"
    assert argv[argv.index("--model") + 1] == "claude-sonnet-4-6"
