"""End-to-end integration test: SubprocessClaudeProcess against the real `claude` CLI.

Tagged ``@pytest.mark.integration`` so it's excluded from the default ``pytest`` run
(which targets fast, deterministic unit tests). Run explicitly with::

    pytest -m integration

Requires the ``claude`` CLI to be installed and authenticated.
"""

import shutil
from pathlib import Path

import pytest

from skill_eval.fixtures import skill_fixture
from skill_eval.runner import Runner, SubprocessClaudeProcess

pytestmark = pytest.mark.integration

# Path to the ideate skill in this repo (tests/.. -> project root).
_IDEATE_SKILL = Path(__file__).parent.parent / ".claude" / "skills" / "ideate"


async def test_subprocess_runs_real_claude_against_ideate() -> None:
    """SubprocessClaudeProcess + Runner produce a clean RunResult against real claude.

    Asserts on the *mechanics* (process spawned, init parsed, result parsed) — not on
    invocation behavior, which is non-deterministic. The fixture ensures `claude -p`
    sees only the ideate skill, so available_skills must contain exactly that.
    """
    if shutil.which("claude") is None:
        pytest.skip("claude CLI not found in PATH")
    if not _IDEATE_SKILL.is_dir():
        pytest.skip(f"ideate skill not found at {_IDEATE_SKILL}")

    runner = Runner(SubprocessClaudeProcess())
    with skill_fixture([_IDEATE_SKILL]) as cwd:
        result = await runner.run(prompt="this is a test eval", cwd=cwd)

    assert result.error is None, f"Run failed: {result.error}"
    assert "ideate" in result.available_skills, (
        f"fixture isolation failed: {result.available_skills}"
    )
    assert result.duration_ms is not None
    assert result.cost_usd is not None
