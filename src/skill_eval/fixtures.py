"""Skill fixture: build an isolated working directory with a chosen skill set.

The eval harness needs each ``claude -p`` invocation to see only the skills
under test — not the user's whole ``~/.claude/skills/`` collection. This module
materializes a temp directory containing ``.claude/skills/<name>/`` for each
input skill source and yields its path; cleanup happens on context exit.
"""

import contextlib
import logging
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)


class FixtureError(Exception):
    """Raised when a skill fixture cannot be assembled (bad input structure)."""


@contextlib.contextmanager
def skill_fixture(skill_dirs: list[Path]) -> Iterator[Path]:
    """Create a temp working directory containing only the given skills.

    For each path in ``skill_dirs``, the entire directory tree is copied to
    ``<tmpdir>/.claude/skills/<basename>/``. The yielded path is the temp
    directory itself, suitable for use as ``cwd`` for ``claude -p``.

    Validation is performed up front, before any side effect, so a bad input
    fails without leaving a half-built temp dir behind.

    Args:
        skill_dirs: Paths to source skill directories. Each must exist, be a
            directory, and contain a ``SKILL.md`` file. Basenames must be
            unique across the list.

    Yields:
        The temp working directory path.

    Raises:
        FileNotFoundError: A ``skill_dir`` does not exist (caller bug,
            propagated unwrapped).
        FixtureError: A ``skill_dir`` is not a directory, lacks ``SKILL.md``,
            or two entries share the same basename (silent-overwrite trap).
    """
    _validate_skill_dirs(skill_dirs)
    with tempfile.TemporaryDirectory(prefix="skill-eval-") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        skills_dir = tmpdir / ".claude" / "skills"
        skills_dir.mkdir(parents=True)
        for src in skill_dirs:
            shutil.copytree(src, skills_dir / src.name)
        logger.debug("Created fixture at %s with %d skill(s)", tmpdir, len(skill_dirs))
        yield tmpdir


def _validate_skill_dirs(skill_dirs: list[Path]) -> None:
    """Validate every input before creating anything on disk."""
    seen: set[str] = set()
    for src in skill_dirs:
        if not src.exists():
            msg = f"Skill directory not found: {src}"
            raise FileNotFoundError(msg)
        if not src.is_dir():
            msg = f"Skill path is not a directory: {src}"
            raise FixtureError(msg)
        if not (src / "SKILL.md").is_file():
            msg = f"Skill directory missing SKILL.md: {src}"
            raise FixtureError(msg)
        if src.name in seen:
            msg = f"Duplicate skill name in fixture: {src.name!r}"
            raise FixtureError(msg)
        seen.add(src.name)
