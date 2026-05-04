"""Tests for skill_eval.fixtures: skill_fixture context manager."""

from typing import TYPE_CHECKING

import pytest

from skill_eval.fixtures import FixtureError, skill_fixture

if TYPE_CHECKING:
    from pathlib import Path


# ---------- helpers ----------


def _make_skill(parent: Path, name: str) -> Path:
    """Create a complete skill directory (containing SKILL.md). Returns its path."""
    skill_dir = parent / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: test\n---\n")
    return skill_dir


def _make_skill_dir_without_md(parent: Path, name: str) -> Path:
    """Create a skill directory missing SKILL.md (failure-mode fixture)."""
    skill_dir = parent / name
    skill_dir.mkdir(parents=True)
    return skill_dir


# ---------- happy path ----------


def test_single_skill_is_materialized(tmp_path: Path) -> None:
    src = _make_skill(tmp_path / "src", "placeholder")
    with skill_fixture([src]) as cwd:
        assert (cwd / ".claude" / "skills" / "placeholder" / "SKILL.md").is_file()


def test_multiple_skills_each_get_their_own_dir(tmp_path: Path) -> None:
    a = _make_skill(tmp_path / "src", "alpha")
    b = _make_skill(tmp_path / "src", "beta")
    with skill_fixture([a, b]) as cwd:
        assert (cwd / ".claude" / "skills" / "alpha" / "SKILL.md").is_file()
        assert (cwd / ".claude" / "skills" / "beta" / "SKILL.md").is_file()


def test_extra_files_in_skill_are_copied(tmp_path: Path) -> None:
    """Real skills may include reference docs or scripts alongside SKILL.md."""
    src = _make_skill(tmp_path / "src", "with_extras")
    (src / "reference.md").write_text("reference content")
    (src / "scripts").mkdir()
    (src / "scripts" / "run.sh").write_text("#!/bin/sh\n")
    with skill_fixture([src]) as cwd:
        skill_dir = cwd / ".claude" / "skills" / "with_extras"
        assert (skill_dir / "SKILL.md").is_file()
        assert (skill_dir / "reference.md").is_file()
        assert (skill_dir / "scripts" / "run.sh").is_file()


# ---------- cleanup ----------


def test_temp_dir_is_cleaned_up_on_normal_exit(tmp_path: Path) -> None:
    src = _make_skill(tmp_path / "src", "placeholder")
    captured: Path | None = None
    with skill_fixture([src]) as cwd:
        captured = cwd
    assert captured is not None
    assert not captured.exists()


def test_temp_dir_is_cleaned_up_on_exception(tmp_path: Path) -> None:
    src = _make_skill(tmp_path / "src", "placeholder")
    captured: Path | None = None
    with pytest.raises(RuntimeError), skill_fixture([src]) as cwd:
        captured = cwd
        raise RuntimeError("intentional")
    assert captured is not None
    assert not captured.exists()


# ---------- error paths ----------


def test_missing_skill_dir_raises_filenotfound(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), skill_fixture([tmp_path / "does_not_exist"]):
        pass


def test_missing_skill_md_raises_fixture_error(tmp_path: Path) -> None:
    src = _make_skill_dir_without_md(tmp_path / "src", "incomplete")
    with pytest.raises(FixtureError, match=r"SKILL\.md"), skill_fixture([src]):
        pass


def test_duplicate_skill_names_raise_fixture_error(tmp_path: Path) -> None:
    a = _make_skill(tmp_path / "src1", "duplicate")
    b = _make_skill(tmp_path / "src2", "duplicate")
    with pytest.raises(FixtureError, match="duplicate"), skill_fixture([a, b]):
        pass
