"""Tests for skill_eval.dataset: EvalCase schema and JSONL loader."""

import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from skill_eval.dataset import Category, DatasetError, EvalCase, load_dataset

if TYPE_CHECKING:
    from pathlib import Path

# ---------- EvalCase schema ----------


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("positive", True),
        ("easy_negative", False),
        ("hard_negative", False),
    ],
)
def test_should_invoke_is_derived_from_category(category: Category, expected: bool) -> None:
    case = EvalCase(prompt="x", skill="placeholder", category=category)
    assert case.should_invoke is expected


def test_invalid_category_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        EvalCase(prompt="x", skill="placeholder", category="bogus")


def test_missing_required_field_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        EvalCase.model_validate({"prompt": "x", "skill": "placeholder"})


def test_extra_field_raises_validation_error() -> None:
    # extra="forbid" defends against silent typos like "catagory".
    with pytest.raises(ValidationError):
        EvalCase.model_validate(
            {
                "prompt": "x",
                "skill": "placeholder",
                "category": "positive",
                "catagory": "negative",
            }
        )


def test_case_is_frozen() -> None:
    case = EvalCase(prompt="x", skill="placeholder", category="positive")
    with pytest.raises(ValidationError):
        case.prompt = "y"  # type: ignore[misc]


# ---------- load_dataset ----------


def _jsonl(*entries: dict[str, object]) -> str:
    return "".join(json.dumps(e) + "\n" for e in entries)


def test_loads_multiple_cases(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        _jsonl(
            {"prompt": "p1", "skill": "placeholder", "category": "positive"},
            {"prompt": "p2", "skill": "placeholder", "category": "easy_negative"},
            {"prompt": "p3", "skill": "placeholder", "category": "hard_negative"},
        )
    )
    cases = load_dataset(path)
    assert len(cases) == 3
    assert [c.should_invoke for c in cases] == [True, False, False]


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    valid = json.dumps({"prompt": "p1", "skill": "placeholder", "category": "positive"})
    other = json.dumps({"prompt": "p2", "skill": "placeholder", "category": "easy_negative"})
    path.write_text(f"{valid}\n\n   \n{other}\n")
    cases = load_dataset(path)
    assert len(cases) == 2


def test_empty_file_returns_empty_list(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    assert load_dataset(path) == []


def test_malformed_json_raises_dataset_error_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    valid = json.dumps({"prompt": "p1", "skill": "placeholder", "category": "positive"})
    path.write_text(f"{valid}\nnot json at all\n")
    with pytest.raises(DatasetError, match=r":2:"):
        load_dataset(path)


def test_invalid_case_data_raises_dataset_error_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    valid = json.dumps({"prompt": "p1", "skill": "placeholder", "category": "positive"})
    invalid = json.dumps({"prompt": "p2", "skill": "placeholder", "category": "wrong"})
    path.write_text(f"{valid}\n{invalid}\n")
    with pytest.raises(DatasetError, match=r":2:"):
        load_dataset(path)


def test_missing_file_raises_filenotfound(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.jsonl")
