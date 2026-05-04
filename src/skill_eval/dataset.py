"""Dataset schema and JSONL loader for the skill-eval harness.

A dataset is a JSONL file where each non-blank line is a JSON object matching
:class:`EvalCase`. Cases declare which skill they exercise and how the harness
should interpret the outcome (positive vs. easy/hard negative).
"""

import json
import logging
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, computed_field

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


type Category = Literal["positive", "easy_negative", "hard_negative"]
"""Stratification label for a test case.

- ``positive``: prompt should trigger the skill under test.
- ``easy_negative``: prompt is unrelated to the skill.
- ``hard_negative``: prompt is semantically near the skill but should NOT trigger it.

The harness reports recall on positives and precision on negatives separately
by category, so hard-negative regressions surface independently of easy ones.
"""


class DatasetError(Exception):
    """Raised when a dataset file cannot be parsed or validated.

    The message is formatted as ``"<path>:<line>: <reason>"`` so callers can
    point users directly at the offending line in their JSONL editor.
    """


class EvalCase(BaseModel):
    """A single eval prompt with the expected skill-invocation outcome.

    The model is frozen and rejects unknown fields. ``frozen=True`` lets cases
    be shared across async tasks and N repetitions without defensive copying;
    ``extra="forbid"`` ensures JSONL typos (e.g. ``catagory``) raise rather
    than being silently dropped.

    Attributes:
        prompt: The user prompt to send to ``claude -p``.
        skill: Name of the skill being evaluated (must match a skill present
            in the run's fixture directory).
        category: Stratification label; see :data:`Category`.
        should_invoke: Computed — ``True`` iff ``category == "positive"``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str
    skill: str
    category: Category

    @computed_field  # type: ignore[prop-decorator]
    @property
    def should_invoke(self) -> bool:
        """Expected outcome: did the skill fire? Derived from ``category``."""
        return self.category == "positive"


def load_dataset(path: Path) -> list[EvalCase]:
    """Load test cases from a JSONL file.

    Blank and whitespace-only lines are skipped. Each remaining line is parsed
    as JSON and validated against :class:`EvalCase`.

    Args:
        path: Path to a JSONL file.

    Returns:
        Cases in source order. An empty file yields an empty list.

    Raises:
        FileNotFoundError: ``path`` does not exist. Propagated unwrapped so
            caller bugs (wrong path) stay distinguishable from data bugs.
        DatasetError: A line is malformed JSON or fails schema validation.
            The message includes ``path:line:`` for diagnosis.
    """
    cases: list[EvalCase] = []
    with path.open(encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                msg = f"{path}:{line_no}: invalid JSON: {e.msg}"
                raise DatasetError(msg) from e
            try:
                cases.append(EvalCase.model_validate(data))
            except ValidationError as e:
                msg = f"{path}:{line_no}: schema validation failed: {e}"
                raise DatasetError(msg) from e
    logger.debug("Loaded %d cases from %s", len(cases), path)
    return cases
