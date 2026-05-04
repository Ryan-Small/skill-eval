"""CLI: ``skill-eval run`` — orchestrates a full skill evaluation end-to-end.

Wires dataset -> fixture -> orchestrator -> metrics, then writes:
  - ``results/<run-id>/raw.jsonl``       (one flat row per case x repetition)
  - ``results/<run-id>/per_skill.jsonl`` (one row per skill with full SkillMetrics)
  - ``results/<run-id>/summary.json``    (top-level totals and run config)

The flat ``raw.jsonl`` schema is designed for ``pd.read_json(path, lines=True)``
in a notebook — every analysis-relevant field is at the top level.
"""

import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from skill_eval.dataset import load_dataset
from skill_eval.fixtures import skill_fixture
from skill_eval.metrics import compute_metrics, is_record_correct
from skill_eval.orchestrator import Orchestrator
from skill_eval.runner import ClaudeEffort, Runner, SubprocessClaudeProcess

if TYPE_CHECKING:
    from skill_eval.metrics import Rate, SkillMetrics
    from skill_eval.orchestrator import CaseRunRecord

logger = logging.getLogger("skill_eval")

app = typer.Typer(help="Skill evaluation harness for Claude Code.")


@app.callback()
def _root() -> None:
    """Force typer into subcommand mode so the CLI looks like ``skill-eval <command> ...``.

    Without a callback, typer auto-promotes a single-command app to invoke the
    command directly — which would break the moment we add a second command.
    """


@app.command()
def run(
    skill: str = typer.Option(..., help="Name of the skill to evaluate"),
    dataset: Path = typer.Option(..., help="Path to JSONL dataset"),
    skills_dir: Path = typer.Option(
        Path(".claude/skills"),
        help="Directory containing skill subdirectories",
    ),
    repetitions: int = typer.Option(3, help="Number of times each case is run"),
    concurrency: int = typer.Option(4, help="Maximum concurrent `claude -p` processes"),
    output_dir: Path = typer.Option(Path("results"), help="Where to write run artifacts"),
    effort: ClaudeEffort | None = typer.Option(
        None, help="Effort level passed to `claude --effort`"
    ),
    model: str | None = typer.Option(
        None, help="Model alias or full name passed to `claude --model`"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="DEBUG-level logging"),
) -> None:
    """Run an evaluation against a single skill."""
    _setup_logging(verbose=verbose)
    asyncio.run(
        _run_async(
            skill=skill,
            dataset=dataset,
            skills_dir=skills_dir,
            repetitions=repetitions,
            concurrency=concurrency,
            output_dir=output_dir,
            effort=effort,
            model=model,
        )
    )


async def _run_async(
    *,
    skill: str,
    dataset: Path,
    skills_dir: Path,
    repetitions: int,
    concurrency: int,
    output_dir: Path,
    effort: ClaudeEffort | None,
    model: str | None,
) -> None:
    """Async core of the run command: load -> orchestrate -> write -> print."""
    cases = load_dataset(dataset)
    logger.info("Loaded %d cases from %s", len(cases), dataset)

    skill_src = skills_dir / skill
    run_id = _make_run_id(skill)
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run id: %s", run_id)
    logger.info("Output: %s", run_dir)

    runner = Runner(SubprocessClaudeProcess(effort=effort, model=model))
    orchestrator = Orchestrator(
        runner.run,
        repetitions=repetitions,
        concurrency=concurrency,
    )

    started = time.monotonic()
    with skill_fixture([skill_src]) as cwd:
        records = await orchestrator.run_all(cases, cwd)
    elapsed = time.monotonic() - started

    _write_raw(run_dir / "raw.jsonl", records)
    _write_failures(run_dir / "failures.jsonl", records)
    metrics = compute_metrics(records)
    _write_per_skill(run_dir / "per_skill.jsonl", metrics)

    summary = _build_summary(
        run_id=run_id,
        skill=skill,
        dataset=dataset,
        case_count=len(cases),
        repetitions=repetitions,
        concurrency=concurrency,
        effort=effort,
        model=model,
        records=records,
        elapsed_seconds=elapsed,
    )
    _write_summary(run_dir / "summary.json", summary)
    _print_summary(summary, metrics)
    _print_failures(records)


def _make_run_id(skill: str) -> str:
    """Run id: ISO-ish UTC timestamp + skill name. Sortable lexicographically."""
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"{ts}_{skill}"


def _flatten_record(record: CaseRunRecord) -> dict[str, object]:
    """Flatten a nested CaseRunRecord into a pandas-friendly row.

    Every analysis-relevant field is at the top level so notebooks can
    ``pd.read_json(path, lines=True)`` directly without ``json_normalize``.
    """
    return {
        "skill": record.case.skill,
        "category": record.case.category,
        "should_invoke": record.case.should_invoke,
        "prompt": record.case.prompt,
        "repetition": record.repetition,
        "invoked": record.result.invoked,
        "invoked_skill": record.result.invoked_skill,
        "correct": is_record_correct(record),
        "available_skills": record.result.available_skills,
        "duration_ms": record.result.duration_ms,
        "cost_usd": record.result.cost_usd,
        "error": record.result.error,
    }


def _write_raw(path: Path, records: list[CaseRunRecord]) -> None:
    """Write raw records as flat JSONL."""
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(_flatten_record(record)) + "\n")
    logger.info("Wrote %d raw records to %s", len(records), path)


def _write_failures(path: Path, records: list[CaseRunRecord]) -> None:
    """Write only the failed records as flat JSONL — quick eyeballing without pandas."""
    failures = [r for r in records if is_record_correct(r) is False]
    with path.open("w", encoding="utf-8") as f:
        for record in failures:
            f.write(json.dumps(_flatten_record(record)) + "\n")
    logger.info("Wrote %d failure records to %s", len(failures), path)


def _write_per_skill(path: Path, metrics: list[SkillMetrics]) -> None:
    """Write per-skill metrics as JSONL (one ``model_dump_json`` per line)."""
    with path.open("w", encoding="utf-8") as f:
        for m in metrics:
            f.write(m.model_dump_json() + "\n")
    logger.info("Wrote %d per-skill metrics rows to %s", len(metrics), path)


def _write_summary(path: Path, summary: dict[str, object]) -> None:
    """Write the top-level summary as pretty-printed JSON."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote summary to %s", path)


def _build_summary(
    *,
    run_id: str,
    skill: str,
    dataset: Path,
    case_count: int,
    repetitions: int,
    concurrency: int,
    effort: ClaudeEffort | None,
    model: str | None,
    records: list[CaseRunRecord],
    elapsed_seconds: float,
) -> dict[str, object]:
    """Build the run summary dict (counts + config snapshot)."""
    error_count = sum(1 for r in records if r.result.error is not None)
    return {
        "run_id": run_id,
        "skill": skill,
        "dataset": str(dataset),
        "case_count": case_count,
        "repetitions": repetitions,
        "concurrency": concurrency,
        "effort": effort.value if effort is not None else None,
        "model": model,
        "total_runs": len(records),
        "error_count": error_count,
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def _print_summary(summary: dict[str, object], metrics: list[SkillMetrics]) -> None:
    """Pretty-print summary + per-skill metrics to stdout."""
    typer.echo(f"\nRun complete: {summary['run_id']}")
    typer.echo(
        f"  {summary['case_count']} cases x {summary['repetitions']} reps "
        f"= {summary['total_runs']} runs "
        f"({summary['error_count']} errors, {summary['elapsed_seconds']}s)"
    )
    config_parts = []
    if summary.get("effort") is not None:
        config_parts.append(f"effort={summary['effort']}")
    if summary.get("model") is not None:
        config_parts.append(f"model={summary['model']}")
    if config_parts:
        typer.echo(f"  Config: {', '.join(config_parts)}")
    for m in metrics:
        typer.echo(f"\n  Skill: {m.skill}")
        if m.accuracy is not None:
            typer.echo(_format_rate("    accuracy ", m.accuracy))
        if m.precision is not None:
            typer.echo(_format_rate("    precision", m.precision))
        if m.recall is not None:
            typer.echo(_format_rate("    recall   ", m.recall))
        if m.f1 is not None:
            typer.echo(f"    f1        : {m.f1:.3f}")
        for label, rate in (
            ("positive       invoke", m.positive_invoke),
            ("easy-negative  invoke", m.easy_negative_invoke),
            ("hard-negative  invoke", m.hard_negative_invoke),
        ):
            if rate is not None:
                typer.echo(_format_rate(f"    {label}", rate))


def _print_failures(records: list[CaseRunRecord]) -> None:
    """Print failed records to stdout for quick triage; no-op if all passed."""
    failures = [r for r in records if is_record_correct(r) is False]
    if not failures:
        typer.echo("\n  Failures: none")
        return
    typer.echo(f"\n  Failures ({len(failures)}/{len(records)}):")
    for r in failures:
        kind = "False positive" if not r.case.should_invoke else "False negative"
        invoked_note = (
            f"invoked={r.result.invoked_skill}"
            if r.result.invoked
            else "not invoked"
        )
        typer.echo(f"    {kind} [{r.case.category}, rep={r.repetition}] -> {invoked_note}")
        typer.echo(f"      {r.case.prompt!r}")


def _format_rate(label: str, rate: Rate) -> str:
    """Format a Rate as ``label: 87.5% (95% CI: 78.2 - 93.6) [70/80]``."""
    return (
        f"{label}: {rate.value * 100:5.1f}% "
        f"(95% CI: {rate.ci_lower * 100:5.1f} - {rate.ci_upper * 100:5.1f}) "
        f"[{rate.numerator}/{rate.denominator}]"
    )


def _setup_logging(*, verbose: bool) -> None:
    """Configure root logger: INFO by default, DEBUG with ``--verbose``."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


if __name__ == "__main__":
    app()
