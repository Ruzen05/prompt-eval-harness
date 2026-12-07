"""Typer + Rich CLI for running prompt eval suites, comparing runs, and serving the dashboard."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from prompt_eval.config import get_settings
from prompt_eval.db import Database
from prompt_eval.services.reporters import (
    render_html_report,
    render_json_report,
    render_junit_xml,
    render_markdown_report,
)
from prompt_eval.services.runner import compare_runs, run_suite
from prompt_eval.services.suite_loader import (
    SuiteValidationError,
    extract_template_variables,
    load_suite,
)

app = typer.Typer(
    name="prompt-eval",
    help="Production-grade LLM prompt evaluation harness.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _write_output(path: Path, content: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    console.print(f"[dim]Wrote {label}:[/dim] {path}")


@app.command()
def validate(
    suite_path: Path = typer.Argument(..., help="Path to YAML evaluation suite file."),
) -> None:
    """Validate a YAML evaluation suite schema and template placeholders."""
    try:
        suite = load_suite(suite_path)
    except SuiteValidationError as exc:
        console.print(f"[bold red]Validation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    vars_found = extract_template_variables(suite.prompt_template)
    provider_names = ", ".join(p.name for p in suite.providers) or "(default)"
    assertion_count = sum(len(c.assertions) for c in suite.cases)

    table = Table(title=f"Valid Suite: {suite.name}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Prompt Version", suite.prompt_version)
    table.add_row("Providers", provider_names)
    table.add_row("Cases", str(len(suite.cases)))
    table.add_row("Assertions", str(assertion_count))
    table.add_row("Template Variables", ", ".join(vars_found) or "(none)")
    table.add_row("Pass Threshold", f"{suite.pass_threshold * 100:.0f}%")
    console.print(table)
    console.print("[bold green]Suite is valid.[/bold green]")


@app.command()
def run(
    suite_path: Path = typer.Argument(..., help="Path to YAML evaluation suite file."),
    provider: str | None = typer.Option(
        None,
        "--provider",
        "-p",
        help="Provider name or kind (ollama, gemini, openai, echo, template).",
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Override provider model name."),
    concurrency: int | None = typer.Option(
        None, "--concurrency", "-c", min=1, help="Max concurrent case executions."
    ),
    min_pass_rate: float = typer.Option(
        0.8, "--min-pass-rate", min=0.0, max=1.0, help="Minimum pass rate required to exit 0."
    ),
    out_html: Path | None = typer.Option(None, "--out-html", help="Write dark-mode HTML report."),
    out_junit: Path | None = typer.Option(None, "--out-junit", help="Write JUnit XML report."),
    out_md: Path | None = typer.Option(None, "--out-md", help="Write Markdown report."),
    out_json: Path | None = typer.Option(None, "--out-json", help="Write JSON report."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database."),
) -> None:
    """Execute an evaluation suite, persist results, and optionally export reports."""
    try:
        suite = load_suite(suite_path)
    except SuiteValidationError as exc:
        console.print(f"[bold red]Invalid suite:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    settings = get_settings(db_path=db_path)
    db = Database(settings.db_path)

    try:
        eval_run = asyncio.run(
            run_suite(
                suite,
                provider_name=provider,
                model_override=model,
                concurrency=concurrency,
                db=db,
                persist=True,
                settings=settings,
                suite_path=str(suite_path),
            )
        )
    except Exception as exc:  # noqa: BLE001
        console.print(f"[bold red]Run failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(
        title=(
            f"Run {eval_run.id} — {eval_run.suite_name} v{eval_run.prompt_version} "
            f"({eval_run.provider}/{eval_run.model})"
        )
    )
    table.add_column("Case ID", style="cyan")
    table.add_column("Status")
    table.add_column("Score", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Details")

    for case in eval_run.cases:
        status_text = "[green]PASS[/green]" if case.passed else "[red]FAIL[/red]"
        if case.error:
            detail = case.error
        elif case.passed:
            detail = f"{len(case.assertions)} assertion(s) passed"
        else:
            failed = [f"{a.type}: {a.reason}" for a in case.assertions if not a.passed]
            detail = "; ".join(failed)
        table.add_row(
            case.case_id,
            status_text,
            f"{case.score:.3f}",
            f"{case.latency_ms:.1f} ms",
            detail[:100],
        )

    console.print(table)
    summary_color = "green" if eval_run.pass_rate >= min_pass_rate else "red"
    console.print(
        Panel.fit(
            f"Run ID: [bold]{eval_run.id}[/bold] | "
            f"Pass Rate: [{summary_color}]{eval_run.pass_rate * 100:.1f}%[/{summary_color}] "
            f"({eval_run.passed_cases}/{eval_run.total_cases}) | "
            f"Avg Score: {eval_run.avg_score:.3f} | "
            f"Avg / P95 Latency: {eval_run.avg_latency_ms:.1f} / {eval_run.p95_latency_ms:.1f} ms",
            title="Summary",
        )
    )

    if out_html is not None:
        _write_output(out_html, render_html_report(eval_run), "HTML report")
    if out_junit is not None:
        _write_output(out_junit, render_junit_xml(eval_run), "JUnit XML")
    if out_md is not None:
        _write_output(out_md, render_markdown_report(eval_run), "Markdown report")
    if out_json is not None:
        _write_output(out_json, render_json_report(eval_run), "JSON report")

    if eval_run.pass_rate < min_pass_rate:
        console.print(
            f"[bold red]Pass rate {eval_run.pass_rate:.3f} is below "
            f"minimum {min_pass_rate:.3f}.[/bold red]"
        )
        raise typer.Exit(code=1)


@app.command()
def compare(
    run_a_id: str = typer.Argument(..., help="Baseline run ID."),
    run_b_id: str = typer.Argument(..., help="Candidate run ID."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database."),
    out_html: Path | None = typer.Option(None, "--out-html", help="Write HTML comparison report."),
    out_md: Path | None = typer.Option(None, "--out-md", help="Write Markdown comparison report."),
    fail_on_regression: bool = typer.Option(
        False, "--fail-on-regression", help="Exit 1 if any case regressed."
    ),
) -> None:
    """Compare two stored evaluation runs for improvements and regressions."""
    settings = get_settings(db_path=db_path)
    db = Database(settings.db_path)

    async def _load_pair() -> tuple[object | None, object | None]:
        return await db.get_run(run_a_id), await db.get_run(run_b_id)

    run_a, run_b = asyncio.run(_load_pair())
    if run_a is None:
        console.print(f"[bold red]Baseline run not found:[/bold red] {run_a_id}")
        raise typer.Exit(code=1)
    if run_b is None:
        console.print(f"[bold red]Candidate run not found:[/bold red] {run_b_id}")
        raise typer.Exit(code=1)

    diff = compare_runs(run_a, run_b)

    table = Table(title=f"Comparison: {run_a.id} → {run_b.id}")
    table.add_column("Case ID", style="cyan")
    table.add_column("Status")
    table.add_column("Score A", justify="right")
    table.add_column("Score B", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Latency Δ", justify="right")

    status_styles = {
        "improved": "[green]IMPROVED[/green]",
        "regressed": "[red]REGRESSED[/red]",
        "unchanged": "[dim]UNCHANGED[/dim]",
        "added": "[yellow]ADDED[/yellow]",
        "removed": "[yellow]REMOVED[/yellow]",
    }

    for item in diff.case_diffs:
        sa = f"{item.run_a_score:.3f}" if item.run_a_score is not None else "-"
        sb = f"{item.run_b_score:.3f}" if item.run_b_score is not None else "-"
        table.add_row(
            item.case_id,
            status_styles[item.status],
            sa,
            sb,
            f"{item.score_delta:+.3f}",
            f"{item.latency_delta_ms:+.1f} ms",
        )

    console.print(table)
    console.print(
        f"Pass Rate Δ: {diff.pass_rate_delta * 100:+.1f}% | "
        f"Avg Score Δ: {diff.avg_score_delta:+.3f} | "
        f"[green]{diff.improved_count} improved[/green], "
        f"[red]{diff.regressed_count} regressed[/red], "
        f"{diff.unchanged_count} unchanged"
    )

    if out_html is not None:
        _write_output(out_html, render_html_report(run_b, comparison=diff), "HTML report")
    if out_md is not None:
        _write_output(out_md, render_markdown_report(run_b, comparison=diff), "Markdown report")

    if fail_on_regression and diff.regressed_count > 0:
        raise typer.Exit(code=1)


@app.command()
def history(
    limit: int = typer.Option(20, "--limit", "-n", min=1, help="Number of runs to display."),
    suite: str | None = typer.Option(None, "--suite", help="Filter by suite name."),
    provider: str | None = typer.Option(None, "--provider", help="Filter by provider."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database."),
) -> None:
    """List past evaluation runs stored in SQLite."""
    settings = get_settings(db_path=db_path)
    db = Database(settings.db_path)
    runs = asyncio.run(db.list_runs(limit=limit, suite_name=suite, provider=provider))

    if not runs:
        console.print("[yellow]No evaluation runs recorded yet.[/yellow]")
        return

    table = Table(title="Evaluation Run History")
    table.add_column("Run ID", style="bold cyan", no_wrap=True)
    table.add_column("Suite", overflow="fold")
    table.add_column("Version", no_wrap=True)
    table.add_column("Provider / Model", overflow="fold")
    table.add_column("Pass Rate", justify="right", no_wrap=True)
    table.add_column("Avg Score", justify="right", no_wrap=True)
    table.add_column("Avg Latency", justify="right", no_wrap=True)
    table.add_column("Created At", no_wrap=True)

    for r in runs:
        rate_str = f"{r.pass_rate * 100:.1f}% ({r.passed_cases}/{r.total_cases})"
        table.add_row(
            r.id,
            r.suite_name,
            r.prompt_version,
            f"{r.provider}/{r.model}",
            rate_str,
            f"{r.avg_score:.3f}",
            f"{r.avg_latency_ms:.1f} ms",
            r.created_at[:19].replace("T", " "),
        )
    console.print(table)


@app.command()
def serve(
    host: str | None = typer.Option(None, "--host", help="Bind host."),
    port: int | None = typer.Option(None, "--port", help="Bind port."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Start the FastAPI dark-mode Prompt Eval Dashboard."""
    settings = get_settings(db_path=db_path)
    if db_path is not None:
        import os

        os.environ["PROMPT_EVAL_DB_PATH"] = str(db_path)

    bind_host = host or settings.host
    bind_port = port or settings.port
    console.print(
        f"Starting Prompt Eval Dashboard at [bold cyan]http://{bind_host}:{bind_port}[/bold cyan]"
    )
    uvicorn.run(
        "prompt_eval.web:app",
        host=bind_host,
        port=bind_port,
        reload=reload,
    )
