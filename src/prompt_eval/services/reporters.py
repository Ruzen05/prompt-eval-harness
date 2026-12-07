"""Report exporters: dark-mode XSS-escaped HTML, Markdown, JSON, and JUnit XML."""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from typing import Any

from prompt_eval.models import EvalRun, RunComparison


def _esc(value: Any) -> str:
    """Escape any value safely for HTML text and attributes."""
    return html.escape("" if value is None else str(value), quote=True)


def render_json_report(run: EvalRun, comparison: RunComparison | None = None) -> str:
    """Serialize an evaluation run (and optional comparison) as pretty JSON."""
    payload: dict[str, Any] = {"run": run.model_dump()}
    if comparison is not None:
        payload["comparison"] = comparison.model_dump()
    return json.dumps(payload, indent=2)


def render_markdown_report(run: EvalRun, comparison: RunComparison | None = None) -> str:
    """Render an evaluation run (and optional comparison) as GitHub-Flavored Markdown."""
    lines: list[str] = [
        f"# Prompt Eval Report: `{run.suite_name}`",
        "",
        f"- **Run ID**: `{run.id}`",
        f"- **Prompt Version**: `{run.prompt_version}`",
        f"- **Provider / Model**: `{run.provider}` / `{run.model}`",
        f"- **Created At**: `{run.created_at}`",
        (
            f"- **Pass Rate**: **{run.pass_rate * 100:.1f}%** "
            f"({run.passed_cases}/{run.total_cases} passed)"
        ),
        f"- **Average Score**: `{run.avg_score:.4f}`",
        (
            f"- **Latency (ms)**: avg `{run.avg_latency_ms:.2f}` | "
            f"p95 `{run.p95_latency_ms:.2f}` | min `{run.min_latency_ms:.2f}` | "
            f"max `{run.max_latency_ms:.2f}`"
        ),
        "",
        "## Case Results",
        "",
        "| Case ID | Status | Score | Latency (ms) | Assertions |",
        "| --- | --- | ---: | ---: | --- |",
    ]

    for case in run.cases:
        status = "PASS" if case.passed else "FAIL"
        failed_reasons = [f"{a.type}: {a.reason}" for a in case.assertions if not a.passed]
        summary = (
            f"{len(case.assertions)} passed"
            if case.passed
            else "; ".join(failed_reasons) or case.error or "Failed"
        )
        safe_summary = summary.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{case.case_id}` | {status} | {case.score:.3f} | "
            f"{case.latency_ms:.2f} | {safe_summary} |"
        )

    if comparison is not None:
        lines.extend(
            [
                "",
                "## Regression Comparison",
                "",
                (
                    f"- **Baseline (`run_a`)**: `{comparison.run_a.id}` "
                    f"(v{comparison.run_a.prompt_version})"
                ),
                (
                    f"- **Candidate (`run_b`)**: `{comparison.run_b.id}` "
                    f"(v{comparison.run_b.prompt_version})"
                ),
                f"- **Pass Rate Delta**: `{comparison.pass_rate_delta * 100:+.1f}%`",
                f"- **Average Score Delta**: `{comparison.avg_score_delta:+.4f}`",
                (
                    f"- **Counts**: {comparison.improved_count} improved, "
                    f"{comparison.regressed_count} regressed, "
                    f"{comparison.unchanged_count} unchanged"
                ),
                "",
                "| Case ID | Diff | Score A | Score B | Delta |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for diff in comparison.case_diffs:
            sa = f"{diff.run_a_score:.3f}" if diff.run_a_score is not None else "-"
            sb = f"{diff.run_b_score:.3f}" if diff.run_b_score is not None else "-"
            lines.append(
                f"| `{diff.case_id}` | `{diff.status}` | {sa} | {sb} | {diff.score_delta:+.3f} |"
            )

    return "\n".join(lines) + "\n"


def render_junit_xml(run: EvalRun) -> str:
    """Render an evaluation run as standard JUnit XML for CI pipelines."""
    testsuites = ET.Element(
        "testsuites",
        attrib={
            "name": run.suite_name,
            "tests": str(run.total_cases),
            "failures": str(sum(1 for c in run.cases if not c.passed and c.error is None)),
            "errors": str(sum(1 for c in run.cases if c.error is not None)),
            "time": f"{run.duration_ms / 1000.0:.6f}",
        },
    )

    testsuite = ET.SubElement(
        testsuites,
        "testsuite",
        attrib={
            "name": f"{run.suite_name}@{run.prompt_version} ({run.provider}/{run.model})",
            "tests": str(run.total_cases),
            "failures": str(sum(1 for c in run.cases if not c.passed and c.error is None)),
            "errors": str(sum(1 for c in run.cases if c.error is not None)),
            "time": f"{run.duration_ms / 1000.0:.6f}",
            "timestamp": run.created_at,
        },
    )

    properties = ET.SubElement(testsuite, "properties")
    for prop_name, prop_val in (
        ("run_id", run.id),
        ("prompt_version", run.prompt_version),
        ("provider", run.provider),
        ("model", run.model),
        ("pass_rate", f"{run.pass_rate:.4f}"),
        ("avg_score", f"{run.avg_score:.4f}"),
    ):
        ET.SubElement(
            properties,
            "property",
            attrib={"name": prop_name, "value": prop_val},
        )

    for case in run.cases:
        testcase = ET.SubElement(
            testsuite,
            "testcase",
            attrib={
                "classname": f"{run.suite_name}.{run.provider}",
                "name": case.case_id,
                "time": f"{case.latency_ms / 1000.0:.6f}",
            },
        )
        if case.error is not None:
            err_el = ET.SubElement(
                testcase,
                "error",
                attrib={
                    "message": case.error,
                    "type": "ProviderError",
                },
            )
            err_el.text = case.error
        elif not case.passed:
            failed = [a for a in case.assertions if not a.passed]
            summary = "; ".join(f"{a.type}: {a.reason}" for a in failed) or "Assertion failed"
            fail_el = ET.SubElement(
                testcase,
                "failure",
                attrib={
                    "message": summary,
                    "type": "AssertionFailure",
                },
            )
            details = "\n".join(
                f"[{a.type}] score={a.score:.3f} reason={a.reason}" for a in case.assertions
            )
            fail_el.text = f"{details}\n\nOutput:\n{case.output}"

    ET.indent(testsuites, space="  ")
    xml_body = ET.tostring(testsuites, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'


def render_html_report(run: EvalRun, comparison: RunComparison | None = None) -> str:
    """Render a standalone dark-mode HTML evaluation report with strict XSS escaping."""
    case_rows: list[str] = []
    for case in run.cases:
        badge_cls = "badge-pass" if case.passed else "badge-fail"
        badge_txt = "PASS" if case.passed else "FAIL"
        assertion_items = []
        for a in case.assertions:
            a_cls = "a-pass" if a.passed else "a-fail"
            a_mark = "✓" if a.passed else "✗"
            assertion_items.append(
                f'<li class="{a_cls}">'
                f"<strong>{a_mark} {_esc(a.type)}</strong> "
                f'<span class="muted">({a.score:.2f})</span>: {_esc(a.reason)}'
                "</li>"
            )
        if case.error:
            assertion_items.append(
                f'<li class="a-fail"><strong>Error</strong>: {_esc(case.error)}</li>'
            )
        assertions_html = (
            f'<ul class="assertions">{"".join(assertion_items)}</ul>'
            if assertion_items
            else '<span class="muted">No assertions</span>'
        )
        case_rows.append(
            "<tr>"
            f"<td><code>{_esc(case.case_id)}</code></td>"
            f'<td><span class="badge {badge_cls}">{badge_txt}</span></td>'
            f"<td>{case.score:.3f}</td>"
            f"<td>{case.latency_ms:.1f} ms</td>"
            f'<td><pre class="code-box">{_esc(case.output)}</pre></td>'
            f"<td>{assertions_html}</td>"
            "</tr>"
        )

    comparison_section = ""
    if comparison is not None:
        diff_rows: list[str] = []
        for diff in comparison.case_diffs:
            diff_cls = f"diff-{_esc(diff.status)}"
            sa = f"{diff.run_a_score:.3f}" if diff.run_a_score is not None else "—"
            sb = f"{diff.run_b_score:.3f}" if diff.run_b_score is not None else "—"
            diff_rows.append(
                "<tr>"
                f"<td><code>{_esc(diff.case_id)}</code></td>"
                f'<td><span class="badge {diff_cls}">{_esc(diff.status.upper())}</span></td>'
                f"<td>{sa}</td>"
                f"<td>{sb}</td>"
                f"<td>{diff.score_delta:+.3f}</td>"
                f"<td>{diff.latency_delta_ms:+.1f} ms</td>"
                "</tr>"
            )
        comparison_section = f"""
        <section class="panel">
          <h2>Regression Comparison ({_esc(comparison.run_a.id)} → {_esc(comparison.run_b.id)})</h2>
          <div class="kpi-grid">
            <div class="kpi">
              <div class="kpi-label">Pass Rate Delta</div>
              <div class="kpi-val">{comparison.pass_rate_delta * 100:+.1f}%</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Avg Score Delta</div>
              <div class="kpi-val">{comparison.avg_score_delta:+.3f}</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Improved</div>
              <div class="kpi-val pass-txt">{comparison.improved_count}</div>
            </div>
            <div class="kpi">
              <div class="kpi-label">Regressed</div>
              <div class="kpi-val fail-txt">{comparison.regressed_count}</div>
            </div>
          </div>
          <table>
            <thead>
              <tr>
                <th>Case ID</th><th>Status</th><th>Score A</th>
                <th>Score B</th><th>Score Δ</th><th>Latency Δ</th>
              </tr>
            </thead>
            <tbody>{"".join(diff_rows)}</tbody>
          </table>
        </section>
        """

    pass_pct = f"{run.pass_rate * 100:.1f}%"
    pass_color_cls = "pass-txt" if run.pass_rate >= 0.8 else "fail-txt"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prompt Eval Report — {_esc(run.suite_name)}</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --panel: #121826;
      --border: #232d42;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #60a5fa;
      --pass: #22c55e;
      --fail: #ef4444;
      --warn: #f59e0b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 2rem;
      background: var(--bg);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      line-height: 1.5;
    }}
    .container {{ max-width: 1200px; margin: 0 auto; display: grid; gap: 1.5rem; }}
    .header {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: baseline; gap: 1rem;
    }}
    h1, h2 {{ margin: 0; font-weight: 600; }}
    h1 {{ font-size: 1.6rem; color: #f9fafb; }}
    h2 {{ font-size: 1.15rem; margin-bottom: 1rem; color: #f3f4f6; }}
    .meta {{ color: var(--muted); font-size: 0.9rem; }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      overflow-x: auto;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 1rem;
      margin-bottom: 1rem;
    }}
    .kpi {{
      background: #0f1522;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.9rem 1rem;
    }}
    .kpi-label {{
      font-size: 0.78rem; text-transform: uppercase;
      letter-spacing: 0.05em; color: var(--muted);
    }}
    .kpi-val {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
    .pass-txt {{ color: var(--pass); }}
    .fail-txt {{ color: var(--fail); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{
      text-align: left; padding: 0.75rem;
      border-bottom: 1px solid var(--border); vertical-align: top;
    }}
    th {{
      color: var(--muted); font-weight: 600; font-size: 0.8rem;
      text-transform: uppercase; letter-spacing: 0.04em;
    }}
    .badge {{
      display: inline-block;
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .badge-pass, .diff-improved {{
      background: rgba(34, 197, 94, 0.15);
      color: var(--pass); border: 1px solid rgba(34, 197, 94, 0.35);
    }}
    .badge-fail, .diff-regressed {{
      background: rgba(239, 68, 68, 0.15);
      color: var(--fail); border: 1px solid rgba(239, 68, 68, 0.35);
    }}
    .diff-unchanged {{
      background: rgba(156, 163, 175, 0.15);
      color: var(--muted); border: 1px solid rgba(156, 163, 175, 0.3);
    }}
    .diff-added, .diff-removed {{
      background: rgba(245, 158, 11, 0.15);
      color: var(--warn); border: 1px solid rgba(245, 158, 11, 0.35);
    }}
    .code-box {{
      margin: 0;
      padding: 0.55rem 0.75rem;
      background: #0a0e17;
      border: 1px solid var(--border);
      border-radius: 8px;
      max-width: 360px;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 0.8rem;
      color: #d1d5db;
    }}
    .assertions {{
      margin: 0; padding-left: 1.1rem; font-size: 0.82rem;
      display: grid; gap: 0.25rem;
    }}
    .a-pass {{ color: #86efac; }}
    .a-fail {{ color: #fca5a5; }}
    .muted {{ color: var(--muted); }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--accent);
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="header">
      <div>
        <h1>Prompt Eval Report: {_esc(run.suite_name)}</h1>
        <div class="meta">
          Run <code>{_esc(run.id)}</code> · Version <code>{_esc(run.prompt_version)}</code> ·
          Provider <code>{_esc(run.provider)}/{_esc(run.model)}</code> ·
          {_esc(run.created_at)}
        </div>
      </div>
    </header>

    <section class="panel">
      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Pass Rate</div>
          <div class="kpi-val {pass_color_cls}">{pass_pct}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Cases Passed</div>
          <div class="kpi-val">{run.passed_cases} / {run.total_cases}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Avg Score</div>
          <div class="kpi-val">{run.avg_score:.3f}</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Avg / P95 Latency</div>
          <div class="kpi-val">{run.avg_latency_ms:.1f} / {run.p95_latency_ms:.1f} ms</div>
        </div>
      </div>
    </section>

    {comparison_section}

    <section class="panel">
      <h2>Case Results</h2>
      <table>
        <thead>
          <tr>
            <th>Case ID</th>
            <th>Status</th>
            <th>Score</th>
            <th>Latency</th>
            <th>Model Output</th>
            <th>Assertions</th>
          </tr>
        </thead>
        <tbody>
          {"".join(case_rows)}
        </tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
