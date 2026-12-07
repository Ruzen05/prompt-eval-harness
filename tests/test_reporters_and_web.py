"""Tests for HTML/JUnit/Markdown/JSON reporters, FastAPI dashboard API, and Typer CLI."""

from __future__ import annotations

import asyncio
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from prompt_eval.cli import app as cli_app
from prompt_eval.db import Database
from prompt_eval.models import AssertionResult, CaseResult, EvalRun
from prompt_eval.services.reporters import (
    render_html_report,
    render_json_report,
    render_junit_xml,
    render_markdown_report,
)
from prompt_eval.web import create_app


def _make_run(run_id: str = "run001") -> EvalRun:
    xss_payload = '<script>alert("xss")</script>'
    return EvalRun(
        id=run_id,
        suite_name=f"suite-{xss_payload}",
        prompt_version="1.0.0",
        provider="template",
        model="deterministic-v1",
        total_cases=2,
        passed_cases=1,
        failed_cases=1,
        pass_rate=0.5,
        avg_score=0.65,
        avg_latency_ms=12.5,
        p95_latency_ms=20.0,
        min_latency_ms=5.0,
        max_latency_ms=20.0,
        duration_ms=25.0,
        created_at="2026-12-07T12:00:00+00:00",
        cases=[
            CaseResult(
                run_id=run_id,
                case_id="case_pass",
                provider="template",
                model="deterministic-v1",
                rendered_prompt="prompt 1",
                output='{"ok": true}',
                passed=True,
                score=1.0,
                latency_ms=5.0,
                assertions=[
                    AssertionResult(
                        type="json_valid",
                        passed=True,
                        score=1.0,
                        reason="Output is valid JSON",
                    )
                ],
            ),
            CaseResult(
                run_id=run_id,
                case_id="case_xss",
                provider="template",
                model="deterministic-v1",
                rendered_prompt="prompt 2",
                output=f"bad output {xss_payload}",
                passed=False,
                score=0.3,
                latency_ms=20.0,
                assertions=[
                    AssertionResult(
                        type="contains",
                        passed=False,
                        score=0.3,
                        reason=f"Missing substring {xss_payload}",
                    )
                ],
            ),
        ],
    )


def test_html_report_escapes_xss_and_renders_dark_mode() -> None:
    run = _make_run()
    html_doc = render_html_report(run)
    assert '<script>alert("xss")</script>' not in html_doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc
    assert "Prompt Eval Report" in html_doc
    assert "#0b0f17" in html_doc


def test_junit_xml_markdown_and_json_reporters() -> None:
    run = _make_run()
    junit = render_junit_xml(run)
    root = ET.fromstring(junit)
    assert root.tag == "testsuites"
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "1"
    testcases = root.findall(".//testcase")
    assert len(testcases) == 2
    failure_nodes = root.findall(".//failure")
    assert len(failure_nodes) == 1

    md = render_markdown_report(run)
    assert "# Prompt Eval Report" in md
    assert "case_pass" in md

    parsed_json = json.loads(render_json_report(run))
    assert parsed_json["run"]["id"] == "run001"
    assert len(parsed_json["run"]["cases"]) == 2


def test_fastapi_dashboard_and_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "web_test.db"
    web_app = create_app(db_path=db_file)
    sample_path = Path(__file__).resolve().parents[1] / "samples" / "support_classifier.yaml"

    with TestClient(web_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        dash = client.get("/")
        assert dash.status_code == 200
        assert "Prompt Eval Dashboard" in dash.text

        run1_resp = client.post(
            "/api/run",
            json={"suite_path": str(sample_path), "provider": "template"},
        )
        assert run1_resp.status_code == 200
        run1 = run1_resp.json()
        assert run1["total_cases"] == 5
        assert run1["pass_rate"] == 1.0

        run2_resp = client.post(
            "/api/run",
            json={"suite_path": str(sample_path), "provider": "echo"},
        )
        assert run2_resp.status_code == 200
        run2 = run2_resp.json()
        assert run2["pass_rate"] < 1.0

        runs_list = client.get("/api/runs")
        assert runs_list.status_code == 200
        assert len(runs_list.json()["runs"]) == 2

        detail = client.get(f"/api/runs/{run1['id']}")
        assert detail.status_code == 200
        assert len(detail.json()["cases"]) == 5

        missing = client.get("/api/runs/does-not-exist")
        assert missing.status_code == 404

        cmp_resp = client.get(
            "/api/compare",
            params={"run_a": run2["id"], "run_b": run1["id"]},
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["improved_count"] >= 1


def test_cli_validate_run_history_and_compare(tmp_path: Path) -> None:
    runner = CliRunner()
    sample_path = Path(__file__).resolve().parents[1] / "samples" / "support_classifier.yaml"
    db_file = tmp_path / "cli.db"
    out_html = tmp_path / "report.html"
    out_junit = tmp_path / "junit.xml"

    val_res = runner.invoke(cli_app, ["validate", str(sample_path)])
    assert val_res.exit_code == 0
    assert "Suite is valid" in val_res.stdout

    run_res = runner.invoke(
        cli_app,
        [
            "run",
            str(sample_path),
            "--provider",
            "template",
            "--min-pass-rate",
            "1.0",
            "--out-html",
            str(out_html),
            "--out-junit",
            str(out_junit),
            "--db-path",
            str(db_file),
        ],
    )
    assert run_res.exit_code == 0
    assert out_html.exists()
    assert out_junit.exists()

    fail_res = runner.invoke(
        cli_app,
        [
            "run",
            str(sample_path),
            "--provider",
            "echo",
            "--min-pass-rate",
            "0.8",
            "--db-path",
            str(db_file),
        ],
    )
    assert fail_res.exit_code == 1

    hist_res = runner.invoke(cli_app, ["history", "--db-path", str(db_file)])
    assert hist_res.exit_code == 0
    assert "Evaluation Run History" in hist_res.stdout
    assert "1.2.0" in hist_res.stdout
    assert "100.0%" in hist_res.stdout

    # Verify CLI compare using the two persisted runs
    runs = asyncio.run(Database(db_file).list_runs())
    assert len(runs) == 2
    echo_run = next(r for r in runs if r.provider == "echo")
    tpl_run = next(r for r in runs if r.provider == "template")
    cmp_res = runner.invoke(
        cli_app,
        ["compare", echo_run.id, tpl_run.id, "--db-path", str(db_file)],
    )
    assert cmp_res.exit_code == 0
    assert "improved" in cmp_res.stdout.lower()
