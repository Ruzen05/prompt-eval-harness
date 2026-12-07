"""FastAPI web API and dark-mode Prompt Eval Dashboard."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from prompt_eval.config import get_settings
from prompt_eval.db import Database
from prompt_eval.models import EvalRun, RunComparison
from prompt_eval.services.runner import compare_runs, run_suite
from prompt_eval.services.suite_loader import (
    SuiteValidationError,
    load_suite,
    parse_suite_yaml,
)


class RunRequest(BaseModel):
    """Request body for `POST /api/run`."""

    suite_path: str | None = Field(default=None, description="Path to a YAML suite on disk.")
    suite_yaml: str | None = Field(default=None, description="Raw YAML suite content.")
    provider: str | None = Field(default=None, description="Provider name or kind override.")
    model: str | None = Field(default=None, description="Model name override.")
    concurrency: int | None = Field(default=None, ge=1, le=64)


def _get_db(request: Request) -> Database:
    return request.app.state.db


def create_app(db_path: Path | str | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    settings = get_settings(db_path=db_path)
    database = Database(settings.db_path)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        await app_instance.state.db.initialize()
        yield

    app_instance = FastAPI(
        title="Prompt Eval Harness",
        version="0.1.0",
        description="Dark-mode prompt evaluation dashboard and REST API.",
        lifespan=lifespan,
    )
    app_instance.state.settings = settings
    app_instance.state.db = database

    @app_instance.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    @app_instance.get("/health")
    async def health(request: Request) -> dict[str, object]:
        db = _get_db(request)
        count = await db.count_runs()
        return {
            "status": "ok",
            "db_path": str(db.db_path),
            "runs_count": count,
        }

    @app_instance.get("/api/runs")
    async def api_list_runs(
        request: Request,
        limit: int = Query(50, ge=1, le=200),
        suite: str | None = Query(None),
        provider: str | None = Query(None),
    ) -> dict[str, list[EvalRun]]:
        db = _get_db(request)
        runs = await db.list_runs(limit=limit, suite_name=suite, provider=provider)
        return {"runs": runs}

    @app_instance.get("/api/runs/{run_id}", response_model=EvalRun)
    async def api_get_run(request: Request, run_id: str) -> EvalRun:
        db = _get_db(request)
        run = await db.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return run

    @app_instance.post("/api/run", response_model=EvalRun)
    async def api_run_eval(request: Request, body: RunRequest) -> EvalRun:
        db = _get_db(request)
        cfg = request.app.state.settings

        if not body.suite_path and not body.suite_yaml:
            raise HTTPException(
                status_code=400,
                detail="Provide either `suite_path` or `suite_yaml`.",
            )

        try:
            if body.suite_yaml:
                suite = parse_suite_yaml(body.suite_yaml)
                suite_path_str = body.suite_path
            else:
                assert body.suite_path is not None
                suite = load_suite(body.suite_path)
                suite_path_str = body.suite_path
        except SuiteValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            return await run_suite(
                suite,
                provider_name=body.provider,
                model_override=body.model,
                concurrency=body.concurrency,
                db=db,
                persist=True,
                settings=cfg,
                suite_path=suite_path_str,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app_instance.get("/api/compare", response_model=RunComparison)
    async def api_compare_runs(
        request: Request,
        run_a: str = Query(..., description="Baseline run ID"),
        run_b: str = Query(..., description="Candidate run ID"),
    ) -> RunComparison:
        db = _get_db(request)
        baseline = await db.get_run(run_a)
        if baseline is None:
            raise HTTPException(status_code=404, detail=f"Baseline run '{run_a}' not found")
        candidate = await db.get_run(run_b)
        if candidate is None:
            raise HTTPException(status_code=404, detail=f"Candidate run '{run_b}' not found")
        return compare_runs(baseline, candidate)

    return app_instance


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prompt Eval Dashboard</title>
  <style>
    :root {
      --bg: #090d16;
      --surface: #111827;
      --surface-2: #0d1320;
      --border: #1f2937;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --pass: #22c55e;
      --fail: #ef4444;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 1.5rem 2rem 3rem;
      background: radial-gradient(circle at top right, #131c31, var(--bg) 55%);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    .wrap { max-width: 1280px; margin: 0 auto; display: grid; gap: 1.25rem; }
    header {
      display: flex; justify-content: space-between; align-items: center;
      flex-wrap: wrap; gap: 1rem;
    }
    h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }
    h2 { margin: 0 0 0.85rem; font-size: 1.05rem; color: #e5e7eb; }
    .subtitle { color: var(--muted); font-size: 0.9rem; }
    .grid-2 {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 1.25rem;
    }
    .kpis {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.9rem;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.1rem 1.25rem;
    }
    .kpi-label {
      font-size: 0.75rem; color: var(--muted);
      text-transform: uppercase; letter-spacing: 0.05em;
    }
    .kpi-val { font-size: 1.55rem; font-weight: 700; margin-top: 0.3rem; }
    label { display: block; font-size: 0.8rem; color: var(--muted); margin-bottom: 0.3rem; }
    input, select, textarea {
      width: 100%;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.55rem 0.7rem;
      font-size: 0.88rem;
      margin-bottom: 0.75rem;
    }
    button {
      background: #0284c7;
      color: white;
      border: none;
      border-radius: 8px;
      padding: 0.55rem 1rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { background: #0369a1; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td {
      text-align: left; padding: 0.65rem 0.6rem;
      border-bottom: 1px solid var(--border); vertical-align: top;
    }
    th { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; }
    tr.clickable { cursor: pointer; }
    tr.clickable:hover { background: rgba(56, 189, 248, 0.06); }
    .badge {
      display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px;
      font-size: 0.74rem; font-weight: 700;
    }
    .pass { background: rgba(34, 197, 94, 0.15); color: var(--pass); }
    .fail { background: rgba(239, 68, 68, 0.15); color: var(--fail); }
    .warn { background: rgba(245, 158, 11, 0.15); color: var(--warn); }
    .muted { color: var(--muted); }
    code {
      color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    pre {
      margin: 0; white-space: pre-wrap; word-break: break-word;
      background: var(--surface-2); padding: 0.5rem; border-radius: 6px; font-size: 0.78rem;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Prompt Eval Dashboard</h1>
        <div class="subtitle">
          Multi-provider LLM evaluation runs, assertion telemetry &amp; regression diffing
        </div>
      </div>
      <button type="button" onclick="refreshAll()">Refresh</button>
    </header>

    <section class="kpis" id="kpis">
      <div class="card">
        <div class="kpi-label">Total Runs</div>
        <div class="kpi-val" id="kpi-total">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Latest Pass Rate</div>
        <div class="kpi-val" id="kpi-pass">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Latest Avg Score</div>
        <div class="kpi-val" id="kpi-score">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Latest Avg Latency</div>
        <div class="kpi-val" id="kpi-latency">—</div>
      </div>
    </section>

    <div class="grid-2">
      <section class="card">
        <h2>Trigger Evaluation Run</h2>
        <label for="suite-path">Suite Path (optional if YAML provided)</label>
        <input id="suite-path" value="samples/support_classifier.yaml" />
        <label for="provider-name">Provider Override (optional)</label>
        <input id="provider-name" placeholder="template / echo / ollama / openai / gemini" />
        <label for="suite-yaml">Or Paste Suite YAML</label>
        <textarea id="suite-yaml" rows="4"
          placeholder="Leave blank to load from suite path above"></textarea>
        <button type="button" onclick="triggerRun()">Run Evaluation</button>
        <span id="run-status" class="subtitle" style="margin-left: 0.75rem;"></span>
      </section>

      <section class="card">
        <h2>Compare Runs (Regression Diff)</h2>
        <label for="run-a">Baseline (Run A)</label>
        <select id="run-a"></select>
        <label for="run-b">Candidate (Run B)</label>
        <select id="run-b"></select>
        <button type="button" onclick="compareSelected()">Compare Runs</button>
        <div id="compare-out" style="margin-top: 0.9rem;"></div>
      </section>
    </div>

    <section class="card">
      <h2>Recent Runs <span class="subtitle">(click a row to inspect cases)</span></h2>
      <table>
        <thead>
          <tr>
            <th>Run ID</th>
            <th>Suite</th>
            <th>Version</th>
            <th>Provider / Model</th>
            <th>Pass Rate</th>
            <th>Avg Score</th>
            <th>Avg / P95 Latency</th>
            <th>Created</th>
          </tr>
        </thead>
        <tbody id="runs-body"></tbody>
      </table>
    </section>

    <section class="card" id="detail-card" style="display:none;">
      <h2 id="detail-title">Run Details</h2>
      <table>
        <thead>
          <tr>
            <th>Case ID</th>
            <th>Status</th>
            <th>Score</th>
            <th>Latency</th>
            <th>Output</th>
            <th>Assertions</th>
          </tr>
        </thead>
        <tbody id="detail-body"></tbody>
      </table>
    </section>
  </div>

  <script>
    function esc(str) {
      return String(str ?? "").replace(/[&<>"']/g, function(ch) {
        return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
      });
    }

    async function refreshAll() {
      const res = await fetch("/api/runs?limit=50");
      const data = await res.json();
      const runs = data.runs || [];

      document.getElementById("kpi-total").textContent = String(runs.length);
      if (runs.length > 0) {
        const latest = runs[0];
        const passEl = document.getElementById("kpi-pass");
        passEl.textContent = (latest.pass_rate * 100).toFixed(1) + "%";
        document.getElementById("kpi-score").textContent = latest.avg_score.toFixed(3);
        const latEl = document.getElementById("kpi-latency");
        latEl.textContent = latest.avg_latency_ms.toFixed(1) + " ms";
      }

      const tbody = document.getElementById("runs-body");
      tbody.innerHTML = runs.map(function(r) {
        const badgeCls = r.pass_rate >= 0.8 ? "pass" : "fail";
        const pct = (r.pass_rate * 100).toFixed(1);
        const passLabel = pct + '% (' + r.passed_cases + '/' + r.total_cases + ')';
        return '<tr class="clickable" onclick="loadRunDetail(\'' + esc(r.id) + '\')">'
          + '<td><code>' + esc(r.id) + '</code></td>'
          + '<td>' + esc(r.suite_name) + '</td>'
          + '<td><code>' + esc(r.prompt_version) + '</code></td>'
          + '<td>' + esc(r.provider) + '/' + esc(r.model) + '</td>'
          + '<td><span class="badge ' + badgeCls + '">' + passLabel + '</span></td>'
          + '<td>' + r.avg_score.toFixed(3) + '</td>'
          + '<td>' + r.avg_latency_ms.toFixed(1) + ' / ' + r.p95_latency_ms.toFixed(1) + ' ms</td>'
          + '<td class="muted">' + esc(r.created_at.slice(0, 19).replace("T", " ")) + '</td>'
          + '</tr>';
      }).join("");

      const opts = runs.map(function(r) {
        const label = esc(r.id) + ' — ' + esc(r.suite_name)
          + ' v' + esc(r.prompt_version) + ' (' + esc(r.provider) + ')';
        return '<option value="' + esc(r.id) + '">' + label + '</option>';
      }).join("");
      document.getElementById("run-a").innerHTML = opts;
      document.getElementById("run-b").innerHTML = opts;
      if (runs.length > 1) {
        document.getElementById("run-a").selectedIndex = 1;
        document.getElementById("run-b").selectedIndex = 0;
      }
    }

    async function loadRunDetail(runId) {
      const res = await fetch("/api/runs/" + encodeURIComponent(runId));
      if (!res.ok) return;
      const run = await res.json();
      document.getElementById("detail-card").style.display = "block";
      const titleText = "Run " + run.id + " — " + run.suite_name
        + " (" + run.provider + "/" + run.model + ")";
      document.getElementById("detail-title").textContent = titleText;
      const tbody = document.getElementById("detail-body");
      tbody.innerHTML = (run.cases || []).map(function(c) {
        const badge = c.passed
          ? '<span class="badge pass">PASS</span>'
          : '<span class="badge fail">FAIL</span>';
        const asserts = (c.assertions || []).map(function(a) {
          const mark = a.passed ? "✓" : "✗";
          return '<div>' + mark + ' <strong>' + esc(a.type) + '</strong> ('
            + a.score.toFixed(2) + '): ' + esc(a.reason) + '</div>';
        }).join("");
        return '<tr>'
          + '<td><code>' + esc(c.case_id) + '</code></td>'
          + '<td>' + badge + '</td>'
          + '<td>' + c.score.toFixed(3) + '</td>'
          + '<td>' + c.latency_ms.toFixed(1) + ' ms</td>'
          + '<td><pre>' + esc(c.output) + '</pre></td>'
          + '<td>' + asserts + '</td>'
          + '</tr>';
      }).join("");
    }

    async function triggerRun() {
      const statusEl = document.getElementById("run-status");
      statusEl.textContent = "Running...";
      const payload = {
        suite_path: document.getElementById("suite-path").value.trim() || null,
        suite_yaml: document.getElementById("suite-yaml").value.trim() || null,
        provider: document.getElementById("provider-name").value.trim() || null
      };
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) {
        statusEl.textContent = "Error: " + (data.detail || res.status);
        return;
      }
      const pct = (data.pass_rate * 100).toFixed(1);
      statusEl.textContent = "Completed run " + data.id + " (" + pct + "% pass)";
      await refreshAll();
      await loadRunDetail(data.id);
    }

    async function compareSelected() {
      const runA = document.getElementById("run-a").value;
      const runB = document.getElementById("run-b").value;
      if (!runA || !runB) return;
      const url = "/api/compare?run_a=" + encodeURIComponent(runA)
        + "&run_b=" + encodeURIComponent(runB);
      const res = await fetch(url);
      const data = await res.json();
      if (!res.ok) {
        document.getElementById("compare-out").textContent = data.detail || "Compare failed";
        return;
      }
      const rows = (data.case_diffs || []).map(function(d) {
        const cls = d.status === "improved"
          ? "pass"
          : (d.status === "regressed" ? "fail" : "warn");
        return '<tr>'
          + '<td><code>' + esc(d.case_id) + '</code></td>'
          + '<td><span class="badge ' + cls + '">' + esc(d.status.toUpperCase()) + '</span></td>'
          + '<td>' + (d.run_a_score !== null ? d.run_a_score.toFixed(3) : "-") + '</td>'
          + '<td>' + (d.run_b_score !== null ? d.run_b_score.toFixed(3) : "-") + '</td>'
          + '<td>' + (d.score_delta >= 0 ? "+" : "") + d.score_delta.toFixed(3) + '</td>'
          + '</tr>';
      }).join("");
      const summaryLine = '<div class="subtitle" style="margin-bottom:0.5rem;">Pass Rate Δ: '
        + (data.pass_rate_delta * 100).toFixed(1) + '% · Improved: '
        + data.improved_count + ' · Regressed: ' + data.regressed_count + '</div>';
      const tblHead = '<table><thead><tr><th>Case</th><th>Diff</th>'
        + '<th>A</th><th>B</th><th>Δ</th></tr></thead><tbody>';
      const outEl = document.getElementById("compare-out");
      outEl.innerHTML = summaryLine + tblHead + rows + '</tbody></table>';
    }

    refreshAll();
  </script>
</body>
</html>
"""

app = create_app()
