# prompt-eval-harness

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)](.github/workflows/ci.yml)

A production-grade LLM prompt evaluation harness featuring declarative YAML suites, async concurrent multi-provider execution, 10 deterministic & LLM-rubric scorers, regression diffing across prompt versions, async SQLite WAL persistence, CI-ready JUnit/HTML/Markdown/JSON reports, a Typer + Rich CLI, and a dark-mode FastAPI dashboard.

## Architecture

```mermaid
flowchart LR
    A["YAML Suite<br/>(cases & assertions)"] --> B["Prompt Renderer<br/>({{var}} substitution)"]
    B --> C["LLM Runner<br/>(Semaphore + Ollama/Gemini/OpenAI/Echo)"]
    C --> D["Scorers<br/>(10 assertion engines)"]
    D --> E["Regression Diff & Reports<br/>(SQLite WAL, HTML, JUnit XML, MD, JSON)"]
```

## Quick Start

```bash
# Install dependencies with uv
uv sync --python 3.12

# Validate a prompt eval suite
uv run prompt-eval validate samples/support_classifier.yaml

# Run the suite with the deterministic offline template provider
uv run prompt-eval run samples/support_classifier.yaml \
  --provider template \
  --out-html reports/latest.html \
  --out-junit reports/junit.xml

# View run history
uv run prompt-eval history

# Compare two runs for regressions
uv run prompt-eval compare <run_a_id> <run_b_id> --fail-on-regression

# Launch the dark-mode FastAPI dashboard
uv run prompt-eval serve --port 8000
```

You can also invoke the CLI via `python -m prompt_eval`.

## Assertion Reference

| Assertion | Description | Key Fields |
| --- | --- | --- |
| `exact` | Exact match against expected string (`strip_whitespace`, `case_sensitive` options) | `value` (or `case.expected`) |
| `contains` | Output contains substring or all substrings in list | `value` |
| `not_contains` | Output excludes forbidden substring(s) | `value` |
| `regex` | Matches regular expression (`re.IGNORECASE` unless `case_sensitive: true`) | `value` |
| `json_valid` | Output parses cleanly as valid JSON | — |
| `json_keys` | Output is a JSON object containing all required keys (supports dot paths) | `keys` or `value` |
| `max_chars` | Character length `<= limit` | `value` or `threshold` |
| `latency_ms_lt` | Provider response latency `< threshold` ms | `threshold` or `value` |
| `token_jaccard` | Word-token Jaccard overlap `>= threshold` vs expected output | `threshold`, `value` |
| `llm_rubric` | Scores output against rubric via judge LLM callback or deterministic rubric scorer | `rubric`, `threshold` |

## Supported Providers

Configure providers inside your YAML suite or override on the CLI via `--provider` / `--model`:

- **`ollama`**: Local Ollama chat API (`OLLAMA_BASE_URL`, default `http://localhost:11434`)
- **`gemini`**: Google Gemini `generateContent` API (`GEMINI_API_KEY`)
- **`openai`**: OpenAI & OpenAI-compatible `/chat/completions` endpoints (`OPENAI_API_KEY`, `OPENAI_BASE_URL`)
- **`template`**: Deterministic offline renderer using `response_template` or `case.expected`
- **`echo`**: Deterministic echo of `case.mock_output` or rendered prompt

## CLI & CI/CD Integration

`prompt-eval run` enforces `--min-pass-rate` (default `0.8`) and exits with code `1` if the suite fails the threshold, making it drop-in ready for GitHub Actions. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml) for automated linting, testing, and suite validation.

```yaml
- name: Run prompt evaluation gate
  run: |
    uv run prompt-eval run samples/support_classifier.yaml \
      --min-pass-rate 0.9 \
      --out-junit reports/prompt-eval-junit.xml \
      --out-html reports/prompt-eval.html
```

## Docker

```bash
docker build -t prompt-eval-harness .
docker run --rm -p 8000:8000 -e PROMPT_EVAL_DB_PATH=/data/evals.db prompt-eval-harness
```

## Web Dashboard & API

Start the FastAPI dashboard with `uv run prompt-eval serve`:

- `GET /` — Dark-mode Prompt Eval Dashboard
- `GET /api/runs` — List evaluation runs
- `GET /api/runs/{id}` — Inspect run & per-case assertion results
- `POST /api/run` — Execute a suite by `suite_path` or inline `suite_yaml`
- `GET /api/compare?run_a=...&run_b=...` — Per-case regression diff
- `GET /health` — Health check & stored run count

## License

[MIT](LICENSE) © 2026 Ruzen05
