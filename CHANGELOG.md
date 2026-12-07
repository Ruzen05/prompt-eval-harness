# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-07

### Added
- Async SQLite persistence layer (`WAL`, `foreign_keys=ON`, `schema_migrations`, serialized write lock) storing `eval_runs` and `case_results`.
- YAML evaluation suite loader and `{{var}}` template renderer with strict validation (`services/suite_loader.py`).
- Comprehensive 10-type assertion scoring engine (`exact`, `contains`, `not_contains`, `regex`, `json_valid`, `json_keys`, `max_chars`, `latency_ms_lt`, `token_jaccard`, `llm_rubric`).
- Async concurrent runner (`asyncio.Semaphore`) across Ollama, Gemini, OpenAI-compatible, `echo`, and `template` providers plus `compare_runs` regression diffing.
- Dark-mode XSS-escaped HTML, Markdown, JSON, and JUnit XML report exporters.
- Typer + Rich CLI (`run`, `compare`, `history`, `validate`, `serve`) and `python -m prompt_eval`.
- FastAPI dark-mode Prompt Eval Dashboard and REST API (`/`, `/api/runs`, `/api/runs/{id}`, `/api/run`, `/api/compare`, `/health`).
- Sample suite `samples/support_classifier.yaml`, Dockerfile, and GitHub Actions CI workflow.
