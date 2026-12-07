"""Tests for mocked Ollama/Gemini/OpenAI runners, SQLite WAL persistence, and regression diffing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from prompt_eval.db import Database
from prompt_eval.models import (
    AssertionSpec,
    AssertionType,
    EvalCase,
    EvalSuite,
    ProviderKind,
    ProviderSpec,
)
from prompt_eval.services.runner import compare_runs, run_suite
from prompt_eval.services.suite_loader import SuiteValidationError, parse_suite_yaml


def _sample_suite(provider: ProviderSpec) -> EvalSuite:
    return EvalSuite(
        name="triage-suite",
        prompt_version="1.0.0",
        system_prompt="Return JSON.",
        prompt_template="Ticket for {{tier}}: {{subject}}",
        providers=[provider],
        cases=[
            EvalCase(
                id="case_billing",
                variables={"tier": "enterprise", "subject": "Double charge"},
                expected='{"category": "billing"}',
                assertions=[
                    AssertionSpec(type=AssertionType.JSON_VALID),
                    AssertionSpec(type=AssertionType.JSON_KEYS, keys=["category"]),
                    AssertionSpec(type=AssertionType.CONTAINS, value="billing"),
                ],
            ),
            EvalCase(
                id="case_security",
                variables={"tier": "pro", "subject": "Unauthorized key"},
                expected='{"category": "security"}',
                assertions=[
                    AssertionSpec(type=AssertionType.JSON_VALID),
                    AssertionSpec(type=AssertionType.CONTAINS, value="security"),
                ],
            ),
        ],
    )


def test_suite_loader_missing_variable_raises() -> None:
    bad_yaml = """
name: broken
prompt_template: "Hello {{name}} from {{company}}"
cases:
  - id: c1
    variables:
      name: Alice
"""
    with pytest.raises(SuiteValidationError, match="company"):
        parse_suite_yaml(bad_yaml)


@pytest.mark.asyncio
async def test_runner_mocked_ollama_and_sqlite_wal(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        category = "billing" if "Double charge" in user_msg else "security"
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": json.dumps({"category": category})},
                "prompt_eval_count": 18,
                "eval_count": 7,
            },
        )

    transport = httpx.MockTransport(handler)
    db_file = tmp_path / "evals.db"
    db = Database(db_file)
    suite = _sample_suite(
        ProviderSpec(
            name="ollama-local",
            kind=ProviderKind.OLLAMA,
            model="llama3.2",
            base_url="http://mock-ollama:11434",
        )
    )

    run = await run_suite(suite, db=db, persist=True, transport=transport)
    assert run.total_cases == 2
    assert run.passed_cases == 2
    assert run.pass_rate == 1.0
    assert run.cases[0].tokens_in == 18
    assert run.cases[0].tokens_out == 7

    pragmas = await db.get_pragmas()
    assert pragmas["journal_mode"].lower() == "wal"
    assert pragmas["foreign_keys"] == "1"
    assert "001_initial" in await db.get_schema_migrations()

    loaded = await db.get_run(run.id)
    assert loaded is not None
    assert loaded.id == run.id
    assert len(loaded.cases) == 2
    assert loaded.cases[0].case_id == "case_billing"


@pytest.mark.asyncio
async def test_runner_mocked_gemini(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert "generateContent" in request.url.path
        assert request.url.params.get("key") == "test-gemini-key"
        body = json.loads(request.content.decode("utf-8"))
        text_prompt = body["contents"][0]["parts"][0]["text"]
        category = "billing" if "Double charge" in text_prompt else "security"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps({"category": category})}]}}
                ],
                "usageMetadata": {"promptTokenCount": 14, "candidatesTokenCount": 6},
            },
        )

    transport = httpx.MockTransport(handler)
    db = Database(tmp_path / "gemini.db")
    suite = _sample_suite(
        ProviderSpec(
            name="gemini-flash",
            kind=ProviderKind.GEMINI,
            model="gemini-2.0-flash",
            base_url="https://mock-gemini.local",
        )
    )

    run = await run_suite(suite, db=db, persist=True, transport=transport)
    assert run.passed_cases == 2
    assert run.cases[1].tokens_out == 6


@pytest.mark.asyncio
async def test_runner_mocked_openai_and_regression_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    # Baseline run: case_billing passes, case_security fails (returns wrong category)
    def baseline_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test-openai-key"
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        content = (
            '{"category": "billing"}' if "Double charge" in user_msg else '{"category": "general"}'
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    # Candidate run: case_billing regresses (invalid JSON), case_security improves (correct JSON)
    def candidate_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        content = "not valid json" if "Double charge" in user_msg else '{"category": "security"}'
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 22, "completion_tokens": 6},
            },
        )

    db = Database(tmp_path / "compare.db")
    provider = ProviderSpec(
        name="openai-mini",
        kind=ProviderKind.OPENAI,
        model="gpt-4o-mini",
        base_url="https://mock-openai.local/v1",
    )
    suite_a = _sample_suite(provider)
    suite_b = _sample_suite(provider)
    suite_b.prompt_version = "1.1.0"

    run_a = await run_suite(
        suite_a, db=db, persist=True, transport=httpx.MockTransport(baseline_handler)
    )
    run_b = await run_suite(
        suite_b, db=db, persist=True, transport=httpx.MockTransport(candidate_handler)
    )

    assert run_a.passed_cases == 1
    assert run_b.passed_cases == 1

    diff = compare_runs(run_a, run_b)
    assert diff.improved_count == 1
    assert diff.regressed_count == 1
    assert diff.unchanged_count == 0
    by_id = {d.case_id: d for d in diff.case_diffs}
    assert by_id["case_billing"].status == "regressed"
    assert by_id["case_security"].status == "improved"
