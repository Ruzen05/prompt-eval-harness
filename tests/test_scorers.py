"""Tests for all 10 evaluation assertion scorers and weighted case scoring."""

from __future__ import annotations

import pytest

from prompt_eval.models import AssertionSpec, AssertionType, EvalCase
from prompt_eval.services.scorers import evaluate_assertion, score_case


@pytest.mark.asyncio
async def test_exact_assertion() -> None:
    pass_res = await evaluate_assertion(
        AssertionSpec(type=AssertionType.EXACT, value="Billing"),
        output="  billing  ",
    )
    assert pass_res.passed is True
    assert pass_res.score == 1.0

    fail_res = await evaluate_assertion(
        AssertionSpec(type=AssertionType.EXACT, value="Billing", case_sensitive=True),
        output="billing",
    )
    assert fail_res.passed is False
    assert fail_res.score == 0.0


@pytest.mark.asyncio
async def test_contains_and_not_contains_assertions() -> None:
    contains_ok = await evaluate_assertion(
        AssertionSpec(type=AssertionType.CONTAINS, value=["refund", "invoice"]),
        output="We have processed a refund for your invoice.",
    )
    assert contains_ok.passed is True
    assert contains_ok.score == 1.0

    contains_partial = await evaluate_assertion(
        AssertionSpec(type=AssertionType.CONTAINS, value=["refund", "escalated"]),
        output="We have processed a refund.",
    )
    assert contains_partial.passed is False
    assert contains_partial.score == 0.5

    not_contains_ok = await evaluate_assertion(
        AssertionSpec(type=AssertionType.NOT_CONTAINS, value=["password", "secret"]),
        output="Account reset instructions sent.",
    )
    assert not_contains_ok.passed is True

    not_contains_fail = await evaluate_assertion(
        AssertionSpec(type=AssertionType.NOT_CONTAINS, value="forbidden"),
        output="This contains a FORBIDDEN phrase.",
    )
    assert not_contains_fail.passed is False
    assert not_contains_fail.score == 0.0


@pytest.mark.asyncio
async def test_regex_assertion() -> None:
    ok = await evaluate_assertion(
        AssertionSpec(type=AssertionType.REGEX, value=r'"priority"\s*:\s*"p[1-3]"'),
        output='{"priority": "p1"}',
    )
    assert ok.passed is True
    assert ok.score == 1.0

    invalid_re = await evaluate_assertion(
        AssertionSpec(type=AssertionType.REGEX, value="[unclosed"),
        output="hello",
    )
    assert invalid_re.passed is False
    assert "Invalid regex" in invalid_re.reason


@pytest.mark.asyncio
async def test_json_valid_and_json_keys_assertions() -> None:
    valid_res = await evaluate_assertion(
        AssertionSpec(type=AssertionType.JSON_VALID),
        output='{"category": "billing", "meta": {"tier": "pro"}}',
    )
    assert valid_res.passed is True

    invalid_res = await evaluate_assertion(
        AssertionSpec(type=AssertionType.JSON_VALID),
        output="{not json}",
    )
    assert invalid_res.passed is False

    keys_ok = await evaluate_assertion(
        AssertionSpec(
            type=AssertionType.JSON_KEYS,
            keys=["category", "meta.tier"],
        ),
        output='{"category": "billing", "meta": {"tier": "pro"}}',
    )
    assert keys_ok.passed is True
    assert keys_ok.score == 1.0

    keys_partial = await evaluate_assertion(
        AssertionSpec(type=AssertionType.JSON_KEYS, value=["category", "priority"]),
        output='{"category": "billing"}',
    )
    assert keys_partial.passed is False
    assert keys_partial.score == 0.5


@pytest.mark.asyncio
async def test_max_chars_and_latency_ms_lt_assertions() -> None:
    len_ok = await evaluate_assertion(
        AssertionSpec(type=AssertionType.MAX_CHARS, value=10),
        output="short",
    )
    assert len_ok.passed is True

    len_fail = await evaluate_assertion(
        AssertionSpec(type=AssertionType.MAX_CHARS, value=5),
        output="too long text",
    )
    assert len_fail.passed is False
    assert 0.0 < len_fail.score < 1.0

    lat_ok = await evaluate_assertion(
        AssertionSpec(type=AssertionType.LATENCY_MS_LT, threshold=500.0),
        output="ok",
        latency_ms=120.5,
    )
    assert lat_ok.passed is True

    lat_fail = await evaluate_assertion(
        AssertionSpec(type=AssertionType.LATENCY_MS_LT, threshold=100.0),
        output="ok",
        latency_ms=250.0,
    )
    assert lat_fail.passed is False
    assert lat_fail.score == pytest.approx(0.4, abs=1e-3)


@pytest.mark.asyncio
async def test_token_jaccard_assertion() -> None:
    ok = await evaluate_assertion(
        AssertionSpec(type=AssertionType.TOKEN_JACCARD, threshold=0.6),
        output="Refund duplicate charge on enterprise invoice immediately",
        expected="Refund duplicate charge on invoice immediately",
    )
    assert ok.passed is True
    assert ok.score >= 0.6

    fail = await evaluate_assertion(
        AssertionSpec(
            type=AssertionType.TOKEN_JACCARD, value="completely unrelated topic", threshold=0.5
        ),
        output="Refund duplicate charge on invoice",
    )
    assert fail.passed is False
    assert fail.score < 0.5


@pytest.mark.asyncio
async def test_llm_rubric_deterministic_and_judge_callback() -> None:
    det_pass = await evaluate_assertion(
        AssertionSpec(
            type=AssertionType.LLM_RUBRIC,
            rubric="Must be valid JSON mentioning 'security' and revoking keys.",
            threshold=0.6,
        ),
        output='{"category": "security", "action": "revoke compromised keys"}',
        expected='{"category": "security", "action": "revoke keys"}',
    )
    assert det_pass.passed is True
    assert det_pass.score >= 0.6

    det_fail = await evaluate_assertion(
        AssertionSpec(
            type=AssertionType.LLM_RUBRIC,
            rubric="Must be valid JSON mentioning 'refund'.",
            threshold=0.7,
        ),
        output="",
    )
    assert det_fail.passed is False
    assert det_fail.score == 0.0

    async def fake_judge(rubric: str, output: str, expected: str | None) -> tuple[float, str]:
        assert "polite" in rubric
        return 0.92, "Judge approved polite response"

    judge_res = await evaluate_assertion(
        AssertionSpec(
            type=AssertionType.LLM_RUBRIC,
            rubric="Response must be polite and accurate.",
            threshold=0.8,
        ),
        output="Thank you for reaching out!",
        judge_fn=fake_judge,
    )
    assert judge_res.passed is True
    assert judge_res.score == 0.92
    assert "Judge approved" in judge_res.reason


@pytest.mark.asyncio
async def test_score_case_weighted_aggregation_and_error() -> None:
    case = EvalCase(
        id="c1",
        assertions=[
            AssertionSpec(type=AssertionType.CONTAINS, value="ok", weight=3.0),
            AssertionSpec(type=AssertionType.EXACT, value="exact match", weight=1.0),
        ],
    )
    passed, score, results = await score_case(case, output="ok but not exact", latency_ms=10.0)
    assert passed is False
    assert len(results) == 2
    assert score == pytest.approx(0.75, abs=1e-4)

    err_passed, err_score, err_results = await score_case(
        case, output="", latency_ms=5.0, error="TimeoutError: timed out"
    )
    assert err_passed is False
    assert err_score == 0.0
    assert err_results[0].type == "provider_execution"
