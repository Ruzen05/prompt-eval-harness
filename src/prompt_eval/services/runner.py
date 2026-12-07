"""Async concurrent evaluation runner and regression comparison engine."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from prompt_eval.config import Settings, get_settings
from prompt_eval.db import Database
from prompt_eval.models import (
    CaseDiff,
    CaseResult,
    DiffStatus,
    EvalCase,
    EvalRun,
    EvalSuite,
    ProviderKind,
    ProviderSpec,
    RunComparison,
)
from prompt_eval.services.scorers import JudgeCallable, score_case
from prompt_eval.services.suite_loader import load_suite, render_template


class ProviderExecutionError(RuntimeError):
    """Raised when an LLM provider invocation fails."""


@dataclass(slots=True)
class ProviderResponse:
    """Normalized response returned by a model or deterministic provider."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0


def resolve_provider(
    suite: EvalSuite,
    provider_name: str | None = None,
    model_override: str | None = None,
    settings: Settings | None = None,
) -> ProviderSpec:
    """Resolve the target `ProviderSpec` from suite definition or defaults."""
    cfg = settings or get_settings()
    chosen_name = provider_name

    if chosen_name is None:
        if suite.providers:
            spec = suite.providers[0].model_copy(deep=True)
        else:
            kind = _infer_provider_kind(cfg.default_provider)
            spec = ProviderSpec(name=cfg.default_provider, kind=kind)
    else:
        matched = next((p for p in suite.providers if p.name == chosen_name), None)
        if matched is not None:
            spec = matched.model_copy(deep=True)
        else:
            kind = _infer_provider_kind(chosen_name)
            spec = ProviderSpec(name=chosen_name, kind=kind)

    if model_override:
        spec.model = model_override
    elif not spec.model:
        spec.model = _default_model_for_kind(spec.kind)

    return spec


def _infer_provider_kind(name: str) -> ProviderKind:
    lowered = name.strip().lower()
    for kind in ProviderKind:
        if kind.value == lowered:
            return kind
    raise ValueError(
        f"Unknown provider '{name}'. Configure it in suite.providers or use one of: "
        f"{', '.join(k.value for k in ProviderKind)}"
    )


def _default_model_for_kind(kind: ProviderKind) -> str:
    defaults = {
        ProviderKind.OLLAMA: "llama3.2",
        ProviderKind.GEMINI: "gemini-2.0-flash",
        ProviderKind.OPENAI: "gpt-4o-mini",
        ProviderKind.ECHO: "echo-v1",
        ProviderKind.TEMPLATE: "template-v1",
    }
    return defaults[kind]


def _resolve_api_key(provider: ProviderSpec, default_env: str, fallback: str) -> str:
    if provider.api_key_env:
        val = os.getenv(provider.api_key_env, "").strip()
        if val:
            return val
    env_val = os.getenv(default_env, "").strip()
    return env_val or fallback


async def _invoke_ollama(
    client: httpx.AsyncClient,
    provider: ProviderSpec,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> ProviderResponse:
    base_url = (provider.base_url or settings.ollama_base_url).rstrip("/")
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, Any] = {
        "model": provider.model or "llama3.2",
        "messages": messages,
        "stream": False,
        "options": {"temperature": provider.temperature},
    }
    if provider.max_tokens is not None:
        payload["options"]["num_predict"] = provider.max_tokens

    resp = await client.post(f"{base_url}/api/chat", json=payload)
    resp.raise_for_status()
    data = resp.json()
    text = ""
    if isinstance(data.get("message"), dict):
        text = str(data["message"].get("content", ""))
    elif "response" in data:
        text = str(data["response"])

    return ProviderResponse(
        text=text,
        tokens_in=int(data.get("prompt_eval_count", 0) or 0),
        tokens_out=int(data.get("eval_count", 0) or 0),
    )


async def _invoke_gemini(
    client: httpx.AsyncClient,
    provider: ProviderSpec,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> ProviderResponse:
    base_url = (provider.base_url or settings.gemini_base_url).rstrip("/")
    api_key = _resolve_api_key(provider, "GEMINI_API_KEY", settings.gemini_api_key)
    if not api_key:
        raise ProviderExecutionError("GEMINI_API_KEY is required for the Gemini provider.")

    model = provider.model or "gemini-2.0-flash"
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": provider.temperature},
    }
    if provider.max_tokens is not None:
        payload["generationConfig"]["maxOutputTokens"] = provider.max_tokens
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    url = f"{base_url}/v1beta/models/{model}:generateContent"
    resp = await client.post(url, params={"key": api_key}, json=payload)
    resp.raise_for_status()
    data = resp.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise ProviderExecutionError(f"Gemini returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))

    usage = data.get("usageMetadata") or {}
    return ProviderResponse(
        text=text,
        tokens_in=int(usage.get("promptTokenCount", 0) or 0),
        tokens_out=int(usage.get("candidatesTokenCount", 0) or 0),
    )


async def _invoke_openai(
    client: httpx.AsyncClient,
    provider: ProviderSpec,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> ProviderResponse:
    base_url = (provider.base_url or settings.openai_base_url).rstrip("/")
    endpoint = (
        f"{base_url}/chat/completions"
        if base_url.endswith("/v1")
        else f"{base_url}/v1/chat/completions"
    )
    api_key = _resolve_api_key(provider, "OPENAI_API_KEY", settings.openai_api_key)

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, Any] = {
        "model": provider.model or "gpt-4o-mini",
        "messages": messages,
        "temperature": provider.temperature,
    }
    if provider.max_tokens is not None:
        payload["max_tokens"] = provider.max_tokens

    resp = await client.post(endpoint, headers=headers, json=payload)
    resp.raise_for_status()
    data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise ProviderExecutionError(f"OpenAI-compatible response missing choices: {data}")
    message = choices[0].get("message") or {}
    text = str(message.get("content", ""))

    usage = data.get("usage") or {}
    return ProviderResponse(
        text=text,
        tokens_in=int(usage.get("prompt_tokens", 0) or 0),
        tokens_out=int(usage.get("completion_tokens", 0) or 0),
    )


def _invoke_deterministic(
    provider: ProviderSpec,
    case: EvalCase,
    rendered_prompt: str,
) -> ProviderResponse:
    if provider.kind == ProviderKind.ECHO:
        text = case.mock_output if case.mock_output is not None else rendered_prompt
    elif case.mock_output is not None:
        text = case.mock_output
    elif provider.response_template is not None:
        context = {
            **case.variables,
            "prompt": rendered_prompt,
            "expected": case.expected or "",
            "case_id": case.id,
        }
        text = render_template(provider.response_template, context, strict=False)
    elif case.expected is not None:
        text = case.expected
    else:
        text = rendered_prompt

    tokens_in = len(rendered_prompt.split())
    tokens_out = len(text.split())
    return ProviderResponse(text=text, tokens_in=tokens_in, tokens_out=tokens_out)


async def invoke_provider(
    client: httpx.AsyncClient,
    provider: ProviderSpec,
    case: EvalCase,
    system_prompt: str,
    rendered_prompt: str,
    settings: Settings,
) -> ProviderResponse:
    """Dispatch prompt execution to the configured provider backend."""
    match provider.kind:
        case ProviderKind.OLLAMA:
            return await _invoke_ollama(client, provider, system_prompt, rendered_prompt, settings)
        case ProviderKind.GEMINI:
            return await _invoke_gemini(client, provider, system_prompt, rendered_prompt, settings)
        case ProviderKind.OPENAI:
            return await _invoke_openai(client, provider, system_prompt, rendered_prompt, settings)
        case ProviderKind.ECHO | ProviderKind.TEMPLATE:
            return _invoke_deterministic(provider, case, rendered_prompt)


def make_llm_judge(
    client: httpx.AsyncClient,
    provider: ProviderSpec,
    settings: Settings,
) -> JudgeCallable:
    """Create an async LLM judge callback backed by the given HTTP provider."""

    async def _judge(rubric: str, output: str, expected: str | None) -> tuple[float, str]:
        judge_system = (
            "You are a strict evaluation judge. Score the candidate output against the rubric "
            "from 0.0 to 1.0. Respond ONLY with JSON: "
            '{"score": <float 0..1>, "reason": "<short explanation>"}.'
        )
        expected_block = f"\nReference expected output:\n{expected}" if expected else ""
        judge_user = f"Rubric:\n{rubric}{expected_block}\n\nCandidate output:\n{output}"
        dummy_case = EvalCase(id="__judge__")
        resp = await invoke_provider(
            client, provider, dummy_case, judge_system, judge_user, settings
        )
        raw = resp.text.strip()
        try:
            parsed = json.loads(raw)
            return float(parsed["score"]), str(parsed.get("reason", "LLM judge score"))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            num_match = re.search(r"(0(?:\.\d+)?|1(?:\.0+)?)", raw)
            if num_match:
                return float(num_match.group(1)), f"LLM judge raw response: {raw[:120]}"
            return 0.0, f"Unparseable judge response: {raw[:120]}"

    return _judge


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] + weight * (sorted_values[high] - sorted_values[low])


async def run_suite(
    suite: EvalSuite,
    *,
    provider_name: str | None = None,
    model_override: str | None = None,
    concurrency: int | None = None,
    db: Database | None = None,
    persist: bool = True,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    judge_fn: JudgeCallable | None = None,
    suite_path: str | None = None,
) -> EvalRun:
    """Execute an evaluation suite concurrently, score all cases, and persist the run."""
    cfg = settings or get_settings()
    provider = resolve_provider(
        suite,
        provider_name=provider_name,
        model_override=model_override,
        settings=cfg,
    )
    eff_concurrency = max(1, concurrency or cfg.concurrency)
    semaphore = asyncio.Semaphore(eff_concurrency)
    run_id = uuid.uuid4().hex[:12]
    started_perf = time.perf_counter()

    owns_client = http_client is None
    if http_client is None:
        http_client = httpx.AsyncClient(
            timeout=cfg.timeout_s,
            transport=transport,
        )

    async def _run_case(case: EvalCase) -> CaseResult:
        async with semaphore:
            rendered_prompt = render_template(suite.prompt_template, case.variables)
            rendered_system = (
                render_template(suite.system_prompt, case.variables) if suite.system_prompt else ""
            )
            case_start = time.perf_counter()
            output_text = ""
            tokens_in = 0
            tokens_out = 0
            error_msg: str | None = None

            try:
                response = await invoke_provider(
                    http_client,
                    provider,
                    case,
                    rendered_system,
                    rendered_prompt,
                    cfg,
                )
                output_text = response.text
                tokens_in = response.tokens_in
                tokens_out = response.tokens_out
            except Exception as exc:  # noqa: BLE001
                error_msg = f"{type(exc).__name__}: {exc}"

            latency_ms = round((time.perf_counter() - case_start) * 1000.0, 3)
            passed, case_score, assertion_results = await score_case(
                case,
                output=output_text,
                latency_ms=latency_ms,
                error=error_msg,
                judge_fn=judge_fn,
            )

            return CaseResult(
                run_id=run_id,
                case_id=case.id,
                provider=provider.name,
                model=provider.model,
                rendered_prompt=rendered_prompt,
                output=output_text,
                expected=case.expected,
                passed=passed,
                score=case_score,
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                error=error_msg,
                assertions=assertion_results,
                tags=case.tags,
            )

    try:
        case_results = list(await asyncio.gather(*(_run_case(case) for case in suite.cases)))
    finally:
        if owns_client:
            await http_client.aclose()

    total_duration_ms = round((time.perf_counter() - started_perf) * 1000.0, 3)
    total_cases = len(case_results)
    passed_cases = sum(1 for c in case_results if c.passed)
    failed_cases = total_cases - passed_cases
    pass_rate = round(passed_cases / total_cases, 4) if total_cases else 0.0
    avg_score = round(sum(c.score for c in case_results) / total_cases, 4) if total_cases else 0.0

    latencies = sorted(c.latency_ms for c in case_results)
    avg_latency_ms = round(sum(latencies) / total_cases, 3) if total_cases else 0.0
    p95_latency_ms = round(_percentile(latencies, 95.0), 3)
    min_latency_ms = round(latencies[0], 3) if latencies else 0.0
    max_latency_ms = round(latencies[-1], 3) if latencies else 0.0

    run = EvalRun(
        id=run_id,
        suite_name=suite.name,
        prompt_version=suite.prompt_version,
        provider=provider.name,
        model=provider.model,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=pass_rate,
        avg_score=avg_score,
        avg_latency_ms=avg_latency_ms,
        p95_latency_ms=p95_latency_ms,
        min_latency_ms=min_latency_ms,
        max_latency_ms=max_latency_ms,
        duration_ms=total_duration_ms,
        status="completed",
        created_at=datetime.now(UTC).isoformat(),
        suite_path=suite_path,
        metadata=suite.metadata,
        cases=case_results,
    )

    if persist:
        store = db or Database(cfg.db_path)
        await store.save_run(run)

    return run


async def run_suite_file(
    suite_path: Path | str,
    **kwargs: Any,
) -> EvalRun:
    """Load an evaluation suite from YAML file and execute it."""
    path = Path(suite_path)
    suite = load_suite(path)
    return await run_suite(suite, suite_path=str(path), **kwargs)


def _classify_case_diff(
    case_a: CaseResult | None,
    case_b: CaseResult | None,
    epsilon: float = 1e-6,
) -> DiffStatus:
    if case_a is None and case_b is not None:
        return "added"
    if case_a is not None and case_b is None:
        return "removed"
    assert case_a is not None and case_b is not None

    if not case_a.passed and case_b.passed:
        return "improved"
    if case_a.passed and not case_b.passed:
        return "regressed"

    delta = case_b.score - case_a.score
    if delta > epsilon:
        return "improved"
    if delta < -epsilon:
        return "regressed"
    return "unchanged"


def compare_runs(run_a: EvalRun, run_b: EvalRun) -> RunComparison:
    """Compute a per-case and aggregate regression diff from `run_a` to `run_b`."""
    map_a = {c.case_id: c for c in run_a.cases}
    map_b = {c.case_id: c for c in run_b.cases}

    ordered_ids: list[str] = [c.case_id for c in run_a.cases]
    for c in run_b.cases:
        if c.case_id not in map_a:
            ordered_ids.append(c.case_id)

    diffs: list[CaseDiff] = []
    improved = 0
    regressed = 0
    unchanged = 0
    added = 0
    removed = 0

    for case_id in ordered_ids:
        ca = map_a.get(case_id)
        cb = map_b.get(case_id)
        status = _classify_case_diff(ca, cb)

        if status == "improved":
            improved += 1
        elif status == "regressed":
            regressed += 1
        elif status == "unchanged":
            unchanged += 1
        elif status == "added":
            added += 1
        elif status == "removed":
            removed += 1

        score_a = ca.score if ca else None
        score_b = cb.score if cb else None
        score_delta = round((score_b or 0.0) - (score_a or 0.0), 4) if (ca and cb) else 0.0
        latency_delta = round(cb.latency_ms - ca.latency_ms, 3) if (ca and cb) else 0.0

        diffs.append(
            CaseDiff(
                case_id=case_id,
                status=status,
                run_a_passed=ca.passed if ca else None,
                run_b_passed=cb.passed if cb else None,
                run_a_score=score_a,
                run_b_score=score_b,
                score_delta=score_delta,
                latency_delta_ms=latency_delta,
                run_a_output=ca.output if ca else None,
                run_b_output=cb.output if cb else None,
            )
        )

    return RunComparison(
        run_a=run_a,
        run_b=run_b,
        pass_rate_delta=round(run_b.pass_rate - run_a.pass_rate, 4),
        avg_score_delta=round(run_b.avg_score - run_a.avg_score, 4),
        avg_latency_delta_ms=round(run_b.avg_latency_ms - run_a.avg_latency_ms, 3),
        improved_count=improved,
        regressed_count=regressed,
        unchanged_count=unchanged,
        added_count=added,
        removed_count=removed,
        case_diffs=diffs,
    )
