"""Evaluation assertion engine supporting 10 deterministic and LLM-rubric scorers."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from prompt_eval.models import AssertionResult, AssertionSpec, AssertionType, EvalCase

JudgeCallable = Callable[[str, str, str | None], Awaitable[tuple[float, str]]]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "must",
        "of",
        "on",
        "or",
        "response",
        "should",
        "that",
        "the",
        "to",
        "with",
    }
)


def tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric word tokens from text."""
    return set(_TOKEN_RE.findall(text.lower()))


def compute_jaccard(text_a: str, text_b: str) -> float:
    """Compute token Jaccard similarity between two strings."""
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def _lookup_json_key(data: dict[str, Any], key: str) -> bool:
    """Check presence of top-level or dot-separated nested key in a JSON object."""
    if key in data:
        return True
    current: Any = data
    for part in key.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False
    return True


def _parse_json_object(output: str) -> tuple[Any | None, str | None]:
    """Attempt to parse JSON from output string, returning `(data, error_message)`."""
    stripped = output.strip()
    if not stripped:
        return None, "Output is empty"
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})"


def _score_exact(spec: AssertionSpec, output: str, expected: str | None) -> AssertionResult:
    target = spec.value if spec.value is not None else expected
    if target is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="No expected value provided for exact assertion",
        )
    lhs = output.strip() if spec.strip_whitespace else output
    rhs = str(target).strip() if spec.strip_whitespace else str(target)
    passed = lhs.lower() == rhs.lower() if not spec.case_sensitive else lhs == rhs
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=spec.weight,
        reason="Exact match" if passed else f"Expected '{rhs}', got '{lhs[:120]}'",
        expected=rhs,
        actual=lhs[:120],
    )


def _score_contains(spec: AssertionSpec, output: str, expected: str | None) -> AssertionResult:
    needle = spec.value if spec.value is not None else expected
    if needle is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="No target substring provided for contains assertion",
        )
    needles = [str(item) for item in needle] if isinstance(needle, list) else [str(needle)]
    haystack = output if spec.case_sensitive else output.lower()
    matched = [
        item for item in needles if (item if spec.case_sensitive else item.lower()) in haystack
    ]
    passed = len(matched) == len(needles)
    score = len(matched) / len(needles) if needles else 1.0
    missing = [item for item in needles if item not in matched]
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=round(score, 4),
        weight=spec.weight,
        reason=(
            "All expected substrings found"
            if passed
            else f"Missing substring(s): {', '.join(missing)}"
        ),
        expected=needles if len(needles) > 1 else needles[0],
        actual=output[:120],
    )


def _score_not_contains(spec: AssertionSpec, output: str) -> AssertionResult:
    forbidden = spec.value
    if forbidden is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="No forbidden value provided for not_contains assertion",
        )
    items = [str(item) for item in forbidden] if isinstance(forbidden, list) else [str(forbidden)]
    haystack = output if spec.case_sensitive else output.lower()
    found = [item for item in items if (item if spec.case_sensitive else item.lower()) in haystack]
    passed = len(found) == 0
    score = (len(items) - len(found)) / len(items) if items else 1.0
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=round(score, 4),
        weight=spec.weight,
        reason=(
            "No forbidden substrings present"
            if passed
            else f"Found forbidden substring(s): {', '.join(found)}"
        ),
        expected=f"not containing {items}",
        actual=found,
    )


def _score_regex(spec: AssertionSpec, output: str) -> AssertionResult:
    if spec.value is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="No regex pattern provided",
        )
    pattern = str(spec.value)
    flags = 0 if spec.case_sensitive else re.IGNORECASE
    try:
        match = re.search(pattern, output, flags=flags | re.MULTILINE)
    except re.error as exc:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason=f"Invalid regex '{pattern}': {exc}",
            expected=pattern,
        )
    passed = match is not None
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=spec.weight,
        reason=(
            f"Matched pattern '{pattern}'" if passed else f"Output did not match regex '{pattern}'"
        ),
        expected=pattern,
        actual=match.group(0) if match else output[:120],
    )


def _score_json_valid(spec: AssertionSpec, output: str) -> AssertionResult:
    data, error = _parse_json_object(output)
    passed = error is None
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=spec.weight,
        reason="Output is valid JSON" if passed else str(error),
        expected="valid JSON",
        actual=type(data).__name__ if passed else output[:120],
    )


def _score_json_keys(spec: AssertionSpec, output: str) -> AssertionResult:
    required = spec.keys if spec.keys is not None else spec.value
    if not isinstance(required, list) or not required:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="json_keys assertion requires a non-empty list of keys",
        )

    data, error = _parse_json_object(output)
    if error is not None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason=f"Cannot inspect keys: {error}",
            expected=required,
        )
    if not isinstance(data, dict):
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason=f"Expected JSON object (dict), got {type(data).__name__}",
            expected=required,
            actual=type(data).__name__,
        )

    req_keys = [str(k) for k in required]
    present = [k for k in req_keys if _lookup_json_key(data, k)]
    missing = [k for k in req_keys if k not in present]
    passed = len(missing) == 0
    score = len(present) / len(req_keys)
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=round(score, 4),
        weight=spec.weight,
        reason=(
            f"All required JSON keys present ({len(present)}/{len(req_keys)})"
            if passed
            else f"Missing JSON key(s): {', '.join(missing)}"
        ),
        expected=req_keys,
        actual=list(data.keys()),
    )


def _score_max_chars(spec: AssertionSpec, output: str) -> AssertionResult:
    limit_raw = spec.value if spec.value is not None else spec.threshold
    if limit_raw is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="max_chars assertion requires a numeric limit",
        )
    limit = int(limit_raw)
    actual_len = len(output)
    passed = actual_len <= limit
    if passed:
        score = 1.0
    elif actual_len > 0 and limit > 0:
        score = round(max(0.0, min(1.0, limit / actual_len)), 4)
    else:
        score = 0.0
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=score,
        weight=spec.weight,
        reason=(
            f"Length {actual_len} <= {limit} chars"
            if passed
            else f"Length {actual_len} exceeds limit of {limit} chars"
        ),
        expected=f"<= {limit}",
        actual=actual_len,
    )


def _score_latency_ms_lt(spec: AssertionSpec, latency_ms: float) -> AssertionResult:
    limit_raw = spec.threshold if spec.threshold is not None else spec.value
    if limit_raw is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="latency_ms_lt assertion requires a millisecond limit",
        )
    limit = float(limit_raw)
    passed = latency_ms < limit
    if passed:
        score = 1.0
    elif latency_ms > 0 and limit > 0:
        score = round(max(0.0, min(1.0, limit / latency_ms)), 4)
    else:
        score = 0.0
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=score,
        weight=spec.weight,
        reason=(
            f"Latency {latency_ms:.2f}ms < {limit:.2f}ms"
            if passed
            else f"Latency {latency_ms:.2f}ms >= {limit:.2f}ms"
        ),
        expected=f"< {limit:.2f}ms",
        actual=round(latency_ms, 2),
    )


def _score_token_jaccard(spec: AssertionSpec, output: str, expected: str | None) -> AssertionResult:
    reference = spec.value if isinstance(spec.value, str) else expected
    threshold = spec.threshold
    if isinstance(spec.value, dict):
        reference = spec.value.get("expected", expected)
        threshold = float(spec.value.get("threshold", threshold or 0.5))
    elif isinstance(spec.value, (int, float)) and threshold is None:
        threshold = float(spec.value)
        reference = expected

    if reference is None:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="token_jaccard requires a reference string in `value` or case `expected`",
        )

    eff_threshold = 0.5 if threshold is None else float(threshold)
    similarity = compute_jaccard(output, str(reference))
    passed = similarity >= eff_threshold
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=round(similarity, 4),
        weight=spec.weight,
        reason=(
            f"Token Jaccard {similarity:.3f} >= {eff_threshold:.3f}"
            if passed
            else f"Token Jaccard {similarity:.3f} < {eff_threshold:.3f}"
        ),
        expected=f">= {eff_threshold:.3f} vs '{str(reference)[:80]}'",
        actual=round(similarity, 4),
    )


def deterministic_rubric_score(
    rubric: str, output: str, expected: str | None = None
) -> tuple[float, str]:
    """Score an output deterministically against a natural-language rubric.

    Evaluates non-emptiness, structural expectations (e.g. JSON mention),
    keyword alignment with the rubric and optional `expected` text, and
    returns `(score_0_to_1, explanation)`.
    """
    stripped = output.strip()
    if not stripped:
        return 0.0, "Deterministic rubric: empty output"

    rubric_lower = rubric.lower()
    rubric_tokens = tokenize(rubric) - _STOPWORDS
    output_tokens = tokenize(stripped)

    signals: list[float] = []
    notes: list[str] = []

    if expected:
        expected_tokens = tokenize(expected) - _STOPWORDS
        if expected_tokens:
            overlap = len(expected_tokens & output_tokens) / len(expected_tokens)
            signals.append(overlap)
            notes.append(f"expected_overlap={overlap:.2f}")

    if rubric_tokens:
        rubric_cov = len(rubric_tokens & output_tokens) / len(rubric_tokens)
        # Rubric text often mixes meta-instructions with domain terms, so cap scaling cleanly
        scaled_cov = min(1.0, rubric_cov * 1.5)
        signals.append(scaled_cov)
        notes.append(f"rubric_coverage={scaled_cov:.2f}")

    if "json" in rubric_lower:
        data, err = _parse_json_object(stripped)
        json_ok = 1.0 if err is None and data is not None else 0.0
        signals.append(json_ok)
        notes.append(f"json_ok={json_ok:.1f}")

    # Check explicit quoted terms inside the rubric (e.g. "must mention 'refund'")
    quoted_terms = re.findall(r"['\"]([^'\"]{2,40})['\"]", rubric)
    if quoted_terms:
        hits = sum(1 for term in quoted_terms if term.lower() in stripped.lower())
        quoted_score = hits / len(quoted_terms)
        signals.append(quoted_score)
        notes.append(f"quoted_terms={hits}/{len(quoted_terms)}")

    # Conciseness / brevity bonus if requested
    if "concise" in rubric_lower or "brief" in rubric_lower:
        brevity_score = 1.0 if len(stripped) <= 600 else max(0.2, 600 / len(stripped))
        signals.append(brevity_score)
        notes.append(f"brevity={brevity_score:.2f}")

    if not signals:
        # Fallback coherence check when rubric has only stopwords
        score = 0.8 if len(output_tokens) >= 3 else 0.4
        return score, f"Deterministic rubric: heuristic baseline ({len(output_tokens)} tokens)"

    final_score = round(sum(signals) / len(signals), 4)
    return final_score, f"Deterministic rubric ({', '.join(notes)})"


async def _score_llm_rubric(
    spec: AssertionSpec,
    output: str,
    expected: str | None,
    judge_fn: JudgeCallable | None,
) -> AssertionResult:
    rubric = spec.rubric or (str(spec.value) if spec.value is not None else None)
    if not rubric:
        return AssertionResult(
            type=spec.type.value,
            passed=False,
            score=0.0,
            weight=spec.weight,
            reason="llm_rubric assertion requires `rubric` or `value`",
        )

    threshold = 0.7 if spec.threshold is None else float(spec.threshold)
    if judge_fn is not None:
        raw_score, reason = await judge_fn(rubric, output, expected)
    else:
        raw_score, reason = deterministic_rubric_score(rubric, output, expected)

    clamped = max(0.0, min(1.0, float(raw_score)))
    passed = clamped >= threshold
    return AssertionResult(
        type=spec.type.value,
        passed=passed,
        score=round(clamped, 4),
        weight=spec.weight,
        reason=f"{reason} [score={clamped:.2f}, threshold={threshold:.2f}]",
        expected=f">= {threshold:.2f}",
        actual=round(clamped, 4),
    )


async def evaluate_assertion(
    spec: AssertionSpec,
    *,
    output: str,
    expected: str | None = None,
    latency_ms: float = 0.0,
    judge_fn: JudgeCallable | None = None,
) -> AssertionResult:
    """Evaluate a single assertion specification against a model output."""
    match spec.type:
        case AssertionType.EXACT:
            return _score_exact(spec, output, expected)
        case AssertionType.CONTAINS:
            return _score_contains(spec, output, expected)
        case AssertionType.NOT_CONTAINS:
            return _score_not_contains(spec, output)
        case AssertionType.REGEX:
            return _score_regex(spec, output)
        case AssertionType.JSON_VALID:
            return _score_json_valid(spec, output)
        case AssertionType.JSON_KEYS:
            return _score_json_keys(spec, output)
        case AssertionType.MAX_CHARS:
            return _score_max_chars(spec, output)
        case AssertionType.LATENCY_MS_LT:
            return _score_latency_ms_lt(spec, latency_ms)
        case AssertionType.TOKEN_JACCARD:
            return _score_token_jaccard(spec, output, expected)
        case AssertionType.LLM_RUBRIC:
            return await _score_llm_rubric(spec, output, expected, judge_fn)


async def score_case(
    case: EvalCase,
    *,
    output: str,
    latency_ms: float = 0.0,
    error: str | None = None,
    judge_fn: JudgeCallable | None = None,
) -> tuple[bool, float, list[AssertionResult]]:
    """Evaluate all assertions for a case and return `(passed, weighted_score, results)`."""
    if error is not None:
        return (
            False,
            0.0,
            [
                AssertionResult(
                    type="provider_execution",
                    passed=False,
                    score=0.0,
                    weight=1.0,
                    reason=f"Provider error: {error}",
                )
            ],
        )

    if not case.assertions:
        if case.expected is not None:
            fallback = await evaluate_assertion(
                AssertionSpec(type=AssertionType.EXACT, value=case.expected),
                output=output,
                expected=case.expected,
                latency_ms=latency_ms,
                judge_fn=judge_fn,
            )
            return fallback.passed, fallback.score, [fallback]
        return True, 1.0, []

    results: list[AssertionResult] = []
    for assertion in case.assertions:
        res = await evaluate_assertion(
            assertion,
            output=output,
            expected=case.expected,
            latency_ms=latency_ms,
            judge_fn=judge_fn,
        )
        results.append(res)

    total_weight = sum(r.weight for r in results)
    weighted_score = (
        sum(r.score * r.weight for r in results) / total_weight if total_weight > 0 else 1.0
    )
    all_passed = all(r.passed for r in results)
    return all_passed, round(weighted_score, 4), results
