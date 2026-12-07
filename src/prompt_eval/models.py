"""Domain models for evaluation suites, results, runs, and regression comparisons."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class AssertionType(StrEnum):
    """Supported evaluation assertion types."""

    EXACT = "exact"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    REGEX = "regex"
    JSON_VALID = "json_valid"
    JSON_KEYS = "json_keys"
    MAX_CHARS = "max_chars"
    LATENCY_MS_LT = "latency_ms_lt"
    TOKEN_JACCARD = "token_jaccard"
    LLM_RUBRIC = "llm_rubric"


class ProviderKind(StrEnum):
    """Supported LLM and deterministic provider backends."""

    OLLAMA = "ollama"
    GEMINI = "gemini"
    OPENAI = "openai"
    ECHO = "echo"
    TEMPLATE = "template"


class AssertionSpec(BaseModel):
    """Configuration for a single assertion inside an evaluation case."""

    type: AssertionType
    value: Any = None
    threshold: float | None = Field(default=None, ge=0.0)
    weight: float = Field(default=1.0, gt=0.0)
    rubric: str | None = None
    keys: list[str] | None = None
    case_sensitive: bool = False
    strip_whitespace: bool = True
    description: str | None = None


class ProviderSpec(BaseModel):
    """Configuration for a model provider referenced by an evaluation suite."""

    name: str
    kind: ProviderKind
    model: str = ""
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    response_template: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """A single test case inside an evaluation suite."""

    id: str
    description: str = ""
    variables: dict[str, Any] = Field(default_factory=dict)
    expected: str | None = None
    assertions: list[AssertionSpec] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    mock_output: str | None = None


class EvalSuite(BaseModel):
    """Validated prompt evaluation suite loaded from YAML."""

    name: str
    description: str = ""
    prompt_version: str = "1.0.0"
    system_prompt: str = ""
    prompt_template: str
    providers: list[ProviderSpec] = Field(default_factory=list)
    cases: list[EvalCase]
    pass_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AssertionResult(BaseModel):
    """Outcome of evaluating one assertion against a model output."""

    type: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(default=1.0, gt=0.0)
    reason: str = ""
    expected: Any = None
    actual: Any = None


class CaseResult(BaseModel):
    """Outcome of running and scoring one evaluation case."""

    id: int | None = None
    run_id: str
    case_id: str
    provider: str
    model: str
    rendered_prompt: str
    output: str
    expected: str | None = None
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    error: str | None = None
    assertions: list[AssertionResult] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class EvalRun(BaseModel):
    """Aggregated evaluation run persisted in SQLite."""

    id: str
    suite_name: str
    prompt_version: str
    provider: str
    model: str
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_score: float = Field(ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    min_latency_ms: float = Field(ge=0.0)
    max_latency_ms: float = Field(ge=0.0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    status: str = "completed"
    created_at: str
    suite_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)


DiffStatus = Literal["improved", "regressed", "unchanged", "added", "removed"]


class CaseDiff(BaseModel):
    """Per-case regression comparison between baseline (run_a) and candidate (run_b)."""

    case_id: str
    status: DiffStatus
    run_a_passed: bool | None = None
    run_b_passed: bool | None = None
    run_a_score: float | None = None
    run_b_score: float | None = None
    score_delta: float = 0.0
    latency_delta_ms: float = 0.0
    run_a_output: str | None = None
    run_b_output: str | None = None


class RunComparison(BaseModel):
    """Full regression comparison summary between two evaluation runs."""

    run_a: EvalRun
    run_b: EvalRun
    pass_rate_delta: float
    avg_score_delta: float
    avg_latency_delta_ms: float
    improved_count: int = Field(ge=0)
    regressed_count: int = Field(ge=0)
    unchanged_count: int = Field(ge=0)
    added_count: int = Field(default=0, ge=0)
    removed_count: int = Field(default=0, ge=0)
    case_diffs: list[CaseDiff] = Field(default_factory=list)
