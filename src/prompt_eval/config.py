"""Configuration management backed by environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration for prompt-eval-harness."""

    db_path: Path
    concurrency: int
    timeout_s: float
    default_provider: str
    openai_api_key: str
    openai_base_url: str
    gemini_api_key: str
    gemini_base_url: str
    ollama_base_url: str
    host: str
    port: int


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def get_settings(db_path: Path | str | None = None) -> Settings:
    """Load settings from environment variables (reading `.env` if present)."""
    load_dotenv(override=False)

    resolved_db = Path(
        db_path if db_path is not None else os.getenv("PROMPT_EVAL_DB_PATH", ".prompt_eval.db")
    )

    return Settings(
        db_path=resolved_db,
        concurrency=max(1, _parse_int(os.getenv("PROMPT_EVAL_CONCURRENCY"), 5)),
        timeout_s=max(1.0, _parse_float(os.getenv("PROMPT_EVAL_TIMEOUT_S"), 60.0)),
        default_provider=os.getenv("PROMPT_EVAL_DEFAULT_PROVIDER", "template").strip()
        or "template",
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_base_url=os.getenv(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"
        ).rstrip("/"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        host=os.getenv("PROMPT_EVAL_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_parse_int(os.getenv("PROMPT_EVAL_PORT"), 8000),
    )
