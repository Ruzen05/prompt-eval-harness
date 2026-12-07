"""Async SQLite persistence layer with WAL, foreign keys, migrations, and serialized writes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from prompt_eval.models import AssertionResult, CaseResult, EvalRun

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class Database:
    """Async SQLite store for evaluation runs and case results."""

    def __init__(self, db_path: Path | str = ".prompt_eval.db") -> None:
        self.db_path = Path(db_path)
        self._write_lock = asyncio.Lock()
        self._initialized = False

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        try:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
        finally:
            await conn.close()

    async def initialize(self) -> None:
        """Apply any pending SQL migrations in deterministic filename order."""
        async with self._write_lock, self._connect() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            cursor = await conn.execute("SELECT version FROM schema_migrations;")
            applied = {row["version"] for row in await cursor.fetchall()}

            migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
            for migration_file in migration_files:
                version = migration_file.stem
                if version in applied:
                    continue
                sql = migration_file.read_text(encoding="utf-8")
                await conn.executescript(sql)
                await conn.execute("PRAGMA foreign_keys=ON;")
                now_iso = datetime.now(UTC).isoformat()
                await conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                    (version, now_iso),
                )
            await conn.commit()
            self._initialized = True

    async def ensure_initialized(self) -> None:
        """Initialize schema lazily if not yet initialized."""
        if not self._initialized:
            await self.initialize()

    async def save_run(self, run: EvalRun) -> EvalRun:
        """Persist an evaluation run and all associated case results atomically."""
        await self.ensure_initialized()
        async with self._write_lock, self._connect() as conn:
            await conn.execute(
                """
                INSERT INTO eval_runs (
                    id, suite_name, prompt_version, provider, model,
                    total_cases, passed_cases, failed_cases, pass_rate,
                    avg_score, avg_latency_ms, p95_latency_ms, min_latency_ms,
                    max_latency_ms, duration_ms, status, suite_path,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run.id,
                    run.suite_name,
                    run.prompt_version,
                    run.provider,
                    run.model,
                    run.total_cases,
                    run.passed_cases,
                    run.failed_cases,
                    run.pass_rate,
                    run.avg_score,
                    run.avg_latency_ms,
                    run.p95_latency_ms,
                    run.min_latency_ms,
                    run.max_latency_ms,
                    run.duration_ms,
                    run.status,
                    run.suite_path,
                    json.dumps(run.metadata),
                    run.created_at,
                ),
            )

            for case in run.cases:
                assertions_payload = [a.model_dump() for a in case.assertions]
                await conn.execute(
                    """
                    INSERT INTO case_results (
                        run_id, case_id, provider, model, rendered_prompt,
                        output, expected, passed, score, latency_ms,
                        tokens_in, tokens_out, error, assertions_json, tags_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run.id,
                        case.case_id,
                        case.provider,
                        case.model,
                        case.rendered_prompt,
                        case.output,
                        case.expected,
                        1 if case.passed else 0,
                        case.score,
                        case.latency_ms,
                        case.tokens_in,
                        case.tokens_out,
                        case.error,
                        json.dumps(assertions_payload),
                        json.dumps(case.tags),
                    ),
                )
            await conn.commit()
        return run

    async def get_run(self, run_id: str) -> EvalRun | None:
        """Retrieve a single evaluation run along with its case results."""
        await self.ensure_initialized()
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT * FROM eval_runs WHERE id = ?;",
                (run_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None

            cases_cursor = await conn.execute(
                "SELECT * FROM case_results WHERE run_id = ? ORDER BY id ASC;",
                (run_id,),
            )
            case_rows = await cases_cursor.fetchall()

        return self._row_to_run(row, case_rows)

    async def list_runs(
        self,
        limit: int = 50,
        suite_name: str | None = None,
        provider: str | None = None,
    ) -> list[EvalRun]:
        """List stored evaluation runs ordered newest first."""
        await self.ensure_initialized()
        clauses: list[str] = []
        params: list[object] = []
        if suite_name:
            clauses.append("suite_name = ?")
            params.append(suite_name)
        if provider:
            clauses.append("provider = ?")
            params.append(provider)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        async with self._connect() as conn:
            cursor = await conn.execute(
                f"SELECT * FROM eval_runs {where_sql} ORDER BY created_at DESC LIMIT ?;",
                tuple(params),
            )
            rows = await cursor.fetchall()
        return [self._row_to_run(row, []) for row in rows]

    async def count_runs(self) -> int:
        """Return total number of stored evaluation runs."""
        await self.ensure_initialized()
        async with self._connect() as conn:
            cursor = await conn.execute("SELECT COUNT(*) AS cnt FROM eval_runs;")
            row = await cursor.fetchone()
            return int(row["cnt"]) if row else 0

    async def delete_run(self, run_id: str) -> bool:
        """Delete an evaluation run (cascading to case_results)."""
        await self.ensure_initialized()
        async with self._write_lock, self._connect() as conn:
            cursor = await conn.execute(
                "DELETE FROM eval_runs WHERE id = ?;",
                (run_id,),
            )
            await conn.commit()
            return cursor.rowcount > 0

    async def get_schema_migrations(self) -> list[str]:
        """Return applied migration version identifiers."""
        await self.ensure_initialized()
        async with self._connect() as conn:
            cursor = await conn.execute(
                "SELECT version FROM schema_migrations ORDER BY version ASC;"
            )
            rows = await cursor.fetchall()
            return [str(r["version"]) for r in rows]

    async def get_pragmas(self) -> dict[str, str]:
        """Inspect active SQLite journal_mode and foreign_keys settings."""
        await self.ensure_initialized()
        async with self._connect() as conn:
            jm_cursor = await conn.execute("PRAGMA journal_mode;")
            jm_row = await jm_cursor.fetchone()
            fk_cursor = await conn.execute("PRAGMA foreign_keys;")
            fk_row = await fk_cursor.fetchone()
            return {
                "journal_mode": str(jm_row[0]) if jm_row else "",
                "foreign_keys": str(fk_row[0]) if fk_row else "",
            }

    @staticmethod
    def _row_to_run(row: aiosqlite.Row, case_rows: list[aiosqlite.Row]) -> EvalRun:
        cases: list[CaseResult] = []
        for crow in case_rows:
            raw_assertions = json.loads(crow["assertions_json"] or "[]")
            assertions = [AssertionResult(**item) for item in raw_assertions]
            tags = json.loads(crow["tags_json"] or "[]")
            cases.append(
                CaseResult(
                    id=crow["id"],
                    run_id=crow["run_id"],
                    case_id=crow["case_id"],
                    provider=crow["provider"],
                    model=crow["model"],
                    rendered_prompt=crow["rendered_prompt"],
                    output=crow["output"],
                    expected=crow["expected"],
                    passed=bool(crow["passed"]),
                    score=float(crow["score"]),
                    latency_ms=float(crow["latency_ms"]),
                    tokens_in=int(crow["tokens_in"]),
                    tokens_out=int(crow["tokens_out"]),
                    error=crow["error"],
                    assertions=assertions,
                    tags=tags,
                )
            )

        return EvalRun(
            id=row["id"],
            suite_name=row["suite_name"],
            prompt_version=row["prompt_version"],
            provider=row["provider"],
            model=row["model"],
            total_cases=int(row["total_cases"]),
            passed_cases=int(row["passed_cases"]),
            failed_cases=int(row["failed_cases"]),
            pass_rate=float(row["pass_rate"]),
            avg_score=float(row["avg_score"]),
            avg_latency_ms=float(row["avg_latency_ms"]),
            p95_latency_ms=float(row["p95_latency_ms"]),
            min_latency_ms=float(row["min_latency_ms"]),
            max_latency_ms=float(row["max_latency_ms"]),
            duration_ms=float(row["duration_ms"]),
            status=row["status"],
            suite_path=row["suite_path"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
            cases=cases,
        )
