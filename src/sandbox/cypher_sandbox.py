import json
import time
from typing import Any

from langchain_neo4j import Neo4jGraph
from neo4j import READ_ACCESS, unit_of_work

from neo4j.exceptions import Neo4jError
from neo4j.graph import Node, Path, Relationship
from pydantic import BaseModel

from src.config import settings
from src.sandbox.cypher_validator import CypherValidationError, validate_and_prepare_cypher


STRIPPED_PROPERTIES = {"embedding", "search_text"}


class SandboxResult(BaseModel):
    ok: bool
    cypher: str
    rows: list[dict[str, Any]] = []
    row_count: int = 0
    execution_ms: float = 0.0
    error: str | None = None
    error_type: str | None = None


def _sanitize_value(value: Any, max_field_char: int = 2500) -> Any:
    if isinstance(value, Node):
        props = {
            k: _sanitize_value(v, max_field_char)
            for k, v in dict(value).items()
            if k not in STRIPPED_PROPERTIES
        }
        return {"_labels": list(value.labels), **props}
    if isinstance(value, Relationship):
        props = {
            k: _sanitize_value(v, max_field_char)
            for k, v in dict(value).items()
            if k not in STRIPPED_PROPERTIES
        }
        return {"_type": value.type, **props}
    if isinstance(value, Path):
        return {
            "nodes": [_sanitize_value(n, max_field_char) for n in value.nodes],
            "relationships": [r.type for r in value.relationships],
        }
    if isinstance(value, list):
        return [_sanitize_value(v, max_field_char) for v in value[:50]]
    if isinstance(value, dict):
        return {
            k: _sanitize_value(v, max_field_char)
            for k, v in value.items()
            if k not in STRIPPED_PROPERTIES
        }
    if isinstance(value, str) and len(value) > max_field_char:
        return value[:max_field_char] + "... [truncated]"
    return value


class CypherSandbox:
    def __init__(
            self,
            max_rows: int = 25,
            max_hops: int = 4,
            timeout_sec: float = 5.0,
            max_total_chars: int = 14000,
    ) -> None:

        self.max_rows = max_rows
        self.max_hops = max_hops
        self.timeout_sec = timeout_sec
        self.max_total_chars = max_total_chars
        self.graph = Neo4jGraph(
            url=settings.neo4j_uri,
            username=settings.neo4j_user,
            password=settings.neo4j_password,
            database=settings.neo4j_database,
            refresh_schema=False,
            driver_config={"notifications_min_severity": "OFF"},
        )
        self.driver = self.graph._driver



    def close(self) -> None:
        self.driver.close()

    def execute(self, cypher: str, params: dict[str, Any] | None = None) -> SandboxResult:
        t0 = time.perf_counter()

        try:
            safe_cypher = validate_and_prepare_cypher(cypher, max_rows=self.max_rows, max_hops=self.max_hops)
        except CypherValidationError as exc:
            return SandboxResult(
                ok=False,
                cypher=cypher,
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
                error=str(exc),
                error_type="ValidationError",
            )


        @unit_of_work(timeout=self.timeout_sec)
        def _run_read_tx(tx) -> list[dict[str, Any]]:
            explain_summary = tx.run(f"EXPLAIN {safe_cypher}", params or {}).consume()

            if explain_summary.query_type != "r":
                raise CypherValidationError(
                    f"Neo4j EXPLAIN rejected non-read query_type='{explain_summary.query_type}'."
                )

            result = tx.run(safe_cypher, params or {})
            return [dict(record) for record in result]

        try:
            with self.driver.session(
                database=settings.neo4j_database,
                default_access_mode=READ_ACCESS,
            ) as session:
                raw_rows = session.execute_read(_run_read_tx)

            # Layer 4: Sanitize and cap total payload size
            sanitized_rows: list[dict[str, Any]] = []
            running_chars = 0
            for row in raw_rows:
                clean_row = {k: _sanitize_value(v) for k, v in row.items()}
                row_size = len(json.dumps(clean_row, ensure_ascii=False, default=str))
                if running_chars + row_size > self.max_total_chars and sanitized_rows:
                    break
                sanitized_rows.append(clean_row)
                running_chars += row_size

            return SandboxResult(
                ok=True,
                cypher=safe_cypher,
                rows=sanitized_rows,
                row_count=len(sanitized_rows),
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        except CypherValidationError as exc:
            return SandboxResult(
                ok=False,
                cypher=safe_cypher,
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
                error=str(exc),
                error_type="ValidationError",
            )
        except Neo4jError as exc:
            return SandboxResult(
                ok=False,
                cypher=safe_cypher,
                execution_ms=round((time.perf_counter() - t0) * 1000, 2),
                error=f"{exc.code}: {exc.message}",
                error_type=type(exc).__name__,
            )