import re


class CypherValidationError(ValueError):
    """Raised when a generated Cypher query violates sandbox safety rules."""



FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b("
    r"CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|"
    r"ALTER|GRANT|REVOKE|DENY|TERMINATE|LOAD\s+CSV|"
    r"START|USING\s+PERIODIC"
    r")\b",
    re.IGNORECASE,
)


CALL_PROC_RE = re.compile(r"\bCALL\s+([A-Za-z0-9_.]+)", re.IGNORECASE)
ALLOWED_PROCEDURES = {
    "db.index.vector.queryNodes",
    "db.index.fulltext.queryNodes",
    "db.labels",
    "db.relationshipTypes",
    "db.propertyKeys",
}

VAR_LENGTH_RE = re.compile(r"\[\s*(?::[A-Za-z0-9_|]+)?\s*\*([^\]]*)\]")
TRAILING_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+|\$[A-Za-z_][A-Za-z0-9_]*)\s*$", re.IGNORECASE)


def _strip_literals_and_comments(cypher: str) -> str:
    no_block_comments = re.sub(r"/\*.*?\*/", " ", cypher, flags=re.DOTALL)
    no_line_comments = re.sub(r"//[^\n]*", " ", no_block_comments)
    no_single = re.sub(r"'([^'\\]|\\.)*'", "''", no_line_comments)
    no_double = re.sub(r'"([^"\\]|\\.)*"', '""', no_single)
    return no_double


def _validate_depth_bounds(cleaned: str, max_hops: int) -> None:
    for match in VAR_LENGTH_RE.finditer(cleaned):
        bounds = match.group(1).strip()
        if not bounds:
            raise CypherValidationError(
                f"Unbounded variable-length traversal '[*]' is forbidden; specify an upper bound <= {max_hops} (e.g. [*1..3])."
            )
        if ".." in bounds:
            _, upper = bounds.split("..", 1)
            upper = upper.strip()
            if not upper.isdigit() or int(upper) > max_hops:
                raise CypherValidationError(
                    f"Traversal upper bound '{bounds}' exceeds max allowed depth {max_hops}."
                )
        elif not bounds.isdigit() or int(bounds) > max_hops:
            raise CypherValidationError(
                f"Traversal length '{bounds}' exceeds max allowed depth {max_hops}."
            )


def _enforce_limit(cypher: str, cleaned: str, max_rows: int) -> str:
    match = TRAILING_LIMIT_RE.search(cleaned.rstrip())
    if match:
        token = match.group(1)
        if token.isdigit() and int(token) > max_rows:
            return TRAILING_LIMIT_RE.sub(f"LIMIT {max_rows}", cypher.rstrip())
        return cypher.rstrip()
    if re.search(r"\bRETURN\b", cleaned, re.IGNORECASE):
        return f"{cypher.rstrip()}\nLIMIT {max_rows}"
    return cypher.rstrip()


def validate_and_prepare_cypher(cypher: str, max_rows: int = 25, max_hops: int = 4) -> str:
    raw = cypher.strip().rstrip(";").strip()
    if not raw:
        raise CypherValidationError("Cypher query is empty.")

    cleaned = _strip_literals_and_comments(raw)

    if ";" in cleaned:
        raise CypherValidationError("Multiple Cypher statements separated by ';' are forbidden.")

    if not re.search(r"\b(MATCH|OPTIONAL\s+MATCH|CALL|SHOW|RETURN|WITH|UNWIND)\b", cleaned, re.IGNORECASE):
        raise CypherValidationError("Query must contain a valid read clause (e.g., MATCH ... RETURN ...).")

    kw_match = FORBIDDEN_KEYWORDS_RE.search(cleaned)
    if kw_match:
        raise CypherValidationError(
            f"Write or administrative keyword '{kw_match.group(1).upper()}' is forbidden in the read-only sandbox."
        )

    for proc_match in CALL_PROC_RE.finditer(cleaned):
        proc_name = proc_match.group(1)
        if proc_name not in ALLOWED_PROCEDURES:
            raise CypherValidationError(
                f"Procedure '{proc_name}' is not in the sandbox allowlist."
            )

    _validate_depth_bounds(cleaned, max_hops=max_hops)
    return _enforce_limit(raw, cleaned, max_rows=max_rows)

