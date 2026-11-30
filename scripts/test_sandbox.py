from src.sandbox.cypher_sandbox import CypherSandbox


def main() -> None:
    sandbox = CypherSandbox()
    test_cases = [
        (
            "1. Safe structural query (most-called functions)",
            """
            MATCH (caller:Function)-[:CALLS]->(callee:Function)
            RETURN callee.qualname AS target, count(caller) AS callers
            ORDER BY callers DESC
            LIMIT 5
            """,
        ),
        (
            "2. Safe query containing 'create' inside string literal",
            """
            MATCH (d:DocSection)
            WHERE toLower(d.text) CONTAINS 'create'
            RETURN d.file_path AS file, d.title AS section
            LIMIT 3
            """,
        ),
        (
            "3. Blocked write query",
            "MATCH (n) DETACH DELETE n",
        ),
        (
            "4. Blocked unbounded traversal",
            "MATCH (a:Function)-[*]->(b:Function) RETURN a.name, b.name",
        ),
        (
            "5. Syntax error handling (for agent self-correction)",
            "MATCH (f:File) RETRUN f.path LIMIT 2",
        ),
    ]

    try:
        for label, query in test_cases:
            res = sandbox.execute(query)
            print(f"\n=== {label} ===")
            print(f"ok={res.ok} | rows={res.row_count} | time={res.execution_ms}ms | err_type={res.error_type}")
            if res.ok:
                print("sample:", res.rows[:2])
            else:
                print("error:", res.error)
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()