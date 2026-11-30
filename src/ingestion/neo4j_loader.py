import json
import time
from neo4j import GraphDatabase

from src.config import settings
from src.ingestion.embedder import OllamaEmbedder


def normalize_persian(text: str) -> str:
    return (
        text.replace("\u064a", "\u06cc")
        .replace("\u0643", "\u06a9")
        .replace("\u200c", " ") 
    )




class Neo4jGraphLoader:
    def __init__(self) -> None:
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    def close(self) -> None:
        self.driver.close()

    def clear_database(self) -> None:
        with self.driver.session(database=settings.neo4j_database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def create_constraints_and_indexes(self, embedding_dim: int = 786) -> None:

        statements = [
            "CREATE CONSTRAINT file_path_unique IF NOT EXISTS FOR (f:File) REQUIRE f.path IS UNIQUE",
            "CREATE CONSTRAINT class_id_unique IF NOT EXISTS FOR (c:Class) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT func_id_unique IF NOT EXISTS FOR (fn:Function) REQUIRE fn.id IS UNIQUE",
            "CREATE CONSTRAINT docsec_id_unique IF NOT EXISTS FOR (d:DocSection) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT pkg_name_unique IF NOT EXISTS FOR (p:ExternalPackage) REQUIRE p.name IS UNIQUE",
            f"""
            CREATE VECTOR INDEX searchable_vector_idx IF NOT EXISTS
            FOR (n:Searchable) ON (n.embedding)
            OPTIONS {{
              indexConfig: {{
                `vector.dimensions`: {embedding_dim},
                `vector.similarity_function`: 'cosine'
              }}
            }}
            """,
            """
            CREATE FULLTEXT INDEX searchable_fulltext_idx IF NOT EXISTS
            FOR (n:Searchable) ON EACH [n.search_text, n.name, n.title, n.file_path]
            """,
        ]

        with self.driver.session(database=settings.neo4j_database) as sessin:
            for stmt in statements:
                sessin.run(stmt)


    def wait_for_indexes(self, timeout_sec: int = 60) -> None:
        deadline = time.time() + timeout_sec
        with self.driver.session(database= settings.neo4j_database) as session:
            while time.time() < deadline:
                rows = session.run(
                    "SHOW INDEXES YIELD name, state WHERE name STARTS WITH 'searchable_' RETURN name, state"
                ).data()
                if len(rows) == 2 and (r["state"] == "ONLINE" for r in rows):
                    return
                time.sleep(1.0)
            raise TimeoutError("Neo4j searchableindexes did not come ONLINE in time.")

    def load_graph(self, graph_data: dict, embedder: OllamaEmbedder) -> None:
        class_files = {c["file_path"] for c  in graph_data["classes"]}
        func_files = {f["file_path"] for f in graph_data["functions"]}

        file_rows = []
        for f in graph_data["files"]:
            is_standalone_code = (
                f["kind"] in {"code", "test"}
                and f["path"] not in class_files
                and f["path"] not in func_files
                and bool(f.get("module_code"))
            )
            row = {**f, "is_searchable": is_standalone_code, "search_text": "", "embedding": None}
            if is_standalone_code:
                raw_text = f"File: {f['path']}\nModule: {f['module_name']}\n{f['module_code']}"
                row["search_text"] = normalize_persian(raw_text)
                row["embedding"] = embedder.embed_document(raw_text)
            file_rows.append(row)

        class_rows = []
        for c in graph_data["classes"]:
            raw_text = (
                f"Class: {c['name']} in {c['file_path']}\n"
                f"Bases: {', '.join(c['bases'])}\n"
                f"Docstring: {c['docstring']}\n{c['source']}"
            )
            class_rows.append(
                {
                    **c,
                    "search_text": normalize_persian(raw_text),
                    "embedding": embedder.embed_document(raw_text),
                }
            )

        func_rows = []
        for fn in graph_data["functions"]:
            raw_text = (
                f"Function: {fn['qualname']} in {fn['file_path']}\n"
                f"Signature: {fn['signature']}\n"
                f"Docstring: {fn['docstring']}\n{fn['source']}"
            )
            func_rows.append(
                {
                    **fn,
                    "search_text": normalize_persian(raw_text),
                    "embedding": embedder.embed_document(raw_text),
                }
            )

        doc_rows = []
        for d in graph_data["doc_sections"]:
            raw_text = (
                f"File: {d['file_path']} ({d['lang']})\n"
                f"Section: {d['heading_path']}\n{d['text']}"
            )
            doc_rows.append(
                {
                    **d,
                    "search_text": normalize_persian(raw_text),
                    "embedding": embedder.embed_document(raw_text),
                }
            )

        embedder.save_cache()

        with self.driver.session(database= settings.neo4j_database) as session:
            session.run(
                """
                UNWIND $rows AS r
                MERGE (f:File {path: r.path})
                SET f.name = r.name, f.kind = r.kind, f.lang = r.lang,
                    f.module_name = r.module_name, f.summary = r.summary,
                    f.module_code = coalesce(r.module_code, '')
                FOREACH (_ IN CASE WHEN r.is_searchable THEN [1] ELSE [] END |
                    SET f:Searchable, f.search_text = r.search_text, f.embedding = r.embedding
                )
                """,
                rows=file_rows,
            )

            session.run(
                """
                UNWIND $rows AS r
                MERGE (p:ExternalPackage {name: r.name})
                SET p.spec = r.spec, p.group = r.group
                """,
                rows=graph_data["external_packages"],
            )

            session.run(
                """
                UNWIND $rows AS r
                MERGE (c:Class:Searchable {id: r.id})
                SET c.name = r.name, c.file_path = r.file_path, c.bases = r.bases,
                    c.docstring = r.docstring, c.source = r.source,
                    c.start_line = r.start_line, c.end_line = r.end_line,
                    c.search_text = r.search_text, c.embedding = r.embedding
                WITH c, r
                MATCH (f:File {path: r.file_path})
                MERGE (f)-[:CONTAINS_CLASS]->(c)
                """,
                rows=class_rows,
            )

            session.run(
                 """
                UNWIND $rows AS r
                MERGE (fn:Function:Searchable {id: r.id})
                SET fn.name = r.name, fn.qualname = r.qualname, fn.file_path = r.file_path,
                    fn.signature = r.signature, fn.docstring = r.docstring, fn.source = r.source,
                    fn.is_method = r.is_method, fn.is_async = r.is_async,
                    fn.start_line = r.start_line, fn.end_line = r.end_line,
                    fn.search_text = r.search_text, fn.embedding = r.embedding
                WITH fn, r
                FOREACH (_ IN CASE WHEN r.class_id IS NOT NULL THEN [1] ELSE [] END |
                    MERGE (c:Class {id: r.class_id})
                    MERGE (c)-[:HAS_METHOD]->(fn)
                )
                FOREACH (_ IN CASE WHEN r.class_id IS NULL THEN [1] ELSE [] END |
                    MERGE (f:File {path: r.file_path})
                    MERGE (f)-[:CONTAINS_FUNCTION]->(fn)
                )
                """,
                rows=func_rows,
            )

            session.run(
                """
                UNWIND $rows AS r
                MERGE (d:DocSection:Searchable {id: r.id})
                SET d.file_path = r.file_path, d.title = r.title, d.heading_path = r.heading_path,
                    d.level = r.level, d.lang = r.lang, d.text = r.text, d.order = r.order,
                    d.search_text = r.search_text, d.embedding = r.embedding
                WITH d, r
                MATCH (f:File {path: r.file_path})
                MERGE (f)-[:HAS_SECTION]->(d)
                """,
                rows=doc_rows,
            )

            rels = graph_data["relationships"]
            session.run(
                """
                UNWIND $rows AS r
                MATCH (a:File {path: r.source}), (b:File {path: r.target})
                MERGE (a)-[:IMPORTS]->(b)
                """,
                rows=rels["imports"],
            )

            session.run(
                """
                UNWIND $rows AS r
                MATCH (a:File {path: r.source}), (p:ExternalPackage {name: r.target})
                MERGE (a)-[:USES_PACKAGE]->(p)
                """,
                rows=rels["uses_package"],
            )

            session.run(
                """
                UNWIND $rows AS r
                MATCH (a:Function {id: r.source}), (b:Function {id: r.target})
                MERGE (a)-[:CALLS]->(b)
                """,
                rows=rels["calls"],
            )

            session.run(
                """
                UNWIND $rows AS r
                MATCH (fa:File {path: r.fa}), (en:File {path: r.en})
                MERGE (fa)-[:TRANSLATION_OF]-(en)
                """,
                rows=rels["translations"],
            )

            session.run(
                """
                UNWIND $rows AS r
                MATCH (d:DocSection {id: r.section_id})
                OPTIONAL MATCH (f:File {path: r.target_id})
                OPTIONAL MATCH (c:Class {id: r.target_id})
                OPTIONAL MATCH (fn:Function {id: r.target_id})
                WITH d, coalesce(f, c, fn) AS target
                WHERE target IS NOT NULL
                MERGE (d)-[:DOCUMENTS]->(target)
                """,
                rows=rels["documents"],
            )

            session.run(
                """
                MATCH (f:File)-[:HAS_SECTION]->(d:DocSection)
                WITH f, d ORDER BY d.order
                WITH f, collect(d) AS secs
                UNWIND range(0, size(secs) - 2) AS i
                WITH secs[i] AS a, secs[i + 1] AS b
                MERGE (a)-[:NEXT_SECTION]->(b)
                """
            )

            session.run(
                """
                UNWIND $rows AS r
                MATCH (a:File {path: r.source}), (b:File {path: r.target})
                MERGE (a)-[:TESTS]->(b)
                """,
                rows=rels["tests"],
            )