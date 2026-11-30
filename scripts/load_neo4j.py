import json
from src.config import settings
from src.ingestion.embedder import OllamaEmbedder
from src.ingestion.neo4j_loader import Neo4jGraphLoader


def main() -> None:
    graph_path = settings.processed_dir / "graph_data.json"
    graph_data = json.loads(graph_path.read_text(encoding="utf-8"))

    embedder = OllamaEmbedder()
    loader = Neo4jGraphLoader()

    try:
        print("[...] Clearning old graph data and creating constraints/indexes...")
        loader.clear_database()
        loader.create_constraints_and_indexes(embedding_dim=768)

        print("[...] Generating embeddings & loading nodes/relationships (first run may take ~1-2 min)...")
        loader.load_graph(graph_data, embedder)
        loader.wait_for_indexes()

        with loader.driver.session(database=settings.neo4j_database) as session:
            counts = session.run(
                """
                MATCH (n)
                RETURN labels(n) AS labels, count(*) AS cnt
                ORDER BY cnt DESC
                """
            ).data()
            print("[OK] Neo4j node counts:", counts)

            qvec = embedder.embed_query("چگونه نرمال سازی متن فارسی انجام می شود؟")

            hits = session.run(
                """
                CALL db.index.vector.queryNodes('searchable_vector_idx', 3, $qvec)
                YIELD node, score
                RETURN labels(node) AS labels, coalesce(node.qualname, node.heading_path, node.path) AS id, round(score, 4) AS score
                """,
                qvec=qvec,
            ).data()

            print("[OK] Sanity vector search hits:", hits)

    finally:
        loader.close()


if __name__ == "__main__":
    main()