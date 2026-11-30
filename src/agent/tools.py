import json
import re
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.ingestion.embedder import OllamaEmbedder
from src.ingestion.neo4j_loader import normalize_persian
from src.sandbox.cypher_sandbox import CypherSandbox

LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')

STOPWORDS = {
    "در", "به", "از", "که", "و", "را", "این", "آن", "است", "هست", "چه", "کدام",
    "چگونه", "می", "شود", "شده", "کند", "پروژه", "تابع", "فایل",
    "the", "is", "are", "in", "of", "to", "for", "and", "or", "a", "an", "what", "which", "how",
}


def _escape_lucene(query: str) -> str:
    norm = normalize_persian(query)
    cleaned = LUCENE_SPECIAL_RE.sub(" ", norm)
    tokens = [t.strip() for t in cleaned.split() if len(t.strip()) >= 2 and t.strip().lower() not in STOPWORDS]
    return " OR ".join(tokens[:12]) if tokens else "persian_rag"


'''TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "hybrid_search",
            "description": "Search persian-rag docs, code functions, classes, and configs using semantic vector + keyword full-text search (RRF).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in English or Persian."},
                    "target": {
                        "type": "string",
                        "enum": ["all", "code", "doc"],
                        "description": "Filter by code (Function/Class/File), doc (DocSection), or all.",
                    },
                    "top_k": {"type": "integer", "description": "Number of results (1-10). Default 6."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cypher",
            "description": "Execute a read-only Cypher query in the Neo4j sandbox for structural questions (imports, calls, tests, dependencies, counts, docs->code links).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cypher": {"type": "string", "description": "Valid read-only Cypher query (MATCH ... RETURN ... LIMIT ...)."},
                },
                "required": ["cypher"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_symbol",
            "description": "Inspect a specific file path, Class name, or Function name and its 1-hop graph neighbors (IMPORTS, CALLS, CALLED_BY, TESTS, DOCUMENTS).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name_or_path": {"type": "string", "description": "Exact or partial file path (e.g. 'src/persian_rag/bm25.py') or symbol name (e.g. 'normalize')."},
                },
                "required": ["name_or_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_doc_translation",
            "description": "Fetch the English or Persian translation counterpart of a markdown doc via TRANSLATION_OF.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Doc file path, e.g. 'docs/retrieval.md' or 'docs/retrieval.fa.md'."},
                },
                "required": ["file_path"],
            },
        },
    },
]'''




class HybridSearchInput(BaseModel):
    query: str = Field(description="Search query in English or Persian.")
    target: str = Field(default="all", description="Filter: 'all', 'code', or 'doc'.")
    top_k: int = Field(default=6, description="Number of results (5-10).")


class RunCypherInput(BaseModel):
    cypher: str = Field(description="Read-only Cypher query (MATCH ... RETURN ... LIMIT ...).")


class InspectSymbolInput(BaseModel):
    name_or_path: str = Field(description="File path or Class/Function name (e.g. 'normalize').")


class GetTranslationInput(BaseModel):
    file_path: str = Field(description="Doc path, e.g. 'docs/retrieval.md'.")

class ListFilesInput(BaseModel):
    prefix: str = Field(description="Directory or file path prefix, e.g. 'src/persian_rag/vectorstores/' or 'docs/'.")

class AgentToolbox:
    def __init__(self, sandbox: CypherSandbox, embedder: OllamaEmbedder) -> None:
        self.sandbox = sandbox
        self.embedder = embedder

    def close(self) -> None:
        self.sandbox.close()

    def as_langchain_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(
                func=self.hybrid_search,
                name="hybrid_search",
                description="Search persian-rag docs, functions, classes, and configs using vector + keyword search (RRF).",
                args_schema=HybridSearchInput,
            ),
            StructuredTool.from_function(
                func=self.run_cypher,
                name="run_cypher",
                description="Execute a read-only Cypher query in the Neo4j sandbox for imports, calls, tests, dependencies, and doc->code links.",
                args_schema=RunCypherInput,
            ),
            StructuredTool.from_function(
                func=self.inspect_symbol,
                name="inspect_symbol",
                description="Inspect a file, Class, or Function and its 1-hop neighbors (imports, imported_by, calls, called_by, tested_by, documented_in).",
                args_schema=InspectSymbolInput,
            ),
            StructuredTool.from_function(
                func=self.get_doc_translation,
                name="get_doc_translation",
                description="Fetch the English or Persian translation counterpart of a markdown doc via TRANSLATION_OF.",
                args_schema=GetTranslationInput,
            ),
            StructuredTool.from_function(
                func=self.list_files,
                name="list_files",
                description="List indexed files in a directory or path prefix (e.g. 'src/persian_rag/vectorstores/').",
                args_schema=ListFilesInput,
            ),
        ]

    def hybrid_search(self, query: str, target: str = "all", top_k: int = 6) -> dict[str, Any]:
        top_k = max(5, min(int(top_k), 10))
        fetch_k = top_k * 10 if target != "all" else top_k * 4
        qvec = self.embedder.embed_query(query)
        ft_query = _escape_lucene(query)

        label_filter = ""
        if target == "code":
            label_filter = "WHERE (node:Function OR node:Class OR node:File)"
        elif target == "doc":
            label_filter = "WHERE node:DocSection"


        vec_cypher = f"""
        CALL db.index.vector.queryNodes('searchable_vector_idx', $fetch_k, $qvec)
        YIELD node, score
        {label_filter}
        RETURN coalesce(node.id, node.path) AS uid,
               labels(node) AS labels,
               coalesce(node.file_path, node.path) AS file_path,
               coalesce(node.qualname, node.name, node.heading_path, node.path) AS title,
               coalesce(node.signature, '') AS signature,
               coalesce(node.source, node.text, node.module_code, node.summary, '') AS content,
               score
        LIMIT $fetch_k
        """
        ft_cypher = f"""
        CALL db.index.fulltext.queryNodes('searchable_fulltext_idx', $ft_query)
        YIELD node, score
        {label_filter}
        RETURN coalesce(node.id, node.path) AS uid,
               labels(node) AS labels,
               coalesce(node.file_path, node.path) AS file_path,
               coalesce(node.qualname, node.name, node.heading_path, node.path) AS title,
               coalesce(node.signature, '') AS signature,
               coalesce(node.source, node.text, node.module_code, node.summary, '') AS content,
               score
        LIMIT $fetch_k
        """


        vec_res = self.sandbox.execute(vec_cypher, {"fetch_k": fetch_k, "qvec": qvec})
        ft_res = self.sandbox.execute(ft_cypher, {"fetch_k": fetch_k, "ft_query": ft_query})

        if not vec_res.ok and not ft_res.ok: 
            return {"ok": False, "error": f"vec={vec_res.error} | ft={ft_res.error}", "results": []}

        fused: dict[str, dict[str, Any]] = {}
        k_rrf = 60.0

        for rank, row in enumerate(vec_res.rows if vec_res.ok else [], start=1):
            uid = row["uid"]
            entry = fused.setdefault(uid, {**row, "rrf_score": 0.0, "vec_score": 0.0})
            entry["rrf_score"] += 1.0 / (k_rrf + rank)
            entry["vec_score"] = round(float(row.get("score", 0.0)), 4)

        for rank, row in enumerate(ft_res.rows if ft_res.ok else [], start=1):
            uid = row["uid"]
            entry = fused.setdefault(uid, {**row, "rrf_score": 0.0, "vec_score": 0.0})
            entry["rrf_score"] += 1.0 / (k_rrf + rank)

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
        if not ranked and target != "all":
            return self.hybrid_search(query=query, target="all", top_k=top_k)
        for item in ranked:
            item["rrf_score"] = round(item["rrf_score"], 5)
            item.pop("score", None)

        return {"ok": True, "count": len(ranked), "results": ranked}

    def run_cypher(self, cypher: str) -> dict[str, Any]:
        res = self.sandbox.execute(cypher).model_dump()
        if not res.get("ok"):
            if "UNION" in cypher.upper():
                res["hint"] = (
                    "Avoid UNION. Rewrite using OPTIONAL MATCH with one RETURN, "
                    "or call inspect_symbol('<name_or_path>') instead."
                )
            else:
                res["hint"] = "Fix the Cypher syntax/rule error, or call inspect_symbol / hybrid_search."
        elif res.get("row_count") == 0:
            res["hint"] = (
                "0 rows returned. Remember File.name includes '.py' (e.g. 'normalize.py') or use "
                "File.module_name (e.g. 'persian_rag.normalize'), use OPTIONAL MATCH, or call inspect_symbol."
            )
        return res

    def list_files(self, prefix: str) -> dict[str, Any]:
        cypher = """
        MATCH (f:File)
        WHERE f.path STARTS WITH $prefix OR f.path CONTAINS $prefix
        RETURN f.path AS path, f.kind AS kind, f.lang AS lang, f.summary AS summary
        ORDER BY f.path
        LIMIT 25
        """
        res = self.sandbox.execute(cypher, {"prefix": prefix.strip()})
        return res.model_dump()

    def inspect_symbol(self, name_or_path: str) -> dict[str, Any]:
        cypher = """
        MATCH (n)
        WHERE (n:File AND n.path CONTAINS $q)
           OR (n:Class AND (n.name = $q OR n.id CONTAINS $q))
           OR (n:Function AND (n.name = $q OR n.qualname CONTAINS $q))
        OPTIONAL MATCH (parent:File {path: coalesce(n.file_path, n.path)})
        OPTIONAL MATCH (parent)-[:IMPORTS]->(imp:File)
        OPTIONAL MATCH (imp_by:File)-[:IMPORTS]->(parent)
        OPTIONAL MATCH (n)-[:CALLS]->(cal:Function)
        OPTIONAL MATCH (caller:Function)-[:CALLS]->(n)
        OPTIONAL MATCH (t:File)-[:TESTS]->(parent)
        OPTIONAL MATCH (d:DocSection)-[:DOCUMENTS]->(n)
        OPTIONAL MATCH (d2:DocSection)-[:DOCUMENTS]->(parent)
        RETURN labels(n) AS labels,
               coalesce(n.qualname, n.name, n.path) AS symbol,
               coalesce(n.file_path, n.path) AS file_path,
               coalesce(n.signature, '') AS signature,
               coalesce(n.docstring, n.summary, '') AS docstring,
               coalesce(n.source, n.module_code, '') AS source,
               collect(DISTINCT imp.path)[0..10] AS imports,
               collect(DISTINCT imp_by.path)[0..15] AS imported_by,
               collect(DISTINCT cal.qualname)[0..10] AS calls,
               collect(DISTINCT caller.qualname)[0..10] AS called_by,
               collect(DISTINCT t.path)[0..8] AS tested_by,
               collect(DISTINCT d.file_path + ' :: ' + d.heading_path)[0..5] AS documented_in,
               collect(DISTINCT d2.file_path + ' :: ' + d2.heading_path)[0..5] AS file_documented_in
        LIMIT 5
        """
        res = self.sandbox.execute(cypher, {"q": name_or_path})
        return res.model_dump()

    def get_doc_translation(self, file_path: str) -> dict[str, Any]:
        cypher = """
        MATCH (f:File {path: $path})-[:TRANSLATION_OF]-(other:File)-[:HAS_SECTION]->(s:DocSection)
        RETURN other.path AS translated_file, other.lang AS lang,
               s.heading_path AS heading_path, s.text AS text, s.order AS ord
        ORDER BY ord
        LIMIT 15
        """
        res = self.sandbox.execute(cypher, {"path": file_path})
        return res.model_dump()

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        try:
            if name == "hybrid_search":
                out = self.hybrid_search(**args)
            elif name == "run_cypher":
                out = self.run_cypher(**args)
            elif name == "inspect_symbol":
                out = self.inspect_symbol(**args)
            elif name == "list_files": 
                out = self.list_files(**args)
            elif name == "get_doc_translation":
                out = self.get_doc_translation(**args)
            else:
                out = {"ok": False, "error": f"Unknown tool '{name}'."}
        except Exception as exc:
            out = {"ok": False, "error": f"Tool execution error: {exc}"}
        return json.dumps(out, ensure_ascii=False, default=str)