# System Architecture & Design Document

## 1. Overview
This project implements a **bilingual (Persian & English) Agentic Graph-RAG Chatbot** over the [`sadrmanesh/persian-rag`](https://github.com/sadrmanesh/persian-rag) software repository. It runs **100% locally on an ordinary machine** with **zero paid external API prerequisites**, combining:
- **Neo4j 5.26 Community Edition** as both a **Code + Documentation Knowledge Graph** and a **Hybrid Vector + Full-Text Store**
- **A 4-Layer Read-Only Cypher Execution Sandbox** for safe execution of model-generated Cypher queries
- **LangGraph + LangChain (`langchain-ollama`, `langchain-neo4j`)** for stateful agentic orchestration
- **Ollama** (`Qwen2.5-7B-Instruct-Q4_K_M` + `nomic-embed-text-v1.5-Q8_0`)
- **Langfuse v2 + PostgreSQL** (optional/self-hosted) for trace observability and evaluation scoring

---

## 2. End-to-End Architecture & Data Flow

```text
sadrmanesh/persian-rag (193 files)
   │
   ▼ [Step 2: Data Preparation - AST + Heading-Aware Markdown]
130 selected files / 63 excluded (data/processed/prep_report.json)
   │
   ▼ [Step 3: Embedding & Neo4j Ingestion]
Neo4j Knowledge Graph (1,297+ nodes, 1,700+ edges)
 ├── Vector Index (768-dim cosine, nomic-embed-text-v1.5)
 └── Full-Text Index (Persian-normalized Lucene)
   │
   ▼ [Step 5: LangGraph Agentic Loop]
User Question ─► planner_node (Language, Scope, EN/FA Rewrites)
                   ├── greeting / out_of_scope ─► refusal_node ─► END
                   └── in_scope ─► initial_retrieval_node (Bilingual RRF)
                                     │
                                     ▼
                                  agent_node (ChatOllama + bind_tools)
                                    ├── tool_calls ─► tools_node ─► agent_node
                                    │    ├── hybrid_search (Vector + FT + RRF)
                                    │    ├── list_files (directory file listing)
                                    │    ├── inspect_symbol (symbol + parent File 1-hop)
                                    │    ├── get_doc_translation (.md <-> .fa.md)
                                    │    └── run_cypher ──► [Step 4: 4-Layer Sandbox]
                                    └── final answer ─► finalize_node ─► END
```

---

## 3. Data Selection, Cleaning & Preparation

### 3.1 File Selection Policy (`src/ingestion/file_filter.py`)
Out of **193 repository files**, **130 files** were selected and **63 excluded** (logged in `data/processed/prep_report.json`):
- **Included (130):**
  - Core library (`src/persian_rag/**/*.py`), quickstart & benchmark scripts (`examples/quickstart.py`, `benchmarks/run_benchmark.py`)
  - Unit tests (`tests/**/*.py`, excluding fixtures)
  - Experiment implementation scripts (`experiments/orthographic-robustness/code/*.py`, `*.sh`, and `README.md`)
  - Bilingual Markdown documentation (`docs/*.md`, `docs/*.fa.md`, `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`)
  - Build/CI configurations (`pyproject.toml`, `Dockerfile`, `mkdocs.yml`, `.github/workflows/*.yml`)
- **Excluded (63):**
  - Binary plots & raw result CSV/JSON tables (`experiments/.../figures/*`, `results/*`, `benchmarks/data/*`) to avoid noise on local hardware
  - Dummy test fixtures (`tests/fixtures/*`) that would pollute retrieval
  - GitHub issue/PR boilerplate templates and verification HTML

### 3.2 Chunking & Cleaning Strategy
- **Python AST Function-Level Chunking (`code_parser.py`):** Each top-level function and class method becomes one `Function` node/chunk preserving exact signature, decorators, docstring, and source lines. `Class` nodes retain class header, bases, and docstring; script-only files without functions/classes (e.g., `quickstart.py`, `version.py`) store `module_code` directly on `File`.
- **Heading-Aware Markdown Chunking (`doc_parser.py`):** Splits by `#`–`####` headings while respecting fenced code blocks, preserving `heading_path` and sequential `order`.
- **Persian Normalization:** Full-text `search_text` normalizes Arabic variants (`ي→ی`, `ك→ک`) and replaces ZWNJ (`\u200c`) with spaces for robust Lucene tokenization.
- **Embedding Prefixes & Caching (`embedder.py`):** Uses `nomic-embed-text-v1.5` task prefixes (`search_document:` / `search_query:`) with a SHA-256 disk cache (`embeddings_cache.json`).

---

## 4. Knowledge Graph Schema & Hybrid Retrieval

- **Nodes:** `File` (130), `Class` (99), `Function` (762), `DocSection` (235), `ExternalPackage` (74).
- **Shared Search Label:** `:Searchable` attaches to all `Function`, `Class`, `DocSection`, and standalone script `File` nodes, enabling a single unified Vector Index and Full-Text Index.
- **Relationships:** `CONTAINS_CLASS`, `CONTAINS_FUNCTION`, `HAS_METHOD`, `CALLS` (597 intra-repo resolved calls), `IMPORTS` (212), `TESTS` (96), `USES_PACKAGE` (380), `HAS_SECTION`, `NEXT_SECTION`, `TRANSLATION_OF` (19 EN↔FA doc pairs), and `DOCUMENTS` (203 doc-to-code symbol links).
- **Hybrid Fusion:** `hybrid_search` queries both Neo4j Vector and Full-Text indexes (with stopword filtering & Lucene escaping) and merges rankings via **Reciprocal Rank Fusion (RRF, $k=60$)**.

---

## 5. 4-Layer Cypher Execution Sandbox (`src/sandbox/`)
To safely execute LLM-generated Cypher queries:
1. **Static Validator (`cypher_validator.py`):** Strips comments and string literals before checking keywords; blocks all write/DDL/admin clauses (`CREATE`, `MERGE`, `DELETE`, `DETACH`, `SET`, `REMOVE`, `DROP`, `LOAD CSV`), restricts `CALL` to an explicit read-only index/schema allowlist, caps variable-length path depth (`<= 4`), and enforces/clamps `LIMIT <= 25` (including parameterized `LIMIT $param`).
2. **Compiler Plan Verification:** Runs `EXPLAIN <cypher>` via Neo4j and verifies `query_type == "r"`.
3. **Driver Isolation & Timeout:** Runs inside `READ_ACCESS` + `execute_read` with `@unit_of_work(timeout=5.0)` via `langchain_neo4j.Neo4jGraph`.
4. **Payload Sanitizer:** Strips 768-float `embedding` vectors and `search_text`, truncates long cells (`2,500` chars), and caps total payload (`14,000` chars). Errors return structured `SandboxResult` feedback so the agent can self-correct.

---

## 6. Key Design Choices & Alternatives Considered

Every architectural decision balances **retrieval/reasoning quality** against **ordinary-machine hardware constraints** (standard RAM/CPU without dedicated GPU clusters), **single-command reproducibility**, and **zero paid external API dependencies**:

| Component | Chosen Approach | Alternatives Considered | Defense (Simplicity, Hardware & Cost Trade-Offs) |
|---|---|---|---|
| **Vector + Graph Storage** | **Unified Neo4j 5.26** (`:Searchable` Vector Index + Full-Text Index + Knowledge Graph) | Separate Vector DBs for code vs. docs (e.g., Qdrant + Milvus + Neo4j) | Running a single Neo4j container (`512m–1G` heap) eliminates multi-DB synchronization, lowers RAM overhead on an ordinary laptop, and enables atomic graph+vector traversal. If scaled up later, Neo4j supports separate native `code_vector_idx` and `doc_vector_idx` indexes without adding a second database engine. |
| **Chunking Strategy** | **Python AST Function-Level** + **Heading-Aware Markdown** | Sentence-level semantic chunking; LLM-generated summaries per chunk | AST boundaries preserve exact signatures/docstrings, and `persian-rag` docs are already concise (`30–140` lines) with clear Markdown headers. Skipping LLM-per-chunk summarization avoids ~25+ minutes of offline 7B inference and extra RAM/disk overhead while keeping ingestion deterministic and fast. |
| **Embedding Model** | **Single `nomic-embed-text-v1.5` (Q8_0, 768-dim)** via Ollama | `BAAI/bge-m3` (1024-dim); Dual models (`bge-m3` for docs + `jina-code` for code) | `nomic-embed-text-v1.5` runs quickly on CPU/low-VRAM with minimal memory footprint (~270MB quantized) and an 8192-token window, keeping unified 768-dim indexing simple. The `OllamaEmbedder` abstraction and disk cache allow swapping to `bge-m3` or dual indexes via configuration. |
| **Retrieval & Ranking** | **Dual Vector + Full-Text + RRF ($k=60$)** with bilingual query rewrites | Cross-encoder reranker (`bge-reranker-v2-m3`); HyDE synthetic code generation | RRF requires **zero extra neural inference** and zero additional model weights in memory, keeping latency predictable on ordinary hardware while combining semantic and Persian-normalized keyword matching. |
| **Agent Framework** | **LangGraph `StateGraph` + `langchain-neo4j` (`Neo4jGraph`) + 4-Layer `CypherSandbox`** | `GraphCypherQAChain` alone | Linear `GraphCypherQAChain` cannot perform multi-step retries, bilingual planning, out-of-scope gating, or strict read-only `EXPLAIN` + static Cypher sandboxing. |
| **Local LLM** | **Local Ollama `Qwen2.5-7B-Instruct-Q4_K_M`** | Paid cloud APIs (GPT/Claude/Gemini); `Qwen3:8B` (thinking) or `14B+` models | Assessment prohibits paid API prerequisites. `7B-Q4_K_M` fits comfortably within standard 8–16GB RAM machines without GPU servers, whereas `14B+` models or verbose `<think>` reasoning chains significantly increase memory pressure and response latency. |
| **Observability & Eval** | **Optional Self-Hosted Langfuse v2 + Postgres** | Langfuse v3 (ClickHouse + Redis + MinIO) or no tracing | Langfuse v2 requires only **one lightweight Postgres container** instead of Langfuse v3’s heavy analytics stack. Making tracing optional (`LANGFUSE_ENABLED=false` fallback) guarantees any grader can reproduce the entire system and evaluation suite out of the box. |

---

## 7. Technical Limitations & Challenges
1. **Quantized 7B Model Reasoning & Latency Trade-Offs:** Under `Q4_K_M` quantization on CPU/consumer hardware, `Qwen2.5-7B` can occasionally emit malformed `</tool_call>` tags, write multi-`RETURN` Cypher instead of `OPTIONAL MATCH`, or drift into stray tokens when context is empty. We mitigated these at the orchestration layer via `initial_retrieval`, `temperature=0.0`, `seen_calls` deduplication, `list_files`/`inspect_symbol` helper tools, and regex tag normalization, while average end-to-end latency remains bound by local inference speed.
2. **Single-Index Post-Filter & NL-to-Code Modality Gap:** Using one unified `:Searchable` vector index with a single `nomic` embedding model means Persian queries initially skew toward Persian `DocSection`s before post-filtering, and NL queries sit farther from raw Python syntax than code-specialized embeddings (`jina-code`) or HyDE code snippets would. We mitigated this in `hybrid_search` via `fetch_k` expansion (`10x`), stopword stripping, and bilingual `initial_retrieval` (`english_query` + `persian_query`).
3. **Lack of Neural Reranking:** Without a cross-encoder reranker (omitted to conserve RAM/latency on an ordinary machine), multi-file queries occasionally surface noisy secondary chunks in the top-5 RRF results (`complex_03`).
4. **Static AST & Documentation Linking Scope:** Python AST `CALLS` resolution captures direct, `self`, and statically imported calls (`597` edges) rather than dynamic callbacks; `DOCUMENTS` edges (`203`) link backticked code identifiers rather than plain prose mentions.
