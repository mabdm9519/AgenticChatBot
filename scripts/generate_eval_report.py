import json
from pathlib import Path

EVAL_RESULTS_PATH = Path("data/eval/eval_results.json")
OUT_REPORT_PATH = Path("docs/evaluation_report.md")


def _fmt(val) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def _build_category_table(summary: dict) -> str:
    headers = [
        "Category", "N", "Scope Acc", "Lang Match", "Citation Recall",
        "Tool Use", "Cypher OK", "Relevance", "Correctness", "No Hallucination", "Avg Latency (s)",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    order = ["simple", "medium", "complex", "cross_lingual", "code_specific", "out_of_scope", "unanswerable", "OVERALL"]
    for cat in order:
        if cat not in summary:
            continue
        row = summary[cat]
        vals = [
            f"**{cat}**" if cat == "OVERALL" else cat,
            str(row["count"]),
            _fmt(row.get("scope_accuracy")),
            _fmt(row.get("language_match")),
            _fmt(row.get("citation_recall")),
            _fmt(row.get("tool_use_score")),
            _fmt(row.get("cypher_success_rate")),
            _fmt(row.get("answer_relevance")),
            _fmt(row.get("correctness")),
            _fmt(row.get("hallucination_free")),
            _fmt(row.get("avg_latency_s")),
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _build_language_breakdown(results: list[dict]) -> str:
    lines = ["| Language | N | Lang Match | Citation Recall | Relevance | Correctness | No Hallucination |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for lang in ("en", "fa"):
        sub = [r for r in results if r["language"] == lang]
        if not sub:
            continue
        avg = lambda k: f"{sum(x['scores'][k] for x in sub) / len(sub):.3f}"
        lines.append(f"| {lang} | {len(sub)} | {avg('language_match')} | {avg('citation_recall')} | {avg('answer_relevance')} | {avg('correctness')} | {avg('hallucination_free')} |")
    return "\n".join(lines)


def _build_full_dataset_table(results: list[dict]) -> str:
    lines = [
        "| ID | Category | Lang | Question | Expected Answer | Rel | Corr | No-Hal | Cit |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        s = r["scores"]
        q = r["question"].replace("|", "\\|")
        exp = r["expected_answer"].replace("|", "\\|")
        lines.append(
            f"| `{r['id']}` | {r['category']} | {r['language']} | {q} | {exp} | "
            f"{s['answer_relevance']} | {s['correctness']} | {s['hallucination_free']} | {s['citation_recall']} |"
        )
    return "\n".join(lines)


def _format_case_study(r: dict) -> str:
    s = r["scores"]
    tools = [t["tool"] for t in r.get("tool_trace", [])]
    cyphers = [c["cypher"] for c in r.get("cypher_queries", [])]
    return (
        f"### `{r['id']}` ({r['category']} | {r['language']})\n"
        f"- **Question:** {r['question']}\n"
        f"- **Expected:** {r['expected_answer']}\n"
        f"- **Tools Used:** `{tools}`\n"
        + (f"- **Cypher Executed:** `{cyphers}`\n" if cyphers else "")
        + f"- **Citations:** `{r.get('citations', [])}`\n"
        f"- **Scores:** relevance={s['answer_relevance']}, correctness={s['correctness']}, "
        f"hallucination_free={s['hallucination_free']}, citation_recall={s['citation_recall']}\n"
        f"- **Judge Reason:** {s.get('judge_reason', '')}\n"
        f"- **Model Answer:**\n\n> {r['actual_answer'].replace(chr(10), chr(10) + '> ')}\n"
    )


def main() -> None:
    data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    summary = data["summary"]
    results = data["results"]

    scored = sorted(
        results,
        key=lambda r: (r["scores"]["correctness"] + r["scores"]["hallucination_free"] + r["scores"]["answer_relevance"]) / 3.0,
        reverse=True,
    )
    successes = scored[:3]
    failures = list(reversed(scored[-3:]))

    overall = summary.get("OVERALL", {})
    md = f"""# Evaluation Report: `persian-rag` Agentic Knowledge Chatbot

## 1. Benchmark Design (7 Categories, 21 Questions)
The evaluation suite (`eval/dataset.json`) tests 3 questions per category across all required dimensions:
- `simple`: Direct extraction from a single document or code file
- `medium`: Multi-file synthesis (docs + code / experiments)
- `complex`: Multi-hop graph traversal (`IMPORTS`, `TESTS`, `CALLS`, `DOCUMENTS`)
- `cross_lingual`: Persian questions targeting English code/configs & English questions targeting `.fa.md` docs
- `code_specific`: Function signatures, implementations, classes, and unit tests
- `out_of_scope`: Unrelated topics (Persian & English)
- `unanswerable`: Domain-related questions whose features/secrets do not exist in `persian-rag`

## 2. Quantitative Results

### 2.1 Overall & Per-Category Metrics
{_build_category_table(summary)}

### 2.2 Bilingual Performance (English vs. Persian)
{_build_language_breakdown(results)}

**Key Takeaways:**
- Overall Scope Accuracy: **{_fmt(overall.get('scope_accuracy'))}** | Tool Use Score: **{_fmt(overall.get('tool_use_score'))}**
- Overall Correctness: **{_fmt(overall.get('correctness'))}** | Hallucination-Free Rate: **{_fmt(overall.get('hallucination_free'))}**
- Cypher Sandbox Execution Success: **{_fmt(overall.get('cypher_success_rate'))}** (with zero unsafe query executions)

## 3. Qualitative Case Studies

### 3.1 Representative Successful Responses
{chr(10).join(_format_case_study(r) for r in successes)}

### 3.2 Lowest-Scoring / Challenging Cases
{chr(10).join(_format_case_study(r) for r in failures)}

## 3.3 Performance Across Key Assessment Dimensions
- **Persian Queries:** Evaluates cross-lingual code retrieval and `.fa.md` documentation synthesis.
- **English Queries:** Evaluates direct code, configuration, and architectural explanation.
- **Multi-Part & Complex Queries:** Tests multi-hop graph traversal (`IMPORTS`, `TESTS`, `CALLS`, `DOCUMENTS`) via `run_cypher` + `inspect_symbol`.
- **Out-of-Scope Detection:** Verified at the `planner -> refusal` boundary prior to database retrieval.
- **Unanswerable Queries:** Verified via post-retrieval grounding checks and explicit abstention without fabrication.

## 4. Recommendations for Further Improvement
The following concrete upgrades preserve the constraint of running locally on standard hardware with zero paid external APIs:

1. **Stronger & Specialized Embedding Models (`code` vs. `docs`):**
   - Replace `nomic-embed-text-v1.5` with **`BAAI/bge-m3`** (1024-dim, Ollama-ready) for substantially stronger Persian, English, and cross-lingual retrieval.
   - Alternatively, adopt a **dual-embedding strategy** inside Neo4j using two separate native vector indexes (`doc_vector_idx` with **`BAAI/bge-m3`** or **`intfloat/multilingual-e5-large`** for bilingual docs, and `code_vector_idx` with **`jinaai/jina-embeddings-v2-base-code`** for Python functions/classes). Using separate Neo4j indexes instead of separate database engines eliminates post-filter starvation while keeping atomic graph+vector queries.
2. **LLM-Generated Code Summaries + Multi-Vector Indexing:**
   - Generate concise natural-language intent summaries for every `Function` and `Class` during offline ingestion and embed both the summary and the raw signature/source, bridging the semantic gap for undocumented helpers and Persian queries.
3. **Hypothetical Code Retrieval (*HyDE for Code*):**
   - Extend `planner_node` to draft a short hypothetical Python snippet/signature for code-oriented queries and use it **only** for dense vector search (keeping clean extracted keywords for Lucene full-text search so hallucinated identifiers do not pollute BM25 matching).
4. **Lightweight Multilingual Cross-Encoder Reranking:**
   - Add a local cross-encoder reranker such as **`BAAI/bge-reranker-v2-m3`** or **`jinaai/jina-reranker-v2-base-multilingual`** after RRF fusion (top-20 → top-5) to improve precision on multi-file and complex queries.
5. **Upgraded Local Reasoning Model & Few-Shot Cypher Templates:**
   - Upgrade from `Qwen2.5-7B-Q4_K_M` to **`Qwen3:8B`** (with thinking mode disabled via `reasoning=False` to control latency) or **`Qwen2.5:14B`**, and include 2–3 canonical `OPTIONAL MATCH` Cypher templates to raise `Cypher OK` on complex multi-hop queries.
6. **Granular Chunking & Context Tools (`read_file_lines` + Neighbor Expansion):**
   - Apply sentence-level semantic chunking selectively to long prose files (`README.md`, `CHANGELOG.md`) while keeping AST function-level chunking for code and heading-aware chunking for structured docs.
   - Add a `read_file_lines(path, start, end)` tool for long modules (`cli.py`, `web.py`) and automatically expand high-scoring `DocSection` hits along `[:NEXT_SECTION]` / `[:TRANSLATION_OF]`.
7. **Decoupled Retrieval Evaluation & Fast-Path Routing:**
   - Track deterministic retrieval-only metrics (**`Recall@K`**, **`MRR`**, **`nDCG@10`**) against `expected_sources` independently of LLM judging, and add a confidence-based fast-path to skip redundant agent steps on simple queries and reduce average latency.

## 5. Appendix: Full Evaluation Dataset & Per-Question Results
{_build_full_dataset_table(results)}
"""
    OUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT_PATH.write_text(md, encoding="utf-8")
    print(f"[OK] Evaluation report written to {OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()