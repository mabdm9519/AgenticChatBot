from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

from src.agent.chatbot import AgenticRAGChatbot
from src.agent.tools import AgentToolbox
from src.eval.metrics import evaluate_response
from src.ingestion.embedder import OllamaEmbedder
from src.monitoring.langfuse_client import get_langfuse_client
from src.sandbox.cypher_sandbox import CypherSandbox

DATASET_PATH = Path("eval/dataset.json")
OUT_DIR = Path("data/eval")
LANGFUSE_DATASET_NAME = "persian-rag-eval-v1"


def _aggregate(records: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["category"]].append(r)
    groups["OVERALL"] = records

    metric_keys = [
        "scope_accuracy",
        "language_match",
        "citation_recall",
        "tool_use_score",
        "answer_relevance",
        "correctness",
        "hallucination_free",
    ]
    summary = {}
    for cat, items in groups.items():
        row = {"count": len(items), "avg_latency_s": round(sum(x["latency_s"] for x in items) / len(items), 2)}
        for k in metric_keys:
            row[k] = round(sum(x["scores"][k] for x in items) / len(items), 3)
        cypher_vals = [x["scores"]["cypher_success_rate"] for x in items if x["scores"]["cypher_success_rate"] is not None]
        row["cypher_success_rate"] = round(sum(cypher_vals) / len(cypher_vals), 3) if cypher_vals else None
        summary[cat] = row
    return summary


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    embedder = OllamaEmbedder()
    sandbox = CypherSandbox()
    toolbox = AgentToolbox(sandbox=sandbox, embedder=embedder)
    bot = AgenticRAGChatbot(toolbox=toolbox)

    run_name = f"eval-{time.strftime('%Y%m%d-%H%M%S')}"
    lf = get_langfuse_client()
    ds_items_by_qid: dict[str, Any] = {}
    if lf:
        try:
            lf.create_dataset(
                name=LANGFUSE_DATASET_NAME,
                description="7-category bilingual evaluation benchmark for persian-rag Agentic RAG",
            )
            existing_ds = lf.get_dataset(LANGFUSE_DATASET_NAME)
            for ds_it in existing_ds.items:
                qid = (ds_it.metadata or {}).get("id")
                if qid:
                    ds_items_by_qid[qid] = ds_it
            for item in dataset:
                if item["id"] not in ds_items_by_qid:
                    created = lf.create_dataset_item(
                        dataset_name=LANGFUSE_DATASET_NAME,
                        input={"question": item["question"]},
                        expected_output={
                            "expected_answer": item["expected_answer"],
                            "expected_sources": item.get("expected_sources", []),
                        },
                        metadata={"id": item["id"], "category": item["category"], "language": item["language"]},
                    )
                    ds_items_by_qid[item["id"]] = created
            lf.flush()
            print(f"[OK] Langfuse dataset '{LANGFUSE_DATASET_NAME}' ready ({len(ds_items_by_qid)} items), run='{run_name}'")
        except Exception as exc:
            print(f"[WARN] Langfuse dataset setup failed: {exc}")

    results = []
    try:
        for idx, item in enumerate(dataset, start=1):
            t0 = time.perf_counter()
            ds_item = ds_items_by_qid.get(item["id"])
            resp = bot.ask(item["question"], dataset_item=ds_item, run_name=run_name)
            latency = round(time.perf_counter() - t0, 2)

            scores = evaluate_response(item, resp).model_dump()
            if lf and resp.trace_id:
                try:
                    for metric_name in (
                        "scope_accuracy",
                        "language_match",
                        "citation_recall",
                        "tool_use_score",
                        "answer_relevance",
                        "correctness",
                        "hallucination_free",
                    ):
                        lf.score(
                            trace_id=resp.trace_id,
                            name=metric_name,
                            value=float(scores[metric_name]),
                            comment=scores.get("judge_reason")
                            if metric_name in {"answer_relevance", "correctness", "hallucination_free"}
                            else None,
                        )
                except Exception as exc:
                    print(f"[WARN] Langfuse scoring skipped for {item['id']}: {exc}")

            print(
                f"[{idx}/{len(dataset)}] {item['id']} ({item['category']}) | "
                f"rel={scores['answer_relevance']} corr={scores['correctness']} "
                f"no_hal={scores['hallucination_free']} cit={scores['citation_recall']} "
                f"tool={scores['tool_use_score']} ({latency}s)"
            )
            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "language": item["language"],
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                    "expected_sources": item.get("expected_sources", []),
                    "actual_answer": resp.answer,
                    "scope": resp.scope,
                    "citations": resp.citations,
                    "cypher_queries": resp.cypher_queries,
                    "tool_trace": resp.tool_trace,
                    "trace_id": resp.trace_id,
                    "latency_s": latency,
                    "scores": scores,
                }
            )
    finally:
        if lf:
            lf.flush()
        toolbox.close()

    summary = _aggregate(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "eval_results.json"
    out_file.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\n[OK] Full results saved to {out_file}")


if __name__ == "__main__":
    main()