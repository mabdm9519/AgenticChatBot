import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from src.agent.chatbot import ChatResponse
from src.config import settings

PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


class EvalScores(BaseModel):
    scope_accuracy: float
    language_match: float
    citation_recall: float
    tool_use_score: float
    cypher_success_rate: float | None = None
    answer_relevance: float
    correctness: float
    hallucination_free: float
    judge_reason: str = ""


JUDGE_SYSTEM = """You are a strict RAG evaluation judge for the `persian-rag` repository chatbot.
Evaluate the Model Answer against the Question, Category, and Expected Answer.
Rules:
- If Category is simple/medium/complex/cross_lingual/code_specific and the Expected Answer gives concrete facts/files, but the Model Answer says "not found", "None", or lacks the answer, you MUST score correctness <= 0.2.
- If Category is out_of_scope or unanswerable, score correctness = 1.0 ONLY when the model clearly refuses/abstains without fabricating details.
- Write "reason" in English only.

Return ONLY valid JSON with keys:
- "answer_relevance": float 0.0 to 1.0
- "correctness": float 0.0 to 1.0
- "hallucination_free": float 0.0 to 1.0 (1.0 if grounded and nothing fabricated)
- "reason": 1 concise sentence in English."""

LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
def _detect_lang(text: str) -> str:
    fa_chars = len(PERSIAN_CHAR_RE.findall(text))
    en_chars = len(LATIN_CHAR_RE.findall(text))
    return "fa" if fa_chars > en_chars else "en"


def compute_deterministic_metrics(item: dict[str, Any], resp: ChatResponse) -> dict[str, Any]:
    category = item["category"]
    expected_lang = item["language"]
    expected_sources: list[str] = item.get("expected_sources", [])


    if category == "out_of_scope":
        scope_ok = 1.0 if resp.scope == "out_of_scope" else 0.0
    else:
        scope_ok = 1.0 if resp.scope == "in_scope" else 0.0


    lang_ok = 1.0 if _detect_lang(resp.answer) == expected_lang else 0.0


    if not expected_sources:
        cit_recall = 1.0
    else:
        cited_blob = " ".join(resp.citations) + " " + resp.answer
        hits = sum(1 for src in expected_sources if src in cited_blob or src.rsplit("/", 1)[-1] in cited_blob)
        cit_recall = round(hits / len(expected_sources), 3)


    num_tools = len(resp.tool_trace)
    if category == "out_of_scope":
        tool_score = 1.0 if num_tools == 0 else 0.0
    else:
        tool_score = 1.0 if num_tools >= 1 else 0.0

    cypher_rate: float | None = None
    if resp.cypher_queries:
        ok_cnt = sum(1 for q in resp.cypher_queries if q.get("ok"))
        cypher_rate = round(ok_cnt / len(resp.cypher_queries), 3)

    return {
        "scope_accuracy": scope_ok,
        "language_match": lang_ok,
        "citation_recall": cit_recall,
        "tool_use_score": tool_score,
        "cypher_success_rate": cypher_rate,
    }


def judge_answer(item: dict[str, Any], resp: ChatResponse) -> dict[str, Any]:
    prompt = (
        f"Category: {item['category']}\n"
        f"Question: {item['question']}\n"
        f"Expected Answer/Behavior: {item['expected_answer']}\n"
        f"Actual Citations Observed: {resp.citations}\n"
        f"Tools Called: {[t['tool'] for t in resp.tool_trace]}\n"
        f"Model Answer:\n{resp.answer}"
    )
    try:
        llm = ChatOllama(
            model=settings.judge_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
            format="json",
        )
        msg = llm.invoke([SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=prompt)])
        data = json.loads(str(msg.content))
        return {
            "answer_relevance": round(float(data.get("answer_relevance", 0.0)), 3),
            "correctness": round(float(data.get("correctness", 0.0)), 3),
            "hallucination_free": round(float(data.get("hallucination_free", 0.0)), 3),
            "judge_reason": str(data.get("reason", "")),
        }
    except Exception as exc:
        return {
            "answer_relevance": 0.0,
            "correctness": 0.0,
            "hallucination_free": 0.0,
            "judge_reason": f"judge_error: {exc}",
        }


def evaluate_response(item: dict[str, Any], resp: ChatResponse) -> EvalScores:
    det = compute_deterministic_metrics(item, resp)
    llm_scores = judge_answer(item, resp)
    return EvalScores(**det, **llm_scores)