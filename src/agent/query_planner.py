import json
import re
from pydantic import BaseModel
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.config import settings

PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")



class QueryPlan(BaseModel):
    language: str
    scope: str
    english_query: str
    persian_query: str
    keywords: list[str] = []
    reason: str = ""



PLANNER_SYSTEM = """You are a query analyzer for a chatbot about the `persian-rag` Python software repository.
Return ONLY valid JSON with keys:
- "language": "fa" if the user wrote in Persian, else "en"
- "scope":
  - "greeting": simple greeting like hi/hello/سلام
  - "out_of_scope": clearly unrelated to software, RAG, NLP, Python, or persian-rag (e.g., cooking, weather, football, history, general trivia)
  - "in_scope": anything related to persian-rag, its code, docs, benchmarks, dependencies, or RAG/NLP features (even if you are unsure whether the repo actually implements it)
- "english_query": concise English search query preserving technical/symbol names
- "persian_query": concise Persian search query for Persian docs
- "keywords": up to 6 key technical terms or symbol names (e.g. ["BM25", "normalize", "RRF"])
- "reason": 1 short sentence explaining scope decision"""



def plan_query(question: str, callbacks: list[Any] | None = None) -> QueryPlan:
    fallback_lang = "fa" if PERSIAN_CHAR_RE.search(question) else "en"
    try:
        llm = ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
            format="json",
        )
        config = {"callbacks": callbacks} if callbacks else {}
        ai_msg = llm.invoke(
            [SystemMessage(content=PLANNER_SYSTEM), HumanMessage(content=question)],
            config=config,
        )
        data = json.loads(str(ai_msg.content))
        return QueryPlan(
            language=data.get("language", fallback_lang),
            scope=data.get("scope", "in_scope"),
            english_query=data.get("english_query") or question,
            persian_query=data.get("persian_query") or question,
            keywords=data.get("keywords", [])[:6],
            reason=data.get("reason", ""),
        )
    except Exception:
        return QueryPlan(
            language=fallback_lang,
            scope="in_scope",
            english_query=question,
            persian_query=question,
            keywords=[],
            reason="fallback",
        )