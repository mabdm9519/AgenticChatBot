import json
import re
from typing import Annotated, Any, TypedDict
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from src.agent.query_planner import QueryPlan, plan_query
from src.agent.tools import AgentToolbox
from src.config import settings
from src.monitoring.langfuse_client import get_langfuse_callbacks

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
ORPHAN_TOOL_CALL_RE = re.compile(r"(\{\s*\"name\"\s*:.*?\})\s*</tool_call>", re.DOTALL)

GRAPH_SCHEMA_HINT = """Neo4j Graph Schema for `persian-rag`:
Nodes:
- File(path='src/persian_rag/normalize.py', name='normalize.py', kind ['code'|'test'|'doc'|'config'|'script'], lang, module_name='persian_rag.normalize', summary, module_code)
- Class(id, name, file_path, bases, docstring, source, start_line, end_line)
- Function(id, name, qualname, file_path, signature, docstring, source, is_method, is_async, start_line, end_line)
- DocSection(id, file_path, title, heading_path, level, lang, text, order)
- ExternalPackage(name, spec, group)
Relationships:
- (File)-[:CONTAINS_CLASS]->(Class)
- (File)-[:CONTAINS_FUNCTION]->(Function)
- (Class)-[:HAS_METHOD]->(Function)
- (Function)-[:CALLS]->(Function)
- (File)-[:IMPORTS]->(File)
- (File)-[:USES_PACKAGE]->(ExternalPackage)
- (File)-[:TESTS]->(File)
- (File)-[:HAS_SECTION]->(DocSection)
- (DocSection)-[:NEXT_SECTION]->(DocSection)
- (File)-[:TRANSLATION_OF]-(File)
- (DocSection)-[:DOCUMENTS]->(File|Class|Function)
Note: File.name includes extension (e.g. 'normalize.py'). Prefer `f.module_name = 'persian_rag.normalize'` or `f.path CONTAINS 'normalize'`. In UNION queries, all branches MUST use the same RETURN column alias (or prefer OPTIONAL MATCH)."""

AGENT_SYSTEM_PROMPT = f"""You are a precise technical assistant for the `persian-rag` GitHub repository.
You MUST ground every claim strictly in tool outputs from the Neo4j Knowledge Graph.

{GRAPH_SCHEMA_HINT}

Rules:
1. Always search before answering. When searching code (`target='code'` or `inspect_symbol`), use the English query or exact symbol/module name (not a full Persian sentence). Also search Persian docs when helpful.
2. Use `hybrid_search` for concepts, docs, and implementations. Use `list_files` when asked which files exist in a directory (e.g. `src/persian_rag/vectorstores/`). Use `inspect_symbol` for a known class/function/file. Use `run_cypher` for structural/graph queries.
3. In `run_cypher`, NEVER write multiple `RETURN` statements in one query—use a single `MATCH` + `OPTIONAL MATCH` + one `RETURN` at the end (e.g. `MATCH (target:File {{module_name: 'persian_rag.normalize'}}) OPTIONAL MATCH (imp:File)-[:IMPORTS]->(target) OPTIONAL MATCH (t:File)-[:TESTS]->(target) RETURN collect(DISTINCT imp.path) AS imported_by, collect(DISTINCT t.path) AS tested_by`). If `run_cypher` fails, fall back to `inspect_symbol` or `hybrid_search`.
4. Answer in the SAME language as the user's question (Persian for Persian questions, English for English questions).
5. Cite exact file paths (and symbol names when relevant), e.g., `[src/persian_rag/normalize.py]`.
6. STRICT GROUNDING: Never treat a failed tool call (`ok=false`) as evidence that something does not exist. Only answer from successful tool outputs; if successful searches still lack the answer, state clearly that the `persian-rag` repository does not contain that information."""


class ChatResponse(BaseModel):
    answer: str
    scope: str
    language: str
    citations: list[str] = []
    cypher_queries: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    trace_id: str | None = None


class AgentState(TypedDict):
    question: str
    plan: QueryPlan | None
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    seen_calls: list[str]
    citations: list[str]
    cypher_queries: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    final_answer: str


def _collect_citations(raw_json: str, citations: set[str]) -> None:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return
    rows = data.get("results") or data.get("rows") or []
    for r in rows:
        if isinstance(r, dict):
            for key in ("file_path", "translated_file", "path"):
                val = r.get(key)
                if isinstance(val, str) and "\n" not in val and " " not in val and (
                    "/" in val or val.endswith((".md", ".py", ".toml", ".yml"))
                ):
                    citations.add(val)


def _normalize_tool_calls(ai_msg: AIMessage) -> AIMessage:
    if getattr(ai_msg, "tool_calls", None):
        return ai_msg
    content = str(ai_msg.content or "")
    matches = list(TOOL_CALL_TAG_RE.finditer(content)) or list(ORPHAN_TOOL_CALL_RE.finditer(content))
    parsed = []
    for m in matches:
        try:
            obj = json.loads(m.group(1))
            if "name" in obj:
                parsed.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "name": obj["name"],
                        "args": obj.get("arguments", {}),
                    }
                )
        except json.JSONDecodeError:
            continue
    if parsed:
        return AIMessage(content="", tool_calls=parsed)
    return ai_msg


class AgenticRAGChatbot:
    def __init__(self, toolbox: AgentToolbox, max_steps: int = 6) -> None:
        self.toolbox = toolbox
        self.max_steps = max_steps
        self._tools = toolbox.as_langchain_tools()
        self._llm = ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
            num_ctx=8192,
        )
        self._llm_with_tools = self._llm.bind_tools(self._tools)
        self._graph = self._build_graph()


    
    
    
    def _planner_node(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        callbacks = config.get("callbacks")
        plan = plan_query(state["question"], callbacks=callbacks)
        if plan.scope in {"greeting", "out_of_scope"}:
            return {"plan": plan}

        lang_instruction = (
            "IMPORTANT: Answer ONLY in Persian (فارسی)."
            if plan.language == "fa"
            else "IMPORTANT: Answer ONLY in English."
        )
        user_prompt = (
            f"User Question ({plan.language}): {state['question']}\n"
            f"Search Hints -> English: '{plan.english_query}' | Persian: '{plan.persian_query}' | Keywords: {plan.keywords}\n"
            f"{lang_instruction}"
        )
        return {
            "plan": plan,
            "messages": [
                SystemMessage(content=AGENT_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
        }

    def _refusal_node(self, state: AgentState) -> dict[str, Any]:
        plan = state["plan"]
        assert plan is not None
        if plan.scope == "greeting":
            msg = (
                "سلام! من دستیار دانش مخزن `persian-rag` هستم. می‌توانید سؤالات خود درباره کدها، مستندات و معماری این پروژه را به فارسی یا انگلیسی بپرسید."
                if plan.language == "fa"
                else "Hello! I am the knowledge assistant for the `persian-rag` repository. Ask me anything about its code, docs, tests, or architecture."
            )
        else:
            msg = (
                "این سؤال خارج از محدوده مخزن دانش `persian-rag` است. من فقط می‌توانم به پرسش‌های مرتبط با کدها، مستندات، تست‌ها و پیکربندی پروژه `persian-rag` پاسخ دهم."
                if plan.language == "fa"
                else "This question is outside the scope of the `persian-rag` knowledge base. I can only answer questions about the `persian-rag` repository's code, documentation, tests, and configuration."
            )
        return {"final_answer": msg}


    def _initial_retrieval_node(self, state: AgentState) -> dict[str, Any]:
            plan = state["plan"]
            assert plan is not None
            citations = set(state["citations"])
            tool_trace = list(state["tool_trace"])
    
            en_res = self.toolbox.hybrid_search(query=plan.english_query, target="all", top_k=5)
            en_json = json.dumps(en_res, ensure_ascii=False, default=str)
            _collect_citations(en_json, citations)
            tool_trace.append({"step": 0, "tool": "initial_hybrid_search_en", "args": {"query": plan.english_query}})
    
            context_blocks = [f"[Initial English Hybrid Search Results]:\n{en_json}"]
    
            if plan.language == "fa":
                fa_res = self.toolbox.hybrid_search(query=plan.persian_query, target="doc", top_k=4)
                fa_json = json.dumps(fa_res, ensure_ascii=False, default=str)
                _collect_citations(fa_json, citations)
                tool_trace.append({"step": 0, "tool": "initial_hybrid_search_fa", "args": {"query": plan.persian_query}})
                context_blocks.append(f"[Initial Persian Doc Search Results]:\n{fa_json}")
    
            lang_instruction = (
                "IMPORTANT: Answer ONLY in Persian (فارسی)."
                if plan.language == "fa"
                else "IMPORTANT: Answer ONLY in English."
            )
            context_msg = HumanMessage(
                content=(
                    "Here is initial retrieved context from the repository. Use tools (`run_cypher`, `inspect_symbol`, "
                    "`hybrid_search`, `get_doc_translation`) if you need exact graph edges, full function code, or more details.\n\n"
                    + "\n\n".join(context_blocks)
                    + f"\n\n{lang_instruction}"
                )
            )
            return {
                "messages": [context_msg],
                "citations": sorted(citations),
                "tool_trace": tool_trace,
            }
    

    def _agent_node(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        allow_tools = state["step_count"] < (self.max_steps - 1)
        model = self._llm_with_tools if allow_tools else self._llm
        ai_msg = model.invoke(state["messages"], config=config)
        if allow_tools:
            ai_msg = _normalize_tool_calls(ai_msg)
        else:
            ai_msg = AIMessage(content=str(ai_msg.content or ""))
        return {"messages": [ai_msg], "step_count": state["step_count"] + 1}

    def _tools_node(self, state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []

        seen = set(state["seen_calls"])
        citations = set(state["citations"])
        cypher_queries = list(state["cypher_queries"])
        tool_trace = list(state["tool_trace"])
        tool_messages: list[ToolMessage] = []

        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
            call_sig = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"

            if call_sig in seen:
                result_str = json.dumps(
                    {
                        "ok": False,
                        "error": "Duplicate tool call with identical arguments. Try a different query, fix the Cypher, or use inspect_symbol / hybrid_search.",
                    }
                )
            else:
                seen.add(call_sig)
                result_str = self.toolbox.dispatch(name, args)
                _collect_citations(result_str, citations)

            if name == "run_cypher":
                parsed = json.loads(result_str)
                cypher_queries.append(
                    {
                        "cypher": args.get("cypher", ""),
                        "ok": parsed.get("ok"),
                        "row_count": parsed.get("row_count", 0),
                        "error": parsed.get("error"),
                    }
                )

            tool_trace.append({"step": state["step_count"], "tool": name, "args": args})
            tool_messages.append(ToolMessage(content=result_str, tool_call_id=call_id, name=name))

        return {
            "messages": tool_messages,
            "seen_calls": list(seen),
            "citations": sorted(citations),
            "cypher_queries": cypher_queries,
            "tool_trace": tool_trace,
        }

    def _finalize_node(self, state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        return {"final_answer": str(last_msg.content or "").strip()}

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("planner", self._planner_node)
        builder.add_node("refusal", self._refusal_node)
        builder.add_node("initial_retrieval", self._initial_retrieval_node)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)
        builder.add_node("finalize", self._finalize_node)

        builder.add_edge(START, "planner")
        builder.add_conditional_edges(
            "planner",
            lambda s: "refusal" if s["plan"] and s["plan"].scope in {"greeting", "out_of_scope"} else "initial_retrieval",
            {"refusal": "refusal", "initial_retrieval": "initial_retrieval"},
        )
        builder.add_edge("refusal", END)
        builder.add_edge("initial_retrieval", "agent")
        builder.add_conditional_edges(
            "agent",
            lambda s: "tools" if (getattr(s["messages"][-1], "tool_calls", None) and s["step_count"] < self.max_steps) else "finalize",
            {"tools": "tools", "finalize": "finalize"},
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("finalize", END)
        return builder.compile()

    def ask(
        self,
        question: str,
        dataset_item: Any = None,
        run_name: str | None = None,
    ) -> ChatResponse:
        callbacks = get_langfuse_callbacks(
            trace_name="persian-rag-chat",
            question=question,
            metadata={"llm": settings.llm_model, "embedding": settings.embedding_model},
        )
        initial_state: AgentState = {
            "question": question,
            "plan": None,
            "messages": [],
            "step_count": 0,
            "seen_calls": [],
            "citations": [],
            "cypher_queries": [],
            "tool_trace": [],
            "final_answer": "",
        }
        final_state = self._graph.invoke(
            initial_state,
            config={"callbacks": callbacks} if callbacks else {},
        )
        plan = final_state["plan"]
        resp = ChatResponse(
            answer=final_state["final_answer"],
            scope=plan.scope if plan else "in_scope",
            language=plan.language if plan else "en",
            citations=final_state["citations"],
            cypher_queries=final_state["cypher_queries"],
            tool_trace=final_state["tool_trace"],
        )
        trace_id = None
        if callbacks:
            trace_obj = callbacks[0].trace
            callbacks[0].finalize(
                output=resp.answer,
                metadata={"scope": resp.scope, "language": resp.language, "citations": resp.citations},
            )
            if trace_obj:
                trace_id = trace_obj.id
                if dataset_item is not None and run_name:
                    dataset_item.link(trace_obj, run_name)
        resp.trace_id = trace_id
        return resp