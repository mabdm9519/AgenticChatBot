from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from src.config import settings


def is_langfuse_configured() -> bool:
    return bool(
        settings.langfuse_enabled
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    )


def get_langfuse_client():
    if not is_langfuse_configured():
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def _serialize_messages(messages: list[list[BaseMessage]]) -> list[dict[str, Any]]:
    out = []
    for batch in messages:
        for m in batch:
            out.append({"role": m.type, "content": str(m.content)[:2000]})
    return out


class LangfuseV2Handler(BaseCallbackHandler):
    def __init__(self, trace_name: str, question: str, metadata: dict[str, Any] | None = None) -> None:
        self.question = question
        self.client = get_langfuse_client()
        self.trace = (
            self.client.trace(
                name=trace_name,
                input={"question": question},
                metadata=metadata or {},
            )
            if self.client
            else None
        )
        self._spans: dict[UUID, Any] = {}

    def _parent(self, parent_run_id: UUID | None):
        if parent_run_id and parent_run_id in self._spans:
            return self._spans[parent_run_id]
        return self.trace

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.trace:
            return
        name = kwargs.get("name") or (serialized or {}).get("name") or "langgraph_chain"
        parent = self._parent(parent_run_id)
        self._spans[run_id] = parent.span(name=str(name), input=str(inputs)[:1500])

    def on_chain_end(self, outputs: dict[str, Any], *, run_id: UUID, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span:
            span.end(output=str(outputs)[:1500])

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span:
            span.end(level="ERROR", status_message=str(error))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.trace:
            return
        parent = self._parent(parent_run_id)
        model = (kwargs.get("invocation_params") or {}).get("model") or settings.llm_model
        self._spans[run_id] = parent.generation(
            name=f"llm:{model}",
            model=str(model),
            input=_serialize_messages(messages),
        )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        gen = self._spans.pop(run_id, None)
        if not gen:
            return
        text = ""
        usage = None
        if response.generations and response.generations[0]:
            first = response.generations[0][0]
            text = getattr(first, "text", "") or str(getattr(first, "message", ""))
            msg = getattr(first, "message", None)
            usage_meta = getattr(msg, "usage_metadata", None) if msg else None
            if isinstance(usage_meta, dict):
                usage = {
                    "input": usage_meta.get("input_tokens"),
                    "output": usage_meta.get("output_tokens"),
                    "total": usage_meta.get("total_tokens"),
                }
        gen.end(output=text[:3000], usage=usage)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        gen = self._spans.pop(run_id, None)
        if gen:
            gen.end(level="ERROR", status_message=str(error))

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.trace:
            return
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        parent = self._parent(parent_run_id)
        self._spans[run_id] = parent.span(name=f"tool:{name}", input=input_str[:1500])

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span:
            span.end(output=str(output)[:2000])

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._spans.pop(run_id, None)
        if span:
            span.end(level="ERROR", status_message=str(error))

    def finalize(self, output: str, metadata: dict[str, Any] | None = None) -> None:
        if self.trace and self.client:
            self.trace.update(
                input={"question": self.question},
                output={"answer": output},
                metadata=metadata or {},
            )
            self.client.flush()


def get_langfuse_callbacks(
    trace_name: str = "persian-rag-agent",
    question: str = "",
    metadata: dict[str, Any] | None = None,
) -> list[LangfuseV2Handler]:
    if not is_langfuse_configured():
        return []
    return [LangfuseV2Handler(trace_name=trace_name, question=question, metadata=metadata)]