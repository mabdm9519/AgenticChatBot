from src.agent.chatbot import AgenticRAGChatbot
from src.agent.tools import AgentToolbox
from src.ingestion.embedder import OllamaEmbedder
from src.sandbox.cypher_sandbox import CypherSandbox


def main() -> None:
    embedder = OllamaEmbedder()
    sandbox = CypherSandbox()
    toolbox = AgentToolbox(sandbox=sandbox, embedder=embedder)
    bot = AgenticRAGChatbot(toolbox=toolbox)

    print("Persian-RAG Agentic Knowledge Chatbot (type 'exit' to quit)")
    try:
        while True:
            q = input("\nYou: ").strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break

            res = bot.ask(q)
            print(f"\n[Scope={res.scope} | Lang={res.language}]")
            if res.tool_trace:
                print("Tools used:", [f"{t['tool']}({t['args']})" for t in res.tool_trace])
            if res.cypher_queries:
                print("Sandboxed Cypher:", res.cypher_queries)
            print(f"\nAssistant:\n{res.answer}")
            if res.citations:
                print("\nSources:", ", ".join(res.citations))
    finally:
        toolbox.close()


if __name__ == "__main__":
    main()