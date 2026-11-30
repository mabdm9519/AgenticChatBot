# Persian-RAG Agentic Knowledge Chatbot

Bilingual (Persian & English) Agentic Graph-RAG chatbot over `sadrmanesh/persian-rag`, built with **Python, LangGraph, LangChain (`langchain-ollama`, `langchain-neo4j`), Neo4j 5.26, a 4-layer Cypher Execution Sandbox, and optional Langfuse v2 monitoring**.

## Prerequisites
- Python 3.11+
- Docker & Docker Compose
- [Ollama](https://ollama.com/) with a local chat model and `nomic-embed-text-v1.5` pulled:
```bash
ollama pull hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0
```

## Setup & Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d
```

*(Optional Langfuse v2 Tracing)*: Open `http://localhost:3000`, create a project/API keys, and set `LANGFUSE_ENABLED=true`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` in `.env`. The chatbot and evaluation run cleanly even with `LANGFUSE_ENABLED=false`.

## Project Structure
- `src/config.py`: Central Pydantic settings loader (`.env`)
- `src/ingestion/`: Repository file filtering, Python AST parser, Markdown section parser, cached `OllamaEmbeddings`, and Neo4j loader
- `src/sandbox/`: 4-layer read-only Cypher validator and sandboxed executor (`Neo4jGraph`)
- `src/agent/`: Bilingual query planner, Neo4j/RRF retrieval tools, and LangGraph `StateGraph` agent
- `src/monitoring/`: Optional Langfuse v2 callback handler
- `src/eval/`: Deterministic + LLM-as-Judge component metrics
- `eval/dataset.json`: 21-question benchmark across all 7 required categories
- `docs/architecture.md` & `docs/evaluation_report.md`: Technical documentation and evaluation results

## Step-by-Step Execution
1. **Verify Neo4j/Ollama connectivity & audit repository:**
   ```bash
   python -m scripts.verrify
   ```
2. **Prepare & clean knowledge data (`data/processed/graph_data.json` & `prep_report.json`):**
   ```bash
   python -m scripts.prepare_data
   ```
3. **Generate embeddings & load Knowledge Graph into Neo4j:**
   ```bash
   python -m scripts.load_neo4j
   ```
4. **Test the 4-layer Cypher Execution Sandbox:**
   ```bash
   python -m scripts.test_sandbox
   ```
5. **Run interactive bilingual chatbot:**
   ```bash
   python -m scripts.chat
   ```
6. **Run the 7-category evaluation benchmark, generate report & package submission ZIP:**
   ```bash
   python -m scripts.run_eval
   python -m scripts.generate_eval_report
   ```