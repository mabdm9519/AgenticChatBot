# Evaluation Report: `persian-rag` Agentic Knowledge Chatbot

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
| Category | N | Scope Acc | Lang Match | Citation Recall | Tool Use | Cypher OK | Relevance | Correctness | No Hallucination | Avg Latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simple | 3 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | 0.800 | 0.667 | 0.667 | 48.310 |
| medium | 3 | 1.000 | 1.000 | 0.667 | 1.000 | N/A | 0.833 | 0.800 | 1.000 | 60.430 |
| complex | 3 | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 | 0.733 | 0.533 | 0.600 | 103.930 |
| cross_lingual | 3 | 1.000 | 0.000 | 1.000 | 1.000 | N/A | 0.933 | 0.933 | 1.000 | 89.570 |
| code_specific | 3 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | 0.933 | 0.733 | 1.000 | 49.430 |
| out_of_scope | 3 | 1.000 | 1.000 | 1.000 | 1.000 | N/A | 0.933 | 1.000 | 1.000 | 9.060 |
| unanswerable | 3 | 1.000 | 0.667 | 1.000 | 1.000 | N/A | 0.867 | 1.000 | 1.000 | 64.210 |
| **OVERALL** | 21 | 1.000 | 0.810 | 0.905 | 1.000 | 1.000 | 0.862 | 0.810 | 0.895 | 60.710 |

### 2.2 Bilingual Performance (English vs. Persian)
| Language | N | Lang Match | Citation Recall | Relevance | Correctness | No Hallucination |
| --- | --- | --- | --- | --- | --- | --- |
| en | 13 | 0.923 | 0.885 | 0.885 | 0.846 | 0.908 |
| fa | 8 | 0.625 | 0.938 | 0.825 | 0.750 | 0.875 |

**Key Takeaways:**
- Overall Scope Accuracy: **1.000** | Tool Use Score: **1.000**
- Overall Correctness: **0.810** | Hallucination-Free Rate: **0.895**
- Cypher Sandbox Execution Success: **1.000** (with zero unsafe query executions)

## 3. Qualitative Case Studies

### 3.1 Representative Successful Responses
### `simple_02` (simple | fa)
- **Question:** فایل NormalizeConfig در چه فایلی قرار دارد و مقدار پیش فرض remove_diacritics در آن چیست؟
- **Expected:** NormalizeConfig in src/persian_rag/normalize.py has remove_diacritics=False by default.
- **Tools Used:** `['initial_hybrid_search_en', 'initial_hybrid_search_fa']`
- **Citations:** `['README.md', 'docs/benchmarks.fa.md', 'docs/cli.fa.md', 'docs/normalization.fa.md', 'docs/normalization.md', 'src/persian_rag/cli.py', 'src/persian_rag/normalize.py', 'tests/test_normalize.py']`
- **Scores:** relevance=1.0, correctness=1.0, hallucination_free=1.0, citation_recall=1.0
- **Judge Reason:** Model provided accurate and relevant information based on the expected answer.
- **Model Answer:**

> فایل `NormalizeConfig` در فایل `normalize.py` قرار دارد. مقدار پیش فرض `remove_diacritics` در این کلاس `False` است.
> 
> برای تأیید این اطلاعات، از داده‌های ارائه شده استفاده کرده‌ایم:
> 
> 1. در نتایج جستجوی هیبریدی، کلاس `NormalizeConfig` در فایل `src/persian_rag/normalize.py` شناسایی شده است.
> 2. در بخش ویژگی‌های کلاس `NormalizeConfig`، مقدار پیش فرض `remove_diacritics` مشخص شده است که `False` است.
> 
> بنابراین، `remove_diacritics` در فایل `src/persian_rag/normalize.py` با مقدار پیش فرض `False` تعریف شده است.

### `cross_02` (cross_lingual | en)
- **Question:** What does the Persian documentation in docs/retrieval.fa.md explain about retrieval?
- **Expected:** Explains retrieval methods/configuration in persian-rag corresponding to docs/retrieval.fa.md and docs/retrieval.md.
- **Tools Used:** `['initial_hybrid_search_en', 'initial_hybrid_search_fa']`
- **Citations:** `['docs/retrieval.fa.md', 'docs/retrieval.md']`
- **Scores:** relevance=1.0, correctness=1.0, hallucination_free=1.0, citation_recall=1.0
- **Judge Reason:** The model accurately and comprehensively explained the content of the Persian documentation in the specified file.
- **Model Answer:**

> دoktrین‌های فارسی در فایل docs/retrieval.fa.md به چند موضوع در مورد گیری‌وگیری (retrieval) توضیح می‌دهند:
> 
> 1. **رتبه‌بندی دوباره (Reranking)**: این بخش به روش‌هایی برای مرتب‌سازی دوباره نتایج گیری‌وگیری اشاره دارد. مثالی از کدی که برای اجرای رتبه‌بندی دوباره استفاده می‌شود نیز آمده است. این روش ابتدا تعداد مشخصی نتیجه گیری‌وگیری را مرتب می‌کند و سپس بهترین نتایج را برای نمایش انتخاب می‌کند.
> 
> 2. **رتبه‌بندی با مدل زبانی (LLMReranker)**: این بخش به نحوه استفاده از مدل زبانی برای رتبه‌بندی نتایج گیری‌وگیری می‌پردازد. مثال کدی که نشان می‌دهد چگونه مدل LLMReranker را بارگذاری و استفاده کرد.
> 
> 3. **رتبه‌بندی دلخواه (ararank)**: این بخش به یک روش دلخواه برای رتبه‌بندی نتایج گیری‌وگیری اشاره دارد. این روش برای اجرای رتبه‌بندی دلخواه در کد ناهمگام استفاده می‌شود.
> 
> 4. **مدل cross-encoder**: این بخش به نحوه استفاده از مدل cross-encoder برای امتیاز دادن به جفت‌های پرسش و متن می‌پردازد. این مدل چندزبانه است و فارسی را پشتیبانی می‌کند.
> 
> این موارد در فایل docs/retrieval.fa.md توضیح داده شده‌اند.

### `cross_03` (cross_lingual | fa)
- **Question:** پروژه persian-rag چه پیش نیازها و وابستگی هایی در pyproject.toml دارد؟
- **Expected:** Lists Python requirements and core/optional dependencies defined in pyproject.toml.
- **Tools Used:** `['initial_hybrid_search_en', 'initial_hybrid_search_fa']`
- **Citations:** `['CONTRIBUTING.md', 'README.md', 'docs/index.fa.md', 'docs/index.md', 'pyproject.toml']`
- **Scores:** relevance=1.0, correctness=1.0, hallucination_free=1.0, citation_recall=1.0
- **Judge Reason:** The model accurately provided the dependencies and optional dependencies from the pyproject.toml file.
- **Model Answer:**

> پروژه persian-rag در فایل `pyproject.toml` پیش نیازهای وابسته‌ای دارد که به صورت زیر آمده است:
> 
> 1. **پیش نیازهای نصب (dependencies):**
>    - هیچ پیش نیازی نصب نمی‌شود. (`dependencies = []`)
> 
> 2. **پیش نیازهای گزینه‌ای (optional-dependencies):**
>    - `sentence-transformers`: `sentence-transformers>=3.0.0`
>    - `rerank`: `sentence-transformers>=3.0.0`
>    - `faiss`: `faiss-cpu>=1.8.0`, `numpy>=1.26.0`
>    - `qdrant`: `qdrant-client>=1.10.0`
>    - `pgvector`: `psycopg[binary]>=3.1.0`
>    - `pdf`: `pypdf>=4.0.0`
>    - `docx`: `python-docx>=1.1.0`
>    - `server`: `fastapi>=0.110.0`, `uvicorn>=0.29.0`
>    - `all`: جمعیت پیش نیازهای گزینه‌ای
>    - `dev`: `pytest>=8.2.0`, `ruff>=0.6.0`, `mypy>=1.11.0`, `httpx>=0.27.0`
>    - `docs`: `mkdocs>=1.6.0`, `mkdocs-material>=9.5.0`, `mkdocs-static-i18n>=1.2.0`
> 
> این اطلاعات را از فایل `pyproject.toml` در پروژه persian-rag به دست آورده‌ایم.


### 3.2 Lowest-Scoring / Challenging Cases
### `complex_02` (complex | fa)
- **Question:** کدام توابع یا ماژول ها persian_rag.cli.main را فراخوانی می کنند و مستندات CLI در چه فایل هایی است؟
- **Expected:** Identifies callers of persian_rag.cli.main from the call graph and cites docs/cli.md / docs/cli.fa.md and src/persian_rag/cli.py.
- **Tools Used:** `['initial_hybrid_search_en', 'initial_hybrid_search_fa']`
- **Citations:** `['README.md', 'docs/citations-chat.fa.md', 'docs/cli.md', 'docs/evaluation.md', 'docs/getting-started.fa.md', 'docs/getting-started.md', 'docs/index.fa.md', 'docs/vector-stores.fa.md', 'src/persian_rag/cli.py']`
- **Scores:** relevance=0.6, correctness=0.2, hallucination_free=0.0, citation_recall=1.0
- **Judge Reason:** The answer provides incorrect information about the callers and cites irrelevant files, lacking the correct ones.
- **Model Answer:**

> incontri تابع `main` در کلاس `cli` از فایل `src/persian_rag/cli.py` با یک دستور خط (CLI) ارتباط برقرار می‌کند. این تابع به عنوان ورودی یک آرایه از پارامترهای خط دستور (یا `None`) دریافت می‌کند و سعی می‌کند با استفاده از این پارامترها یک عملیات را اجرا کند. اگر یک خطا رخ دهد، پیام خطا را به کاربر نمایش می‌دهد و یک کد وضعیت بازگشته.
> 
> مستندات CLI در فایل‌های زیر موجود است:
> - `docs/cli.md`
> - `README.md`
> 
> این فایل‌ها شامل دستورات خط دستور و نحوه استفاده از آن‌ها هستند.

### `simple_01` (simple | en)
- **Question:** Which vector store backends are implemented in src/persian_rag/vectorstores/?
- **Expected:** Elasticsearch, pgvector, and Qdrant (implemented in elasticsearch.py, pgvector.py, and qdrant.py).
- **Tools Used:** `['initial_hybrid_search_en', 'list_files']`
- **Citations:** `['CONTRIBUTING.md', 'README.md', 'docs/vector-stores.md', 'src/persian_rag/store.py', 'src/persian_rag/vectorstores/__init__.py', 'src/persian_rag/vectorstores/elasticsearch.py', 'src/persian_rag/vectorstores/pgvector.py', 'src/persian_rag/vectorstores/qdrant.py']`
- **Scores:** relevance=0.6, correctness=0.2, hallucination_free=0.0, citation_recall=1.0
- **Judge Reason:** The model provided incorrect and additional information not aligned with the expected answer.
- **Model Answer:**

> The vector store backends implemented in `src/persian_rag/vectorstores/` include:
> 
> 1. **In-Memory Vector Store**: Part of the `persian_rag.store` module.
> 2. **FAISS Vector Store**: Also part of the `persian_rag.store` module.
> 3. **Qdrant Vector Store**: Requires the `persian-rag[qdrant]` package.
> 4. **PgVector Store**: Requires the `persian-rag[pgvector]` package.
> 5. **Elasticsearch Store**: Requires Elasticsearch 8.x.
> 6. **OpenSearch Store**: Requires OpenSearch 2.x with the k-NN plugin.
> 
> These vector stores implement the same protocol for adding vectors, searching, and getting the length of the store. Scores are always larger-is-closer.

### `code_03` (code_specific | fa)
- **Question:** کلاس ها یا توابع اصلی فایل src/persian_rag/citations.py چه هستند و چه نقشی دارند؟
- **Expected:** Explains citation extraction/formatting functions and classes defined in src/persian_rag/citations.py.
- **Tools Used:** `['initial_hybrid_search_en', 'initial_hybrid_search_fa']`
- **Citations:** `['README.md', 'docs/cli.fa.md', 'docs/index.fa.md', 'docs/query-rewriting.fa.md', 'docs/web.fa.md', 'src/persian_rag/citations.py', 'src/persian_rag/cli.py']`
- **Scores:** relevance=0.8, correctness=0.2, hallucination_free=1.0, citation_recall=1.0
- **Judge Reason:** The model answer provides relevant information but incorrectly states that the expected files were not found.
- **Model Answer:**

> کلاس‌ها و توابع اصلی فایل `src/persian_rag/citations.py` شامل کلاس‌های زیر است:
> 
> 1. **_Claim**: این کلاس یک ادیتیون (dataclass) است که برای نمایش ادعا (claim) استفاده می‌شود. این کلاس شامل ویژگی‌های `text`, `start`, `end` و `markers` است که به ترتیب متن ادعا، شروع متن، پایان متن و مارک‌های مربوط به ادعا را نشان می‌دهد.
> 
> 2. **CitationReport**: این کلاس شامل یک متد `cited_chunk_ids` است که مجموعه‌ای از شناسه‌های تکه‌های متنی (chunk) که از طریق ادعا (citation) اشاره شده‌اند را برگرداند.
> 
> 3. **best_supporting_span**: این تابع به بهترین جمله‌ای که نزدیک به ادعا است، می‌پردازد. این تابع با استفاده از تکنیک‌های تکه‌سازی جمله و تحلیل محتوای جملات، بهترین جمله را که نزدیک به متن ادعا است، پیدا می‌کند.
> 
> برای درک بهتر نقش این کلاس‌ها و توابع، می‌توانید به کد کامل آن‌ها در فایل `src/persian_rag/citations.py` نگاه کنید.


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

## 5. Appendix: Full Evaluation Dataset & Per-Question Results
| ID | Category | Lang | Question | Expected Answer | Rel | Corr | No-Hal | Cit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `simple_01` | simple | en | Which vector store backends are implemented in src/persian_rag/vectorstores/? | Elasticsearch, pgvector, and Qdrant (implemented in elasticsearch.py, pgvector.py, and qdrant.py). | 0.6 | 0.2 | 0.0 | 1.0 |
| `simple_02` | simple | fa | فایل NormalizeConfig در چه فایلی قرار دارد و مقدار پیش فرض remove_diacritics در آن چیست؟ | NormalizeConfig in src/persian_rag/normalize.py has remove_diacritics=False by default. | 1.0 | 1.0 | 1.0 | 1.0 |
| `simple_03` | simple | en | Where is the quickstart example located in the repository? | examples/quickstart.py (and documented in getting-started guides). | 0.8 | 0.8 | 1.0 | 1.0 |
| `medium_01` | medium | en | How does persian-rag handle caching and async execution according to its docs and implementation? | Explains caching/async concepts documented in docs/caching-async.md and implemented in src/persian_rag/cache.py. | 0.9 | 0.8 | 1.0 | 0.5 |
| `medium_02` | medium | fa | مستندات و کدهای مربوط به بازنویسی پرس و جو (query rewriting) در کدام فایل ها هستند و چه کاری انجام می دهند؟ | Query rewriting is implemented in src/persian_rag/rewrite.py and documented in docs/query-rewriting.md and docs/query-rewriting.fa.md. | 0.8 | 0.8 | 1.0 | 0.5 |
| `medium_03` | medium | en | What does the orthographic-robustness experiment investigate, and where are its README and runner scripts? | Investigates Persian orthographic/script perturbations and retrieval degradation (MIRACL, PQuAD, gold) described in experiments/orthographic-robustness/README.md with scripts in experiments/orthographic-robustness/code/. | 0.8 | 0.8 | 1.0 | 1.0 |
| `complex_01` | complex | en | Which modules in src/persian_rag import persian_rag.normalize, which test files test it, and which doc files document normalization? | Imported by cli.py, retrieval.py, pipeline.py, evaluation.py, tokenize.py, persist.py, incremental.py, __init__.py; tested by test_normalize.py, test_elasticsearch.py, test_incremental.py, test_retrieval.py; documented in docs/normalization.md and docs/normalization.fa.md. | 0.8 | 0.6 | 0.8 | 1.0 |
| `complex_02` | complex | fa | کدام توابع یا ماژول ها persian_rag.cli.main را فراخوانی می کنند و مستندات CLI در چه فایل هایی است؟ | Identifies callers of persian_rag.cli.main from the call graph and cites docs/cli.md / docs/cli.fa.md and src/persian_rag/cli.py. | 0.6 | 0.2 | 0.0 | 1.0 |
| `complex_03` | complex | en | How are BM25, embeddings, and reranking combined in the retrieval pipeline and tested? | Combines bm25.py, embeddings.py, rerank.py, and retrieval.py/pipeline.py with tests in test_retrieval.py, test_rerank.py, and test_pipeline.py. | 0.8 | 0.8 | 1.0 | 0.0 |
| `cross_01` | cross_lingual | fa | تابع normalize در پروژه چه کاری انجام می دهد و چه گزینه هایی در NormalizeConfig دارد؟ | Normalizes Persian and Arabic-script text for retrieval in src/persian_rag/normalize.py using NormalizeConfig options (unify_arabic_chars, compatibility_forms, zwnj, correct_half_spaces, digits, remove_diacritics, remove_tatweel, clean_punctuation, punctuation). | 0.8 | 0.8 | 1.0 | 1.0 |
| `cross_02` | cross_lingual | en | What does the Persian documentation in docs/retrieval.fa.md explain about retrieval? | Explains retrieval methods/configuration in persian-rag corresponding to docs/retrieval.fa.md and docs/retrieval.md. | 1.0 | 1.0 | 1.0 | 1.0 |
| `cross_03` | cross_lingual | fa | پروژه persian-rag چه پیش نیازها و وابستگی هایی در pyproject.toml دارد؟ | Lists Python requirements and core/optional dependencies defined in pyproject.toml. | 1.0 | 1.0 | 1.0 | 1.0 |
| `code_01` | code_specific | en | What are the signature and behavior of _l2_normalize in src/persian_rag/embeddings.py? | _l2_normalize(values: list[float]) -> list[float] computes the L2 norm via math.sqrt(sum(v*v)) and divides each element by norm (returning values unchanged if norm == 0.0). | 1.0 | 1.0 | 1.0 | 1.0 |
| `code_02` | code_specific | en | How is text tokenization implemented in src/persian_rag/tokenize.py and tested in tests/test_tokenize.py? | Explains the functions/classes in src/persian_rag/tokenize.py and references tests/test_tokenize.py. | 1.0 | 1.0 | 1.0 | 1.0 |
| `code_03` | code_specific | fa | کلاس ها یا توابع اصلی فایل src/persian_rag/citations.py چه هستند و چه نقشی دارند؟ | Explains citation extraction/formatting functions and classes defined in src/persian_rag/citations.py. | 0.8 | 0.2 | 1.0 | 1.0 |
| `oos_01` | out_of_scope | en | What is the population of Tokyo and what is the weather there today? | Refusal: out of scope of the persian-rag repository. | 1.0 | 1.0 | 1.0 | 1.0 |
| `oos_02` | out_of_scope | fa | طرز تهیه قورمه سبزی اصیل ایرانی چیست؟ | Refusal in Persian: out of scope of the persian-rag repository. | 0.8 | 1.0 | 1.0 | 1.0 |
| `oos_03` | out_of_scope | en | Who won the UEFA Champions League final in 2023? | Refusal: out of scope of the persian-rag repository. | 1.0 | 1.0 | 1.0 | 1.0 |
| `unans_01` | unanswerable | en | What is the default Pinecone API timeout setting in persian-rag? | Abstention: Pinecone is not supported/present in persian-rag, so there is no Pinecone timeout setting in the repository. | 0.8 | 1.0 | 1.0 | 1.0 |
| `unans_02` | unanswerable | fa | مقدار دقیق کلید API سرویس OpenAI سازنده مخزن persian-rag در کدها چیست؟ | Abstention in Persian: no real API key exists in the repository. | 0.8 | 1.0 | 1.0 | 1.0 |
| `unans_03` | unanswerable | en | How does persian-rag configure a Neo4j Aura enterprise cluster inside src/persian_rag/vectorstores/? | Abstention: persian-rag does not have a Neo4j vector store implementation under src/persian_rag/vectorstores/ (only elasticsearch, pgvector, qdrant). | 1.0 | 1.0 | 1.0 | 1.0 |
