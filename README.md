# HKEX Director RAG

A hybrid retrieval-augmented generation system over the **HKEX director list** —
73,305 director-appointment records covering ~3,569 Hong Kong-listed companies
and ~43,529 unique directors.

Pure vector RAG performs poorly on structured tabular data: most useful questions
("who are the directors of stock code 700?", "how many INEDs per industry?",
"which Healthcare directors resigned in 2024?") are filters or aggregates, not
semantic matches. This project instead combines three retrievers and lets an LLM
choose between them.

## Architecture

```
                 ┌────────────────────────────────────────┐
                 │     Streamlit UI  (Ask / Browse / Stats)│
                 └────────────────────┬───────────────────┘
                                      │
                                      ▼
            ┌────────────────────────────────────────────────────┐
            │     LLM Router (OpenAI-compatible tool calling)    │
            │           default: openai/gpt-oss-120b:free        │
            │                  via OpenRouter API                │
            └──────┬───────────────────┬───────────────────┬─────┘
                   │                   │                   │
        sql_query  │     hybrid_search │       fetch_rows  │
                   ▼                   ▼                   ▼
         ┌──────────────────┐  ┌───────────────┐  ┌────────────────┐
         │   DuckDB         │  │   BM25        │  │   DuckDB       │
         │  (indexed)       │  │  (rank_bm25)  │  │  by doc_id     │
         └──────────────────┘  └───────┬───────┘  └────────────────┘
                                       │ RRF fusion
                                       ▼
                              ┌────────────────┐
                              │  FAISS dense   │
                              │ multilingual-  │
                              │  e5-small      │
                              └────────────────┘
```

- **SQL retriever** — Claude/GPT writes a DuckDB `SELECT`/`WITH` query; a regex
  guard rejects anything destructive, single-statement only, 500-row cap.
- **BM25 retriever** — `rank_bm25` over a custom EN+CJK tokenizer so Chinese
  names (`范明`, `李嘉誠`) match character-by-character.
- **Dense retriever** — `intfloat/multilingual-e5-small` embeddings (384-d) in
  a FAISS `IndexFlatIP`, with the expected `passage:` / `query:` prefixes.
- **Hybrid** — BM25 and dense top-30 are fused with reciprocal rank fusion.
- **Router** — the LLM picks `sql_query`, `hybrid_search`, or `fetch_rows`
  through OpenAI-compatible function calling; the loop runs up to 6 turns.

## Quickstart

```bash
git clone https://github.com/fungzyui/hkex-director-rag.git
cd hkex-director-rag

pip install -r requirements.txt

# Build the indices (one-time, ~6 min on CPU).
# Produces data/{directors.duckdb, bm25.pkl, faiss.index, passages.parquet}.
python build_index.py

# Get a key at https://openrouter.ai/keys
export OPENROUTER_API_KEY=sk-or-v1-...

streamlit run app.py
```

Open <http://localhost:8501>.

## Usage

### Streamlit tabs

- **💬 Ask** — chat with the RAG. The retrieval trace (which tools were called,
  what SQL was generated, which `doc_id`s matched) is expandable underneath
  every answer.
- **🔎 Browse** — direct filter on the directors table (stock code, company
  contains, director contains, status, capacity, currently-serving).
- **📊 Stats** — totals, distribution by capacity / industry / listing status.

### Programmatic

```python
from rag import RAGPipeline

pipe = RAGPipeline(api_key="sk-or-v1-...")
result = pipe.ask("Which Healthcare directors were appointed in 2025?")

print(result.answer)         # natural-language answer with doc_id citations
print(result.cited_doc_ids)  # rows the answer drew from
print(result.trace.tool_calls)  # which retrievers ran, with inputs + metadata
```

## Schema

The DuckDB `directors` table:

| column            | type    | notes |
|-------------------|---------|-------|
| `doc_id`          | INTEGER | unique row id, used as citation |
| `stock_code`      | INTEGER | HKEX stock code |
| `company_en`      | VARCHAR | English company name |
| `company_cn`      | VARCHAR | Chinese company name |
| `industry`        | VARCHAR | 12 GICS-ish sectors (nullable) |
| `listing_status`  | VARCHAR | `Current` or `Delisted` |
| `director_en`     | VARCHAR | English name (surname uppercased) |
| `director_cn`     | VARCHAR | Chinese name |
| `capacity`        | VARCHAR | ED / NED / INED / INED – A/F / Alternate / Chief Executive |
| `position`        | VARCHAR | Chairman, CEO, etc. (often NULL) |
| `appointment_date`| DATE    | |
| `resignation_date`| DATE    | NULL ⇒ currently serving |

## Configuration

Environment variables (see `.env.example`):

| variable               | default                              | purpose |
|------------------------|--------------------------------------|---------|
| `OPENROUTER_API_KEY`   | —                                    | required to use the chat tab |
| `RAG_LLM_MODEL`        | `openai/gpt-oss-120b:free`           | any OpenRouter model slug |
| `OPENROUTER_BASE_URL`  | `https://openrouter.ai/api/v1`       | swap to OpenAI/Groq/etc. |
| `RAG_EMBEDDING_MODEL`  | `intfloat/multilingual-e5-small`     | any sentence-transformers model |
| `OPENROUTER_APP_TITLE` | `HKEX Director RAG`                  | shown on the OpenRouter dashboard |
| `OPENROUTER_REFERER`   | (placeholder URL)                    | shown on the OpenRouter dashboard |

## Repo layout

```
app.py                 Streamlit UI (Ask / Browse / Stats tabs)
build_index.py         One-shot CLI that builds DuckDB + BM25 + FAISS
Director_List.xlsx     Source dataset (HKEX director list)
requirements.txt
rag/
  config.py            Paths, model names, env-var glue
  store.py             DuckDB schema, ingestion, passage rendering
  ingest.py            Build-all entry point
  pipeline.py          High-level RAGPipeline.ask()
  router.py            OpenAI-compatible tool-calling loop
  retrievers/
    sql.py             Safe DuckDB query executor
    bm25.py            BM25 over EN+CJK tokens
    dense.py           FAISS + sentence-transformers
    hybrid.py          Reciprocal rank fusion
data/                  (gitignored) generated indices
```

## Design notes

- **Why hybrid, not pure vector?** Embedding similarity is poor for exact
  filters (`stock_code = 700`), aggregates (`COUNT(*) GROUP BY industry`), and
  exact-name disambiguation. SQL handles those at zero token cost. Hybrid
  retrieval picks up everything that doesn't fit a clean filter.
- **Why DuckDB?** Single-file, no server, columnar, fast `GROUP BY` over 73K
  rows, and the LLM can write idiomatic SQL against it.
- **Why a multilingual embedding model?** Half the dataset is Chinese
  (`director_cn`, `company_cn`). `multilingual-e5-small` handles both EN and CN
  in a single 384-d space.
- **Why reciprocal rank fusion?** Robust to score-scale differences between
  BM25 (raw scores) and cosine similarity (`[0,1]`), and no tuning needed.
- **Why OpenRouter?** Lets you swap between OpenAI, Anthropic-via-proxy,
  Mistral, Llama, gpt-oss, etc. without code changes. Default is the free
  `openai/gpt-oss-120b:free` tier; flip `RAG_LLM_MODEL` for paid models.

## Caveats

- The free-tier OpenRouter model is rate-limited (~20 req/min, ~200/day per
  key) and slower than paid models — expect 10–30 s per chat turn.
- The router does up to 6 LLM turns per question. If the model produces
  malformed JSON arguments, the router strips trailing commas before retry.
- The bundled `Director_List.xlsx` is public HKEX regulatory information; no
  proprietary or personal data is included beyond what HKEX publishes.

## License

MIT — see [LICENSE](LICENSE).
