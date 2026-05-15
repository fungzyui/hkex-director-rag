from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class Settings:
    excel_path: Path = ROOT / "Director_List.xlsx"
    excel_sheet: str = "Director List"

    db_path: Path = DATA_DIR / "directors.duckdb"
    bm25_path: Path = DATA_DIR / "bm25.pkl"
    faiss_path: Path = DATA_DIR / "faiss.index"
    passages_path: Path = DATA_DIR / "passages.parquet"

    # Multilingual model — directors have both EN and CN names.
    embedding_model: str = os.getenv(
        "RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
    )
    embedding_dim: int = 384
    embed_batch_size: int = 64

    # LLM backend (OpenRouter, OpenAI-compatible API).
    llm_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    )
    llm_model: str = os.getenv("RAG_LLM_MODEL", "openai/gpt-oss-120b:free")
    llm_referer: str = os.getenv(
        "OPENROUTER_REFERER", "https://github.com/local/hkex-director-rag"
    )
    llm_app_title: str = os.getenv("OPENROUTER_APP_TITLE", "HKEX Director RAG")
    router_max_turns: int = 6
    router_max_tokens: int = 4096

    # Retrieval
    top_k_bm25: int = 30
    top_k_dense: int = 30
    top_k_final: int = 25
    sql_row_limit: int = 500


settings = Settings()
DATA_DIR.mkdir(parents=True, exist_ok=True)
