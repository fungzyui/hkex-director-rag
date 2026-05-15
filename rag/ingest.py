from __future__ import annotations

import time

from .config import settings
from .retrievers.bm25 import BM25Index
from .retrievers.dense import DenseIndex
from .store import load_dataframe, write_dataframe


def build_all(limit: int | None = None) -> dict:
    t0 = time.perf_counter()
    print(f"Loading {settings.excel_path.name} ...")
    df = load_dataframe()
    if limit:
        df = df.head(limit).copy()
        df["doc_id"] = range(len(df))
    print(f"  loaded {len(df):,} rows")

    print(f"Writing DuckDB at {settings.db_path} ...")
    write_dataframe(df)

    passages = df["passage"].tolist()
    doc_ids = df["doc_id"].tolist()

    print(f"Building BM25 over {len(passages):,} passages ...")
    bm25 = BM25Index.build(passages, doc_ids)
    bm25.save()

    print(f"Building dense FAISS index with {settings.embedding_model} ...")
    dense = DenseIndex.build(passages, doc_ids)
    dense.save()

    df[["doc_id", "passage"]].to_parquet(settings.passages_path)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:0.1f}s.")
    return {
        "rows": len(df),
        "db_path": str(settings.db_path),
        "bm25_path": str(settings.bm25_path),
        "faiss_path": str(settings.faiss_path),
        "elapsed_seconds": elapsed,
    }
