#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from rag.ingest import build_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the DuckDB + BM25 + FAISS indices for the Director_List RAG."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only ingest the first N rows (smoke test).",
    )
    args = parser.parse_args()
    stats = build_all(limit=args.limit)
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
