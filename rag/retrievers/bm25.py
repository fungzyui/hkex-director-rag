from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from ..config import settings


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[一-鿿]")


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Index:
    def __init__(self, bm25: BM25Okapi, doc_ids: np.ndarray):
        self.bm25 = bm25
        self.doc_ids = doc_ids

    @classmethod
    def build(cls, passages: list[str], doc_ids: list[int]) -> "BM25Index":
        tokenized = [tokenize(p) for p in passages]
        bm25 = BM25Okapi(tokenized)
        return cls(bm25=bm25, doc_ids=np.asarray(doc_ids, dtype=np.int64))

    def save(self, path: Path | None = None) -> None:
        p = path or settings.bm25_path
        with open(p, "wb") as f:
            pickle.dump({"bm25": self.bm25, "doc_ids": self.doc_ids}, f)

    @classmethod
    def load(cls, path: Path | None = None) -> "BM25Index":
        p = path or settings.bm25_path
        with open(p, "rb") as f:
            obj = pickle.load(f)
        return cls(bm25=obj["bm25"], doc_ids=obj["doc_ids"])

    def search(self, query: str, k: int = 30) -> List[Tuple[int, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        if k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, k)[:k]
            idx = idx[np.argsort(-scores[idx])]
        return [(int(self.doc_ids[i]), float(scores[i])) for i in idx if scores[i] > 0]
