from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple

from ..config import settings
from .bm25 import BM25Index
from .dense import DenseIndex


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    k: int = 60,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridIndex:
    def __init__(self, bm25: BM25Index, dense: DenseIndex):
        self.bm25 = bm25
        self.dense = dense

    @classmethod
    def load(cls) -> "HybridIndex":
        return cls(bm25=BM25Index.load(), dense=DenseIndex.load())

    def search(
        self,
        query: str,
        k: int | None = None,
    ) -> List[Tuple[int, float]]:
        k_final = k or settings.top_k_final
        bm25_hits = self.bm25.search(query, k=settings.top_k_bm25)
        dense_hits = self.dense.search(query, k=settings.top_k_dense)
        fused = reciprocal_rank_fusion([bm25_hits, dense_hits])
        return fused[:k_final]
