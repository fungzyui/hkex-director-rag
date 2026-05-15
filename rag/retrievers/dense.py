from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import settings


_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def _prefix(text: str, kind: str) -> str:
    # e5-family models expect "passage: " / "query: " prefixes for best quality.
    if "e5" in settings.embedding_model.lower():
        return f"{kind}: {text}"
    return text


def encode(texts: list[str], kind: str = "passage") -> np.ndarray:
    model = get_model()
    prepped = [_prefix(t, kind) for t in texts]
    emb = model.encode(
        prepped,
        batch_size=settings.embed_batch_size,
        show_progress_bar=len(prepped) > 1000,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return emb.astype(np.float32)


class DenseIndex:
    def __init__(self, index: faiss.Index, doc_ids: np.ndarray):
        self.index = index
        self.doc_ids = doc_ids

    @classmethod
    def build(cls, passages: list[str], doc_ids: list[int]) -> "DenseIndex":
        emb = encode(passages, kind="passage")
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(index=index, doc_ids=np.asarray(doc_ids, dtype=np.int64))

    def save(self, path: Path | None = None) -> None:
        p = path or settings.faiss_path
        faiss.write_index(self.index, str(p))
        np.save(p.with_suffix(".docids.npy"), self.doc_ids)

    @classmethod
    def load(cls, path: Path | None = None) -> "DenseIndex":
        p = path or settings.faiss_path
        index = faiss.read_index(str(p))
        doc_ids = np.load(p.with_suffix(".docids.npy"))
        return cls(index=index, doc_ids=doc_ids)

    def search(self, query: str, k: int = 30) -> List[Tuple[int, float]]:
        emb = encode([query], kind="query")
        scores, idx = self.index.search(emb, k)
        out: list[tuple[int, float]] = []
        for i, s in zip(idx[0], scores[0]):
            if i < 0:
                continue
            out.append((int(self.doc_ids[i]), float(s)))
        return out
