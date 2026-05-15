from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import settings
from .retrievers.hybrid import HybridIndex
from .router import RouterTrace, run_router


@dataclass
class RAGAnswer:
    question: str
    answer: str
    trace: RouterTrace
    cited_doc_ids: list[int] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key
        self.model = model or settings.llm_model
        self._hybrid: HybridIndex | None = None

    @property
    def hybrid(self) -> HybridIndex:
        if self._hybrid is None:
            self._hybrid = HybridIndex.load()
        return self._hybrid

    def ask(self, question: str) -> RAGAnswer:
        trace = run_router(
            question,
            hybrid=self.hybrid,
            api_key=self.api_key,
            model=self.model,
        )
        return RAGAnswer(
            question=question,
            answer=trace.final_text,
            trace=trace,
            cited_doc_ids=trace.cited_doc_ids,
        )


def answer_question(question: str, api_key: str | None = None) -> RAGAnswer:
    return RAGPipeline(api_key=api_key).ask(question)
