"""
BM25 sparse retriever — in-memory, built at query time from the ticker's docs.

Uses rank-bm25's BM25Okapi implementation.
The index is rebuilt per-query call (fast enough for ~100–1000 chunks).
For larger corpora this would need caching, but it's fine for Month 1.
"""

import re
from typing import Optional

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """
    Thin wrapper around BM25Okapi for a fixed document corpus.

    Usage:
        retriever = BM25Retriever.build(["doc1 text ...", "doc2 text ..."])
        results = retriever.search("revenue growth", top_k=10)
    """

    def __init__(self, docs: list[str]) -> None:
        self._docs = docs
        tokenized = [_tokenize(doc) for doc in docs]
        self._bm25 = BM25Okapi(tokenized)

    @classmethod
    def build(cls, docs: list[str]) -> "BM25Retriever":
        """Factory — builds BM25 index over the given documents."""
        return cls(docs)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """
        Return top-k (doc_index, bm25_score) pairs sorted by score descending.
        Filters out documents with zero score.
        """
        if not self._docs:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, score) for idx, score in ranked[:top_k] if score > 0.0]

    @property
    def docs(self) -> list[str]:
        return self._docs
