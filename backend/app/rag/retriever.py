"""
Hybrid retriever — merges dense (Qdrant) and sparse (BM25) results
using Reciprocal Rank Fusion (RRF).

RRF formula: score(d) = Σ 1/(k + rank(d))
where k=60 is a smoothing constant (standard in TREC/RAG literature).

Design: dense search on Qdrant for semantic recall +
        BM25 search on in-memory corpus for lexical precision.
Both ranked lists are fused and deduplicated before returning.
"""

import logging

from app.rag.bm25_retriever import BM25Retriever
from app.rag.embedder import embed_texts
from app.rag.vector_store import dense_search

logger = logging.getLogger(__name__)

_RRF_K = 60  # standard RRF smoothing constant


def _reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_hits: list[tuple[int, float]],
    bm25_docs: list[str],
) -> list[dict]:
    """
    Merge two ranked lists with RRF.

    `dense_results`: list of {text, score, metadata} from Qdrant
    `bm25_hits`:    list of (doc_index, bm25_score)
    `bm25_docs`:    the original docs that BM25 was built on

    Returns a deduplicated list sorted by descending RRF score.
    """
    rrf_scores: dict[str, float] = {}
    doc_store: dict[str, dict] = {}  # dedup key → result dict

    # Dense results → rank 0, 1, 2, …
    for rank, result in enumerate(dense_results):
        key = result["text"][:120]  # first 120 chars as dedup key
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
        doc_store.setdefault(key, result)

    # BM25 results
    for rank, (idx, _score) in enumerate(bm25_hits):
        if idx >= len(bm25_docs):
            continue
        text = bm25_docs[idx]
        key = text[:120]
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
        doc_store.setdefault(key, {"text": text, "score": 0.0, "metadata": {}})

    # Sort by descending RRF score
    sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)
    return [doc_store[k] for k in sorted_keys]


async def retrieve(
    ticker: str,
    query: str,
    all_docs: list[str],
    top_k: int = 15,
) -> list[dict]:
    """
    Hybrid retrieval for a ticker and query.

    Parameters
    ----------
    ticker:    Stock ticker to filter Qdrant results
    query:     Free-text question or keyword string
    all_docs:  All text chunks available for this ticker (for BM25)
    top_k:     Number of results to return after fusion

    Returns
    -------
    Deduplicated, re-ranked list of {text, score, metadata} dicts.
    """
    # Dense retrieval
    try:
        query_embedding = await embed_texts([query])
        dense_results = await dense_search(ticker, query_embedding[0], top_k=top_k)
    except Exception as exc:
        logger.warning("Dense retrieval failed: %s — falling back to BM25 only", exc)
        dense_results = []

    # Sparse BM25 retrieval
    bm25_hits: list[tuple[int, float]] = []
    if all_docs:
        try:
            bm25 = BM25Retriever.build(all_docs)
            bm25_hits = bm25.search(query, top_k=top_k)
        except Exception as exc:
            logger.warning("BM25 retrieval failed: %s", exc)

    if not dense_results and not bm25_hits:
        logger.warning("Hybrid retrieval returned no results for ticker=%s query=%r", ticker, query)
        return []

    # Fuse
    fused = _reciprocal_rank_fusion(dense_results, bm25_hits, all_docs)
    return fused[:top_k]
