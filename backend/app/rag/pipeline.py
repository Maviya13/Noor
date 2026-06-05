"""
RAGPipeline — top-level interface used by the ReAct agent.

Responsibilities:
  ingest(ticker, documents) → chunk → embed → upsert to Qdrant
  query(ticker, question)   → hybrid retrieval → top-k chunks

A per-instance doc cache (`_doc_cache`) stores ingested text for BM25.
In production this would live in Redis or Postgres; for Month 1 it's in-memory.
"""

import logging

from app.rag.chunker import Chunk, chunk_text
from app.rag.embedder import embed_texts
from app.rag.retriever import retrieve
from app.rag.vector_store import upsert_chunks

logger = logging.getLogger(__name__)

# Chunk size for RAG ingestion — 512 chars with 64-char overlap
_CHUNK_SIZE = 512
_OVERLAP = 64


class RAGPipeline:
    def __init__(self) -> None:
        # in-memory corpus per ticker for BM25 at query time
        self._doc_cache: dict[str, list[str]] = {}

    async def ingest(self, ticker: str, documents: list[dict]) -> int:
        """
        Process a list of document dicts and upsert chunks into Qdrant.

        Each dict must have a 'text' or 'content' key.
        Optional keys: 'source', 'date', 'filing_type'.

        Returns the total number of chunks ingested (0 if nothing usable).
        """
        all_chunks: list[Chunk] = []

        for doc in documents:
            text = (doc.get("text") or doc.get("content") or "").strip()
            if not text:
                continue

            metadata = {
                "ticker": ticker,
                "source": doc.get("source", ""),
                "date": str(doc.get("date", "")),
                "filing_type": doc.get("filing_type", ""),
                "url": doc.get("url", ""),
            }
            chunks = chunk_text(text, chunk_size=_CHUNK_SIZE, overlap=_OVERLAP, metadata=metadata)
            all_chunks.extend(chunks)

        if not all_chunks:
            logger.warning("RAG ingest: no usable text in documents for ticker=%s", ticker)
            return 0

        texts = [c.text for c in all_chunks]
        embeddings = await embed_texts(texts)
        await upsert_chunks(ticker, all_chunks, embeddings)

        # Update BM25 cache
        if ticker not in self._doc_cache:
            self._doc_cache[ticker] = []
        self._doc_cache[ticker].extend(texts)

        logger.info("RAG ingest: %d chunks for ticker=%s", len(all_chunks), ticker)
        return len(all_chunks)

    async def query(self, ticker: str, question: str, top_k: int = 15) -> list[dict]:
        """
        Hybrid retrieval for `question` against all ingested docs for `ticker`.

        Returns list of {text, score, metadata} dicts, best-first.
        """
        all_docs = self._doc_cache.get(ticker, [])
        return await retrieve(ticker, question, all_docs, top_k=top_k)


# Singleton — shared across the FastAPI app and Celery worker process
rag_pipeline = RAGPipeline()
