"""
Qdrant vector store client.

All operations are async using qdrant-client's AsyncQdrantClient.

Collection design:
- Single collection for all tickers (Month 1 simplicity)
- Each point has a `ticker` payload field — used as a filter on retrieval
- Vectors are L2-normalised cosine-similarity embeddings
"""

import logging
import uuid
from typing import Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import settings
from app.rag.chunker import Chunk

logger = logging.getLogger(__name__)

# Lazy singleton
_client: Optional[AsyncQdrantClient] = None


def get_qdrant_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        _client = AsyncQdrantClient(url=settings.qdrant_url, timeout=30)
    return _client


async def create_collection_if_not_exists(vector_size: int = 384) -> None:
    """
    Idempotent collection setup.
    Called at app startup — safe to call multiple times.
    """
    client = get_qdrant_client()
    try:
        collections = await client.get_collections()
        existing = {c.name for c in collections.collections}

        if settings.qdrant_collection not in existing:
            await client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d)",
                settings.qdrant_collection,
                vector_size,
            )
        else:
            logger.debug("Qdrant collection '%s' already exists", settings.qdrant_collection)
    except Exception as exc:
        logger.warning("Qdrant collection check failed: %s", exc)
        raise


async def upsert_chunks(
    ticker: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    """
    Upsert chunk+embedding pairs into Qdrant.

    Each point gets a random UUID — we don't deduplicate at this level
    (Month 1 simplicity: re-running a ticker just adds more points).
    """
    if not chunks:
        return

    client = get_qdrant_client()
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "ticker": ticker,
                "text": chunk.text,
                **chunk.metadata,
            },
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    await client.upsert(
        collection_name=settings.qdrant_collection,
        points=points,
        wait=True,
    )
    logger.info("Upserted %d points for ticker=%s", len(points), ticker)


async def dense_search(
    ticker: str,
    query_embedding: list[float],
    top_k: int = 10,
) -> list[dict]:
    """
    Cosine similarity search filtered to a specific ticker.

    Returns list of dicts with keys: text, score, metadata.
    """
    client = get_qdrant_client()
    results = await client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_embedding,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="ticker",
                    match=MatchValue(value=ticker),
                )
            ]
        ),
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "text": r.payload.get("text", ""),
            "score": r.score,
            "metadata": {k: v for k, v in r.payload.items() if k != "text"},
        }
        for r in results
    ]
