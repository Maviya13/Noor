"""
Embedding module — wraps sentence-transformers for dense vector generation.

The model is loaded once at first call (lazy singleton) so startup is fast
and subsequent calls pay no loading cost.

Default model: all-MiniLM-L6-v2 (~90 MB, 384-dim, very fast on CPU)
"""

import asyncio
import logging
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

# Module-level singleton — thread-safe for reads after first load
_model = None


def _load_model():
    """Load sentence-transformers model (blocking — call from thread)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", settings.embedding_model)
        _model = SentenceTransformer(settings.embedding_model)
        logger.info(
            "Embedding model loaded. Dimension: %d",
            _model.get_sentence_embedding_dimension(),
        )
    return _model


def get_model():
    """Return the loaded model, loading it synchronously if needed."""
    return _load_model()


def get_embedding_dim() -> int:
    """Return the vector dimension for the configured model."""
    return get_model().get_sentence_embedding_dimension()


def _embed_sync(texts: list[str]) -> list[list[float]]:
    """Synchronous embedding — runs in a thread pool."""
    model = get_model()
    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        batch_size=32,
        normalize_embeddings=True,   # cosine similarity works best with L2-normalised vectors
    )
    return embeddings.tolist()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts asynchronously.
    Offloads CPU-bound computation to a thread pool executor.
    """
    if not texts:
        return []
    return await asyncio.to_thread(_embed_sync, texts)
