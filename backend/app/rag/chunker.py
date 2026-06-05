"""
Text chunker — splits long documents into overlapping fixed-size chunks.

Strategy: character-based sliding window with overlap.
This is simple, predictable, and works well for financial documents
where sentence boundaries are less important than context windows.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """
    Split `text` into overlapping chunks of `chunk_size` characters.

    Parameters
    ----------
    text:       Input text to chunk
    chunk_size: Target characters per chunk (default 512)
    overlap:    Overlap between consecutive chunks (default 64)
    metadata:   Dict of metadata to attach to every chunk
                (e.g. {'ticker': 'AAPL', 'source': 'SEC 10-K', 'date': '2024-01-01'})

    Returns
    -------
    List of Chunk objects. Empty input → empty list.
    """
    metadata = metadata or {}
    text = text.strip()

    if not text:
        return []

    if len(text) <= chunk_size:
        return [Chunk(text=text, metadata={**metadata, "chunk_index": 0})]

    chunks: list[Chunk] = []
    start = 0
    step = chunk_size - overlap  # how far to advance each iteration

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text_str = text[start:end].strip()

        if chunk_text_str:
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    metadata={**metadata, "chunk_index": len(chunks)},
                )
            )

        if end == len(text):
            break
        start += step

    return chunks
