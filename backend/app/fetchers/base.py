"""
Base types shared by all fetchers.

FetchResult is the single return type from every fetcher function.
The agent uses `success`, `skipped`, and `error` to decide what to do next.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class FetchResult:
    """
    Uniform return type from all fetcher functions.

    success=True  → data is populated, ready to ingest into RAG
    success=False, skipped=True → config missing (e.g. no NEWSAPI_KEY); not an error
    success=False, skipped=False → real error; agent will backtrack
    """

    success: bool
    data: Any = None                    # list[dict] in most cases
    error: Optional[str] = None         # error message if not success
    skipped: bool = False               # True if bypassed due to missing config
    source: str = ""                    # human-readable source label

    def __bool__(self) -> bool:
        return self.success
