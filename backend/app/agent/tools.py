"""
Tool registry for the ReAct agent.

Each Tool wraps an async fetcher or RAG query function.
The agent's REASON step sees tool names and descriptions.
The agent's ACT step calls `tool.fn(**tool_input)`.

All tool functions return FetchResult.
"""

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from app.fetchers.base import FetchResult
from app.fetchers.earnings_fetcher import fetch_earnings_transcript
from app.fetchers.news_fetcher import fetch_news
from app.fetchers.sec_fetcher import fetch_10k, fetch_10q


@dataclass
class Tool:
    """Descriptor for a single agent tool."""
    name: str
    description: str
    fn: Callable[..., Awaitable[FetchResult]]
    input_keys: list[str]   # expected keys in tool_input dict


# ── Tool implementations ──────────────────────────────────────────────────────

async def _sec_tool_fn(ticker: str, **_kwargs: Any) -> FetchResult:
    """
    Fetches both 10-K (annual) and 10-Q (quarterly) from SEC EDGAR.
    Merges into a single combined FetchResult.
    """
    k_result = await fetch_10k(ticker)
    q_result = await fetch_10q(ticker)

    combined: list[dict] = []
    if k_result.success and k_result.data:
        combined.extend(k_result.data)
    if q_result.success and q_result.data:
        combined.extend(q_result.data)

    if not combined:
        error_parts = []
        if k_result.error:
            error_parts.append(f"10-K: {k_result.error}")
        if q_result.error:
            error_parts.append(f"10-Q: {q_result.error}")
        return FetchResult(
            success=False,
            error="; ".join(error_parts) or "No SEC filings found",
        )

    return FetchResult(success=True, data=combined, source="SEC EDGAR")


async def _news_tool_fn(
    ticker: str,
    company_name: str = "",
    **_kwargs: Any,
) -> FetchResult:
    """Wraps fetch_news — passes company_name for better search precision."""
    return await fetch_news(ticker, company_name=company_name)


async def _earnings_tool_fn(ticker: str, **_kwargs: Any) -> FetchResult:
    """
    Fetches earnings transcript, normalises data to a list for consistency
    with the other tools.
    """
    result = await fetch_earnings_transcript(ticker)
    if result.success and isinstance(result.data, dict):
        result.data = [result.data]
    return result


async def _rag_tool_fn(
    ticker: str,
    query: str = "",
    **_kwargs: Any,
) -> FetchResult:
    """
    Query the Qdrant RAG index for specific information.
    Should only be called after other tools have ingested documents.
    """
    from app.rag.pipeline import rag_pipeline

    if not query:
        query = (
            f"{ticker} revenue earnings growth profitability risks debt "
            "financial performance competitive advantage"
        )

    results = await rag_pipeline.query(ticker, query)
    if not results:
        return FetchResult(
            success=False,
            error="RAG index is empty for this ticker — run other tools first",
        )

    return FetchResult(success=True, data=results, source="Qdrant RAG")


# ── Registry ──────────────────────────────────────────────────────────────────

TOOLS: dict[str, Tool] = {
    "sec": Tool(
        name="sec",
        description=(
            "Fetch SEC 10-K (annual) and 10-Q (quarterly) filings from EDGAR. "
            "Best source for financial statements, MD&A, and risk factors. "
            "Always try this first."
        ),
        fn=_sec_tool_fn,
        input_keys=["ticker"],
    ),
    "news": Tool(
        name="news",
        description=(
            "Fetch recent news articles (last 30 days) from NewsAPI. "
            "Includes sentiment scoring per article. "
            "May be skipped if NEWSAPI_KEY is not configured."
        ),
        fn=_news_tool_fn,
        input_keys=["ticker", "company_name"],
    ),
    "earnings": Tool(
        name="earnings",
        description=(
            "Fetch the latest earnings call transcript (Seeking Alpha / Motley Fool). "
            "May fail if scrapers are blocked — agent will backtrack if so."
        ),
        fn=_earnings_tool_fn,
        input_keys=["ticker"],
    ),
    "rag": Tool(
        name="rag",
        description=(
            "Query the RAG knowledge base for specific financial information. "
            "Only useful AFTER other tools have been called (index must be populated). "
            "Use for targeted follow-up questions."
        ),
        fn=_rag_tool_fn,
        input_keys=["ticker", "query"],
    ),
}
