"""
News fetcher — pulls recent articles from NewsAPI.

Graceful degradation: if NEWSAPI_KEY is not set, returns
FetchResult(success=False, skipped=True) so the agent moves on
without failing the job.

Sentiment scoring: lightweight keyword matching — no external model.
"""

import logging
from datetime import datetime, timedelta, timezone

import httpx

from app.core.config import settings
from app.fetchers.base import FetchResult

logger = logging.getLogger(__name__)

NEWSAPI_BASE = "https://newsapi.org/v2/everything"
REQUEST_TIMEOUT = 30.0

# ── Sentiment keyword lists ───────────────────────────────────────────────────
_POSITIVE = frozenset(
    {
        "surge", "soar", "gain", "beat", "beats", "record", "growth", "profit",
        "strong", "rally", "upgrade", "bullish", "exceed", "exceeds", "outperform",
        "buy", "acquisition", "dividend", "expansion", "partnership", "innovation",
        "recovery", "rebound", "breakthrough", "momentum", "upbeat", "optimistic",
    }
)
_NEGATIVE = frozenset(
    {
        "fall", "falls", "drop", "drops", "miss", "misses", "loss", "losses",
        "weak", "cut", "cuts", "downgrade", "bearish", "concern", "risk",
        "decline", "crash", "sell", "layoff", "lawsuit", "fine", "penalty",
        "recall", "investigation", "fraud", "debt", "default", "bankruptcy",
        "warning", "disappointing", "miss", "restructure", "writedown",
    }
)


def _score_sentiment(text: str) -> str:
    """Return 'positive', 'negative', or 'neutral' based on keyword counts."""
    words = set(text.lower().split())
    pos = len(words & _POSITIVE)
    neg = len(words & _NEGATIVE)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


async def fetch_news(
    ticker: str,
    company_name: str = "",
    days: int = 30,
) -> FetchResult:
    """
    Fetch up to 20 recent news articles for `ticker` from NewsAPI.

    Parameters
    ----------
    ticker:       Stock ticker (used in query)
    company_name: Full company name to improve search precision
    days:         Look-back window in days (NewsAPI free tier: max 30)
    """
    if not settings.newsapi_key:
        logger.info("NEWSAPI_KEY not configured — skipping news for %s", ticker)
        return FetchResult(
            success=False,
            skipped=True,
            error="NEWSAPI_KEY not set — news section skipped",
        )

    from_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    query = f'"{ticker}" {company_name}'.strip() if company_name else ticker

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            response = await client.get(
                NEWSAPI_BASE,
                params={
                    "q": query,
                    "from": from_date,
                    "sortBy": "relevancy",
                    "language": "en",
                    "pageSize": 20,
                    "apiKey": settings.newsapi_key,
                },
                headers={"User-Agent": "NoorResearch/1.0"},
            )
            response.raise_for_status()

        payload = response.json()
        articles = payload.get("articles", [])

        results: list[dict] = []
        for article in articles:
            title = article.get("title") or ""
            description = article.get("description") or ""
            combined_text = f"{title} {description}"

            results.append(
                {
                    "title": title,
                    "description": description,
                    "url": article.get("url") or "",
                    "published_at": article.get("publishedAt") or "",
                    "source": (article.get("source") or {}).get("name") or "Unknown",
                    "sentiment": _score_sentiment(combined_text),
                    # Also expose raw text for RAG ingestion
                    "text": combined_text,
                }
            )

        logger.info("News: fetched %d articles for %s", len(results), ticker)
        return FetchResult(success=True, data=results, source="NewsAPI")

    except httpx.HTTPStatusError as exc:
        logger.warning("NewsAPI HTTP error for %s: %s", ticker, exc)
        return FetchResult(success=False, error=f"NewsAPI error: {exc.response.status_code}")
    except Exception as exc:
        logger.exception("News fetcher error for %s: %s", ticker, exc)
        return FetchResult(success=False, error=str(exc))
