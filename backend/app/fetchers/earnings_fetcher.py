"""
Earnings transcript fetcher.

Attempts Seeking Alpha first, falls back to Motley Fool.

Policy (per spec):
- No robots.txt workarounds
- Single standard User-Agent header
- Return FetchResult(success=False) immediately on any block/error
- Agent backtracks and generates report without earnings data

Both sites aggressively block scrapers — this is a best-effort fetch.
"""

import logging

import httpx
from bs4 import BeautifulSoup

from app.fetchers.base import FetchResult

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}
_TIMEOUT = 15.0
_MAX_CONTENT_CHARS = 40_000


async def fetch_earnings_transcript(ticker: str) -> FetchResult:
    """
    Try Seeking Alpha → Motley Fool.
    Returns FetchResult(success=False) on any failure — agent will backtrack.
    """
    result = await _try_seeking_alpha(ticker)
    if result.success:
        return result

    logger.info("Seeking Alpha failed for %s (%s), trying Motley Fool", ticker, result.error)
    return await _try_motley_fool(ticker)


async def _try_seeking_alpha(ticker: str) -> FetchResult:
    """Attempt to scrape the most recent earnings transcript from Seeking Alpha."""
    listing_url = f"https://seekingalpha.com/symbol/{ticker.upper()}/earnings/transcripts"

    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT, follow_redirects=True, headers=_HEADERS
        ) as client:
            resp = await client.get(listing_url)

        if resp.status_code != 200:
            return FetchResult(
                success=False,
                error=f"Seeking Alpha listing returned HTTP {resp.status_code}",
            )

        soup = BeautifulSoup(resp.text, "lxml")

        # Find transcript links — they follow /article/XXXXXXX-... pattern
        transcript_links = [
            a["href"]
            for a in soup.find_all("a", href=True)
            if "/article/" in a["href"] and "transcript" in a["href"].lower()
        ]

        if not transcript_links:
            return FetchResult(
                success=False,
                error="No transcript links found on Seeking Alpha listing page",
            )

        # Fetch the first (most recent) transcript
        href = transcript_links[0]
        transcript_url = href if href.startswith("http") else f"https://seekingalpha.com{href}"

        async with httpx.AsyncClient(
            timeout=_TIMEOUT, follow_redirects=True, headers=_HEADERS
        ) as client:
            resp = await client.get(transcript_url)

        if resp.status_code != 200:
            return FetchResult(
                success=False,
                error=f"Seeking Alpha transcript returned HTTP {resp.status_code}",
            )

        soup = BeautifulSoup(resp.text, "lxml")
        article = (
            soup.find("div", {"data-test-id": "article-content"})
            or soup.find("div", class_=lambda c: c and "article" in c.lower())
            or soup.find("article")
        )

        if not article:
            return FetchResult(
                success=False,
                error="Could not locate transcript body on Seeking Alpha page",
            )

        content = article.get_text(separator="\n", strip=True)[:_MAX_CONTENT_CHARS]
        if len(content) < 500:
            return FetchResult(
                success=False,
                error="Transcript content too short — likely a paywall or bot block",
            )

        logger.info("Earnings: fetched transcript from Seeking Alpha for %s", ticker)
        return FetchResult(
            success=True,
            data={
                "ticker": ticker,
                "content": content,
                "text": content,        # alias for RAG ingestion
                "source": "Seeking Alpha",
                "url": transcript_url,
                "date": "",
            },
            source="Seeking Alpha",
        )

    except Exception as exc:
        logger.info("Seeking Alpha exception for %s: %s", ticker, exc)
        return FetchResult(success=False, error=str(exc))


async def _try_motley_fool(ticker: str) -> FetchResult:
    """Attempt to scrape the most recent earnings transcript from Motley Fool."""
    listing_url = (
        f"https://www.fool.com/earnings-call-transcripts/?tickerSymbol={ticker.upper()}"
    )

    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT, follow_redirects=True, headers=_HEADERS
        ) as client:
            resp = await client.get(listing_url)

        if resp.status_code != 200:
            return FetchResult(
                success=False,
                error=f"Motley Fool listing returned HTTP {resp.status_code}",
            )

        soup = BeautifulSoup(resp.text, "lxml")
        transcript_links = [
            a["href"]
            for a in soup.find_all("a", href=True)
            if "earnings-call-transcript" in a.get("href", "")
        ]

        if not transcript_links:
            return FetchResult(
                success=False,
                error="No transcript links found on Motley Fool listing page",
            )

        href = transcript_links[0]
        transcript_url = href if href.startswith("http") else f"https://www.fool.com{href}"

        async with httpx.AsyncClient(
            timeout=_TIMEOUT, follow_redirects=True, headers=_HEADERS
        ) as client:
            resp = await client.get(transcript_url)

        if resp.status_code != 200:
            return FetchResult(
                success=False,
                error=f"Motley Fool transcript returned HTTP {resp.status_code}",
            )

        soup = BeautifulSoup(resp.text, "lxml")
        article = soup.find("article") or soup.find(
            "div", class_=lambda c: c and "article" in c.lower()
        )

        if not article:
            return FetchResult(
                success=False,
                error="Could not locate transcript body on Motley Fool page",
            )

        content = article.get_text(separator="\n", strip=True)[:_MAX_CONTENT_CHARS]
        if len(content) < 500:
            return FetchResult(
                success=False,
                error="Transcript too short — likely blocked or paywalled",
            )

        logger.info("Earnings: fetched transcript from Motley Fool for %s", ticker)
        return FetchResult(
            success=True,
            data={
                "ticker": ticker,
                "content": content,
                "text": content,
                "source": "Motley Fool",
                "url": transcript_url,
                "date": "",
            },
            source="Motley Fool",
        )

    except Exception as exc:
        logger.info("Motley Fool exception for %s: %s", ticker, exc)
        return FetchResult(success=False, error=str(exc))
