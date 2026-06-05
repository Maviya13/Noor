"""
SEC EDGAR fetcher — downloads 10-K and 10-Q filings via sec-edgar-downloader.

Uses asyncio.to_thread to keep the blocking I/O off the event loop.
Returns up to 50k chars of extracted text per filing.
"""

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.fetchers.base import FetchResult

logger = logging.getLogger(__name__)

# Maximum characters to extract per filing (avoid overwhelming the LLM context)
MAX_CHARS_PER_FILING = 50_000


def _parse_edgar_user_agent(user_agent: str) -> tuple[str, str]:
    """
    Split "Company Name email@example.com" into (company_name, email).
    Fallback to sensible defaults if malformed.
    """
    parts = user_agent.strip().rsplit(" ", 1)
    if len(parts) == 2 and "@" in parts[1]:
        return parts[0], parts[1]
    return "Noor Research", "noor@example.com"


def _extract_text(filing_dir: Path) -> str:
    """
    Extract human-readable text from the largest HTML/TXT file in a filing dir.
    Strips HTML tags using BeautifulSoup.
    """
    candidates: list[Path] = []
    for pattern in ("**/*.htm", "**/*.html", "**/*.txt"):
        candidates.extend(filing_dir.glob(pattern))

    if not candidates:
        return ""

    # Prefer the largest file — typically the primary filing document
    main_file = max(candidates, key=lambda f: f.stat().st_size)

    try:
        from bs4 import BeautifulSoup

        with open(main_file, "r", encoding="utf-8", errors="ignore") as fh:
            # Read 3× the limit to have enough content after stripping
            raw = fh.read(MAX_CHARS_PER_FILING * 3)

        soup = BeautifulSoup(raw, "lxml")

        # Remove script/style noise
        for tag in soup(["script", "style", "head"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        return text[:MAX_CHARS_PER_FILING]

    except Exception as exc:
        logger.warning("Failed to parse %s: %s", main_file, exc)
        return ""


def _fetch_sync(ticker: str, filing_type: str, count: int) -> FetchResult:
    """
    Synchronous worker — runs in a thread pool via asyncio.to_thread.
    Downloads filings to a temp directory and extracts text.
    """
    from sec_edgar_downloader import Downloader

    company_name, email = _parse_edgar_user_agent(settings.edgar_user_agent)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            dl = Downloader(
                company_name=company_name,
                email_address=email,
                save_path=tmpdir,
            )
            dl.get(filing_type, ticker, limit=count)

            base = Path(tmpdir) / "sec-edgar-filings" / ticker / filing_type
            if not base.exists():
                return FetchResult(
                    success=False,
                    error=f"No {filing_type} filings found for {ticker} on EDGAR",
                )

            filings: list[dict] = []
            for filing_dir in sorted(base.iterdir()):
                if not filing_dir.is_dir():
                    continue
                text = _extract_text(filing_dir)
                if not text:
                    continue
                filings.append(
                    {
                        "filing_type": filing_type,
                        "ticker": ticker,
                        "date": filing_dir.name,  # dir name is the accession number/date
                        "text": text,
                        "source": f"SEC EDGAR {filing_type} — {ticker}",
                    }
                )

            if not filings:
                return FetchResult(
                    success=False,
                    error=f"Downloaded {filing_type} for {ticker} but could not extract text",
                )

            logger.info("SEC: fetched %d %s filings for %s", len(filings), filing_type, ticker)
            return FetchResult(success=True, data=filings, source="SEC EDGAR")

    except Exception as exc:
        logger.exception("SEC fetcher error for %s %s: %s", ticker, filing_type, exc)
        return FetchResult(success=False, error=str(exc))


async def fetch_10k(ticker: str, count: int = 3) -> FetchResult:
    """Fetch last `count` 10-K annual reports for `ticker`."""
    return await asyncio.to_thread(_fetch_sync, ticker, "10-K", count)


async def fetch_10q(ticker: str, count: int = 4) -> FetchResult:
    """Fetch last `count` 10-Q quarterly reports for `ticker`."""
    return await asyncio.to_thread(_fetch_sync, ticker, "10-Q", count)
