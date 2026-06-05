"""
Unit tests for the three fetchers.

All HTTP calls and file I/O are mocked — no network or SEC download required.
"""

import pytest

from app.fetchers.base import FetchResult


# ── SEC Fetcher ───────────────────────────────────────────────────────────────

class TestSecFetcher:
    @pytest.mark.asyncio
    async def test_fetch_10k_returns_fetch_result_type(self, mocker):
        """fetch_10k always returns a FetchResult even on failure."""
        mocker.patch(
            "app.fetchers.sec_fetcher._fetch_sync",
            return_value=FetchResult(success=False, error="EDGAR unavailable"),
        )
        from app.fetchers.sec_fetcher import fetch_10k
        result = await fetch_10k("AAPL")
        assert isinstance(result, FetchResult)
        assert result.success is False

    @pytest.mark.asyncio
    async def test_fetch_10k_success_has_data(self, mocker):
        """Successful 10-K fetch returns a list of filing dicts."""
        mock_data = [
            {"filing_type": "10-K", "ticker": "AAPL", "date": "2024", "text": "Revenue grew..."},
        ]
        mocker.patch(
            "app.fetchers.sec_fetcher._fetch_sync",
            return_value=FetchResult(success=True, data=mock_data, source="SEC EDGAR"),
        )
        from app.fetchers.sec_fetcher import fetch_10k
        result = await fetch_10k("AAPL")
        assert result.success is True
        assert len(result.data) == 1
        assert result.data[0]["filing_type"] == "10-K"


# ── News Fetcher ──────────────────────────────────────────────────────────────

class TestNewsFetcher:
    @pytest.mark.asyncio
    async def test_skips_gracefully_without_api_key(self, mocker):
        """Returns skipped=True when NEWSAPI_KEY is not configured."""
        mocker.patch("app.fetchers.news_fetcher.settings.newsapi_key", None)
        from app.fetchers.news_fetcher import fetch_news
        result = await fetch_news("AAPL")
        assert result.success is False
        assert result.skipped is True

    @pytest.mark.asyncio
    async def test_news_sentiment_scoring(self):
        """Keyword sentiment scorer returns expected labels."""
        from app.fetchers.news_fetcher import _score_sentiment
        assert _score_sentiment("Apple stock surges on record earnings beat") == "positive"
        assert _score_sentiment("Company misses earnings, stock drops sharply") == "negative"
        assert _score_sentiment("Apple releases new product line") == "neutral"

    @pytest.mark.asyncio
    async def test_fetch_news_success(self, mocker):
        """Successful NewsAPI response is parsed into article list."""
        mocker.patch("app.fetchers.news_fetcher.settings.newsapi_key", "test-key")
        mock_response = {
            "articles": [
                {
                    "title": "Apple beats earnings",
                    "description": "Record quarter",
                    "url": "https://example.com",
                    "publishedAt": "2024-01-01",
                    "source": {"name": "Bloomberg"},
                }
            ]
        }
        import httpx
        mocker.patch(
            "httpx.AsyncClient.get",
            return_value=httpx.Response(200, json=mock_response),
        )
        from app.fetchers.news_fetcher import fetch_news
        result = await fetch_news("AAPL")
        assert result.success is True
        assert len(result.data) == 1
        assert result.data[0]["source"] == "Bloomberg"


# ── Earnings Fetcher ──────────────────────────────────────────────────────────

class TestEarningsFetcher:
    @pytest.mark.asyncio
    async def test_returns_failure_on_http_error(self, mocker):
        """Returns FetchResult(success=False) when sites return non-200."""
        import httpx
        mocker.patch(
            "httpx.AsyncClient.get",
            return_value=httpx.Response(403),
        )
        from app.fetchers.earnings_fetcher import fetch_earnings_transcript
        result = await fetch_earnings_transcript("AAPL")
        assert result.success is False
        assert result.skipped is False  # Not skipped — a real failure

    @pytest.mark.asyncio
    async def test_returns_failure_gracefully_without_raising(self, mocker):
        """fetch_earnings_transcript never raises — always returns FetchResult."""
        mocker.patch(
            "httpx.AsyncClient.get",
            side_effect=Exception("Connection refused"),
        )
        from app.fetchers.earnings_fetcher import fetch_earnings_transcript
        result = await fetch_earnings_transcript("AAPL")
        assert isinstance(result, FetchResult)
        assert result.success is False
