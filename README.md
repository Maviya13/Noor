# Noor — ML-Powered Investment Research Platform

A local-first investment research platform. Enter a stock ticker, get a structured AI report synthesised from SEC filings, news, and earnings transcripts via a hand-rolled ReAct agent and hybrid RAG pipeline.

---

## Prerequisites

- Docker + Docker Compose
- Python 3.11+, [uv](https://github.com/astral-sh/uv) (`pip install uv`)
- Node.js 18+, [pnpm](https://pnpm.io) (`npm install -g pnpm`)
- A Google AI API key → https://aistudio.google.com/app/apikey (free tier: 1500 req/day)
- A NewsAPI key → https://newsapi.org/register (free tier: 100 req/day, optional)

---

## Setup — Under 10 Commands

```bash
# 1. Clone and enter the repo
cd noor

# 2. Copy env file and fill in your keys
cp .env.example .env
# Edit .env: set GOOGLE_API_KEY, NEWSAPI_KEY, EDGAR_USER_AGENT

# 3. Start infrastructure (PostgreSQL, Redis, Qdrant)
docker compose up -d

# 4. Install Python dependencies
cd backend && uv sync

# 5. Run database migrations
uv run alembic upgrade head

# 6. Start Celery worker (in a separate terminal)
uv run celery -A workers.celery_app worker -Q research --loglevel=info

# 7. Start the FastAPI backend (in a separate terminal)
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 8. Install frontend dependencies
cd ../frontend && pnpm install

# 9. Start the Next.js frontend
pnpm dev
```

Open http://localhost:3000, enter a ticker (e.g. `AAPL`), and wait ~60s for your report.

---

## Architecture

```
Browser → Next.js (3000) → FastAPI (8000) → Celery Worker
                                                   │
                                          NoorAgent (ReAct loop)
                                          ┌────────┴────────┐
                                       Fetchers           RAG
                                       SEC / News      Qdrant + BM25
                                       Earnings
                                          └────────┬────────┘
                                               litellm
                                          (gemini-2.5-flash)
```

### Services (docker-compose)
| Service    | Port  | Purpose                        |
|------------|-------|--------------------------------|
| PostgreSQL | 5432  | Report job state & results     |
| Redis      | 6379  | Celery broker + result backend |
| Qdrant     | 6333  | Vector store for RAG           |

---

## API Reference

### Submit a research request
```http
POST /api/research/{ticker}
Rate limit: 5 requests/IP/hour
```
```json
{ "job_id": "uuid", "ticker": "AAPL", "status": "pending" }
```

### Poll for results
```http
GET /api/research/{ticker}/status
```
Returns `pending | running | completed | failed`. When `completed`, includes full `report` object.

### Health check
```http
GET /health
```
Checks PostgreSQL, Redis, and Qdrant connectivity.

---

## Environment Variables

See [`.env.example`](.env.example) for the full list with descriptions.

Key variables:
| Variable               | Required | Default                     |
|------------------------|----------|-----------------------------|
| `GOOGLE_API_KEY`       | ✅        | —                           |
| `EDGAR_USER_AGENT`     | ✅        | `Noor Research your@email`  |
| `NEWSAPI_KEY`          | ❌        | (news section skipped)      |
| `LITELLM_MODEL`        | ❌        | `gemini/gemini-2.5-flash`   |
| `LLM_CALL_DELAY_SECONDS` | ❌     | `7`                         |

---

## Report Structure

The generated report contains:
- **Company Overview** — business model, recent performance
- **News Summary** — recent articles with positive/negative/neutral sentiment per item
- **Financial Signals** — revenue trend, debt level, profitability, key metrics
- **Risks** — identified risk factors from filings and news
- **Data Sources** — all sources used with dates

---

## Known Limitations (Month 1)

- **Earnings transcripts**: Seeking Alpha and Motley Fool block scrapers aggressively. If scraping fails, the agent backtracks and produces the report from SEC + news data only.
- **LLM rate limit**: Free Gemini tier is 10 RPM. A 7-second delay is applied between calls. Large reports may take 2–3 minutes.
- **NewsAPI**: Free tier is 100 requests/day and only covers the last 30 days.
- **No auth**: All endpoints are public. Do not expose to the internet without adding authentication.

---

## Running Tests

```bash
cd backend
uv run pytest tests/ -v
```

---

## Project Structure

```
noor/
├── backend/
│   ├── app/
│   │   ├── api/          # FastAPI routes (research, health)
│   │   ├── agent/        # ReAct loop, tools, prompts, synthesizer
│   │   ├── fetchers/     # SEC, news, earnings data fetchers
│   │   ├── rag/          # Chunking, embedding, Qdrant, BM25, hybrid retrieval
│   │   ├── models/       # SQLAlchemy models
│   │   └── core/         # Config, database, Redis
│   ├── workers/          # Celery app + tasks
│   ├── migrations/       # Alembic migrations
│   └── tests/
├── frontend/             # Next.js 14 app
├── docker-compose.yml
├── .env.example
└── README.md
```
