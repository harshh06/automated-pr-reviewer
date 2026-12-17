# 🛡️ PR Sentinel — Automated Multi-Agent Code Reviewer

A fully autonomous GitHub PR reviewer that spins up three specialized AI agents in parallel — Security, Performance, and Code Quality — and posts a structured review directly on your pull request. No manual triggers. No dashboards. Just open a PR and get a review.

> [!TIP]
> **Try it yourself!** You can install the bot on your own public or private repositories right now.
> 👉 **[Install PR Sentinel GitHub App](https://github.com/apps/sentinel-pr-reviewer-bot)** 
---

## How It Works

When a developer opens a PR, GitHub fires a webhook to the FastAPI backend. From there:

1. **Durable Task Queue** — webhook pushes a task to Redis and returns `202 Accepted` immediately, preventing GitHub webhook timeouts
2. **Incremental ingestion** — a Celery worker picks up the job and re-embeds only the changed files into Pinecone
3. **Multi-agent fan-out** — three specialized agents launch in parallel via `asyncio.gather()` inside the worker process; each agent is its own LangGraph tool-calling loop
4. **RAG-powered analysis** — each agent uses tool calling (`search_codebase`, `read_file`, `grep_code`) to retrieve relevant context
5. **Aggregated review** — a final LLM call merges the three agents' findings into a single Markdown comment, posted on the PR

```mermaid
graph TD
    A[Developer opens PR] -->|GitHub Webhook| B(FastAPI Server)
    B -->|Enqueue Task| Redis[(Redis Broker)]
    Redis --> C(Celery Worker)
    C --> D{Incremental Ingestion}
    D -->|Sync changed files| E[(Pinecone Vector DB)]
    D --> F[Orchestrator: asyncio.gather]

    F -->|asyncio.gather| G[🔒 Security Agent]
    F -->|asyncio.gather| H[⚡ Performance Agent]
    F -->|asyncio.gather| I[📋 Quality Agent]

    G <-->|search_codebase| E
    H <-->|search_codebase| E
    I <-->|search_codebase| E
    G & H & I <-->|read_file / grep_code| GH[GitHub API]

    G --> J[Aggregator: LLM call]
    H --> J
    I --> J

    J -->|PyGithub| K[Posts review comment on PR]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, Uvicorn, Python 3.11 |
| Task Queue / Broker | Celery + Redis Labs |
| Agent Orchestration | LangGraph (per-agent tool loop) + `asyncio.gather` (fan-out) |
| Vector Database | Pinecone (serverless) |
| Embeddings | `gemini-embedding-2` (768 dimensions) |
| LLM | Google GenAI SDK — `gemini-2.5-flash-lite` |
| GitHub Integration | PyGithub, HMAC-SHA256 webhook verification |

---

## Sample PR Review Output

```
## 🤖 Automated PR Review

### 🔒 Security (2 issues found)
- **[HIGH]** `src/auth/login.py:45` — User input concatenated directly into SQL query
- **[MEDIUM]** `src/config.py:12` — API key hardcoded in source file

### ⚡ Performance (1 issue found)
- **[MEDIUM]** `src/api/users.py:78` — N+1 query pattern in user fetch loop

### 📋 Code Quality (2 issues found)
- **[LOW]** `src/utils/helpers.py:23` — Function exceeds 50 lines, consider splitting
- **[LOW]** `src/api/routes.py:67` — Missing error handling on external API call
```

---

## Engineering Challenges

### Parallel agents hitting rate limits and server errors

Moving from a single agent to three parallel agents immediately caused problems. All three fired API requests to Gemini at the same moment, triggering `429 RESOURCE_EXHAUSTED` and `503 UNAVAILABLE` (High Demand) errors consistently on the free tier.

The fix was extracting all API logic into a centralized `retry_utils.py` module. It uses an exponential backoff strategy with randomized jitter to handle `503` server spikes gracefully, and fast-fails on unrecoverable Daily Quota limits. 

Additionally, because Gemini 3 models require `thought_signatures` to be sent back on tool calls, the code was updated to pass native `types.Content` objects directly through the message chain, avoiding complex JSON parsing errors during retries.

### Webhook Timeouts and Thread Blocking

Initially, FastAPI's `BackgroundTasks` was used to process the PRs asynchronously. However, GitHub requires webhooks to respond within 10 seconds. The webhook handler was inadvertently waiting on heavy synchronous GitHub API calls (like fetching PR files), and the AI processing itself blocked the underlying event loop during long waits. 

If Gemini's API was down and exponential backoff triggered a 30-second `time.sleep()`, the entire event loop halted—blocking all other incoming webhook requests. 

**The Solution:** The architecture was refactored to use a **Durable Task Queue**. FastAPI now immediately pushes the job to a Cloud Redis instance and returns `202 Accepted` to GitHub. A separate **Celery worker** process running in the same Docker container polls Redis, picks up the jobs, and executes the heavy LLM tasks. If an API request fails, the worker releases the thread, schedules a retry for the future in Redis, and picks up the next task.

### Graceful UX & Connection Pooling

A durable queue introduced two new challenges:
1. **Ghosting the User:** While a PR sat in the queue during traffic spikes, the user saw no feedback and assumed the bot was broken.
2. **Redis Connection Limits:** Scaling the app caused Uvicorn and Celery to open dozens of connection pools, instantly crashing the Redis Labs free tier limit (30 max connections).

**The Solution:** 
- The webhook now instantly posts a "⏳ **Queued**" placeholder comment to the PR *before* passing the job to Celery, along with the `comment_id`. When the Celery worker finishes, it overwrites the placeholder with the final review. If the worker encounters a non-recoverable error (like a completely exhausted API quota), it edits the placeholder to explain the exact failure reason.
- Strict connection limits (`broker_pool_limit=10`, `redis_max_connections=20`) were set across the stack so a single instance stays within the free tier's 30-connection limit. Running more instances would need a larger Redis plan or a cap on Cloud Run's max instances.

---

## Setup

### Prerequisites
- Python 3.11+
- Redis (Local or Cloud instance like Redis Labs)
- Pinecone account (free tier is enough)
- Google AI Studio API key
- GitHub repo with webhook access

### Installation

```bash
git clone https://github.com/harshh06/automated-pr-reviewer
cd automated-pr-reviewer
python -m venv venv
source venv/bin/activate
cd backend
pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the `backend/` directory:

```
GEMINI_API_KEY=your_key
PINECONE_API_KEY=your_key
GITHUB_WEBHOOK_SECRET=your_secret
GITHUB_TOKEN=your_token
REDIS_URL=redis://localhost:6379/0
```

### Run

You need two terminal windows to run both the web server and the worker locally:

**Terminal 1 — FastAPI Server**
```bash
cd backend
uvicorn app.main:app --reload --port 8080
```

**Terminal 2 — Celery Worker**
```bash
cd backend
PYTHONPATH=$(pwd) celery -A infra.celery_app worker --loglevel=info --concurrency=2
```

Expose your local server with ngrok for webhook testing:

```bash
ngrok http 8080
```

Then add `https://your-ngrok-url/webhook` as a webhook in your GitHub repo settings (select "Pull requests" event).

### Local development (isolated from production)

Use a local Redis and a separate Pinecone index so local runs never touch production:

```bash
docker compose up -d                       # local Redis on :6379
cd backend
cp .env.dev.example .env.dev               # fill in keys; set PINECONE_INDEX=pr-reviewer-dev
pip install -r requirements-dev.txt
pytest                                     # unit tests

ENV_FILE=.env.dev uvicorn app.main:app --reload --port 8080
ENV_FILE=.env.dev celery -A infra.celery_app worker --loglevel=info --concurrency=2
```

With `APP_ENV=dev`, the app refuses to start if `REDIS_URL` isn't local or `PINECONE_INDEX` is the production index.

---

## Project Structure

```
automated-pr-reviewer/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI app, entry point
│   │   └── webhooks.py      # Webhook verification + Redis queueing
│   ├── agents/
│   │   ├── agent.py         # LangGraph multi-agent orchestration
│   │   ├── llm_client.py    # All LLM-specific code (swap Gemini↔Claude here)
│   │   └── tools.py         # search_codebase, read_file, grep_code
│   ├── retrieval/
│   │   ├── embeddings.py    # Pinecone store/search (all vector DB code)
│   │   └── ingestion.py     # GitHub file fetching + chunking
│   ├── infra/
│   │   ├── celery_app.py    # Celery and Redis broker configuration
│   │   ├── quota.py         # Redis-backed atomic daily rate limiting
│   │   ├── redis_client.py  # Centralized Redis connection manager
│   │   └── tasks.py         # Celery task definitions (ingest, review)
│   ├── shared/
│   │   ├── config.py        # Env loading (ENV_FILE), app settings, dev safety guards
│   │   ├── retry_utils.py   # Centralized Gemini API retry & backoff logic
│   │   └── utils.py         # Shared helpers (namespace derivation)
│   ├── scripts/manual/      # Debug scripts that call live services (not unit tests)
│   ├── tests/               # Unit tests (pytest)
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── .env.dev.example     # Template for the isolated local config
│   └── Procfile             # Process definitions for deployment
├── Dockerfile           # Multi-process container (uvicorn + celery)
├── docker-compose.yml   # Local Redis for development
├── V2_PLAN.md
└── README.md
```

---

## Roadmap

- [ ] React dashboard to view past reviews and trigger analysis manually
- [ ] Real-time agent progress via WebSockets
- [ ] Support for larger PRs with file size limits and batching
- [ ] Switch to Claude API for production (only `llm_client.py` changes)