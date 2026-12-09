# Gemini Response Recorder & Replay

A small FastAPI demo for Render. It sends prompts to Google Gemini, stores each request/result in PostgreSQL, and lets you query and replay stored interactions in chronological order using their original timestamps.

## Features
- Gemini model and API key configured using environment variables.
- PostgreSQL persistence (SQLite fallback for local development).
- Stores prompt, response, model, status, UTC request/response timestamps and latency.
- Stores failed Gemini calls too, including a shortened error message.
- Date-range history endpoint.
- Replay endpoint calculates the original gap between requests and scales it by a playback speed. Replay never calls Gemini.
- Simple browser dashboard and JSON API.

## Run locally
Python 3.11+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env  # Windows; on macOS/Linux use: cp .env.example .env
```

Put your real `GEMINI_API_KEY` in `.env`, then load it into your shell or use a dotenv runner. For example, install `python-dotenv` and add `from dotenv import load_dotenv; load_dotenv()` near the top of `main.py`, or export the variables in your terminal.

```bash
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs

## Deploy on Render
1. Push this folder to a GitHub repository.
2. In Render, choose **New → Blueprint** and select that repository. Render reads `render.yaml`.
3. After resources are created, open the web service's Environment page and set `GEMINI_API_KEY`.
4. Deploy/redeploy, then open the service URL.

The Blueprint creates a Render PostgreSQL database and injects its connection string as `DATABASE_URL`. The model defaults to `gemini-2.5-flash`; change `GEMINI_MODEL` in Render Environment to another model available to your API key.

## API examples

Generate and record:
```bash
curl -X POST https://YOUR-SERVICE.onrender.com/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"prompt\":\"Explain RAG in simple words.\"}"
```

List latest records:
```bash
curl "https://YOUR-SERVICE.onrender.com/api/history?limit=50"
```

Filter history by UTC timestamps:
```bash
curl "https://YOUR-SERVICE.onrender.com/api/history?from=2026-12-01T00:00:00Z&to=2026-12-09T23:59:59Z"
```

Replay a date range at 2x:
```bash
curl "https://YOUR-SERVICE.onrender.com/api/replay?from=2026-12-01T00:00:00Z&to=2026-12-09T23:59:59Z&speed=2"
```

Get statistics:
```bash
curl https://YOUR-SERVICE.onrender.com/api/stats
```

## Replay semantics
The replay endpoint returns records ordered by `requested_at`. Each record contains:
- `original_gap_seconds`: time elapsed between this request and the previous request in the selected range.
- `replay_delay_seconds`: original gap divided by the requested speed.

For example, if two requests were 10 minutes apart, 2x replay reports a 5-minute delay. The endpoint returns a replay schedule rather than holding an HTTP connection open for long periods. The dashboard displays the replay order and delays.

## Important demo limitations
- This is a personal/demo application, not production-hardened.
- There is no login or per-user data isolation. Do not expose it publicly with sensitive prompts until authentication and authorization are added.
- Add rate limiting and request-size controls before public use.
- Render free PostgreSQL databases are time-limited; check current Render plan/retention terms before relying on it for long-term data.
- The app stores prompts and responses in plaintext in your database. Avoid secrets or sensitive personal information.
