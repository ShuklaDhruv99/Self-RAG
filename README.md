# Self-RAG document assistant

A question-answering chatbot over a company's PDF documents, built with LangGraph. It retrieves chunks from Postgres
(pgvector), grades them, answers only from relevant ones, then checks the answer against its sources and retries or
declines when it is not supported. A plain RAG baseline is included so the two can be measured against each other.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the graph.

## Results (63 questions, 13 documents)

| | naive RAG | Self-RAG |
|---|---|---|
| Correct | 89% | 92% |
| Correct, excluding chit-chat | 93% | 91% |
| Faithful | 100% | 100% |
| Hallucination on unanswerable | 0% | 0% |
| Gold source retrieved | 89% | 80% |
| LLM calls per question | 1.0 | 3.9 |

The honest reading: on this corpus naive RAG matches Self-RAG's accuracy at a quarter of the cost. Self-RAG's real gain
is routing chit-chat and small talk (100% vs 40%). Its relevance filter sometimes drops a useful chunk, which lowers
gold-source retrieval. Differences are a handful of questions out of 63, so they are within noise. Generator:
`openai/gpt-oss-120b` on Groq; judge: `qwen/qwen3.8-27b`. Full tables: `eval/results/groq_1_summary.md`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env            # fill in GOOGLE_API_KEY, GROQ_API_KEY, DATABASE_URL
docker compose up -d            # Postgres + pgvector on port 5433
python -m selfrag.rag.ingest    # chunk and embed data/*.pdf
```

## Run with Docker (one command)

```bash
cp .env.example .env                      # fill in GOOGLE_API_KEY and GROQ_API_KEY
docker compose up -d --build              # database + API (:8000) + UI (:8501)
docker compose run --rm ingest            # first time only: chunk and embed data/*.pdf
```

Inside Docker the API reaches the database as `db:5432`; `DATABASE_URL` in `.env` is only used for the local setup below.

## Run locally (without Docker for the app)

```bash
uvicorn selfrag.api.main:app --port 8000      # API: POST /ask, GET /health
streamlit run ui/streamlit_app.py             # chat UI on http://localhost:8501
python -m selfrag.bot.graph "How much is the Growth plan?"   # CLI
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How much does the Growth plan cost?"}'
```

The response has `answer`, `steps` (the graph path taken), `sources` (relevant chunks with file and page) and `latency_ms`.

`POST /ask/stream` takes the same body and streams server-sent events: `step` (a graph node finished), `token`
(answer text as it is generated), then `final` (the verified answer, sources, steps) or `error`. Tokens are a *draft*:
Self-RAG checks the answer after writing it and may revise it, so each token carries a `round` number that increases when
a new attempt starts, and the `final` event always holds the answer to keep. The UI shows the draft live and replaces it
with the verified answer.

```bash
curl -N -X POST localhost:8000/ask/stream -H 'content-type: application/json' -d '{"question": "Hi"}'
```

## Evaluate

```bash
python scripts/run_eval.py --run-id my_run --resume
python scripts/score_eval.py --run-id my_run
```

## Tests

```bash
pytest -m "not integration"     # offline: routers, graph wiring, API
pytest                          # also runs the live grader tests (needs API keys)
```

## Notes and limits

* Free-tier limits shape the design: `llm_calls_per_minute` throttles calls (default 6 for Groq's 8K tokens/minute),
  which makes the API slow when several requests overlap. Raise it on a paid plan.
* Embeddings always use Gemini; changing the embedding model means re-ingesting.
* The evaluation uses one judge model and a small dataset; treat it as a comparison, not a benchmark.
