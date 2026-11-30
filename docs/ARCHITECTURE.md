# Architecture

```
            ┌────────────┐  HTTP   ┌──────────────────────────┐
 Streamlit ─►  FastAPI   ├────────►  LangGraph Self-RAG graph  │
   UI       │ /ask /health│        └───────────┬──────────────┘
            └────────────┘                     │
                            ┌──────────────────┼───────────────────┐
                            ▼                  ▼                   ▼
                    Postgres + pgvector   Groq chat model    Gemini embeddings
                    (73 chunks, 13 PDFs)  (gpt-oss-120b)     (gemini-embedding-2)
```

## The graph

```
START → decide_and_retrieve ──(no retrieval)──► generate_direct → END
              │ (need retrieval)
              ▼
        check_relevance (ISREL, one batched call)
              │ none relevant ─► rewrite_question ─► retrieve ─┐
              ▼                                                 │
     generate_from_context ◄────────────────────────────────────┘
              ▼
        check_answer (ISSUP + ISUSE, one call)
   fully supported & useful ─► END
   not fully supported      ─► revise_answer ─► check_answer   (max_generations = 2)
   not useful               ─► rewrite_question ─► retrieve    (max_rewrites = 1)
   limits reached           ─► no_answer_found ─► END
```

* **decide_and_retrieve** runs the retrieve-or-not decision and the vector search in parallel; the search result is
  discarded when the model decides no retrieval is needed.
* **State** is a `TypedDict`; `steps` uses an appending reducer so each node adds its name and the API can return the trace.
* **Graders** (`check_relevance`, `check_answer`) fall back to safe defaults on failure, so a bad grader call degrades
  quality rather than crashing. `DailyQuotaExceeded` is the one error they re-raise.
* **Loop limits** (`max_rewrites`, `max_generations`, `RECURSION_LIMIT`) guarantee termination.

## LLM calls (`bot/llm.py`)

One factory (`make_llm`) builds the chat model for the configured provider (`groq` or `gemini`). Every call goes through
`invoke_with_retry`: a sliding-window throttle, tenacity retries on 429/5xx/timeouts, a long backoff for per-minute limits,
and a fail-fast `DailyQuotaExceeded` for daily limits. A callback counts every attempt for the evaluation.

## API and UI

`selfrag.api.main` builds the graph once in a lifespan handler and serves `POST /ask` as a plain `def` endpoint, so
FastAPI runs the blocking graph in its thread pool. Daily-quota errors map to 503 and other failures to 502. `/health`
pings Postgres. `POST /ask/stream` uses `graph.stream(stream_mode=["updates", "messages"])`: node updates become `step` events and
tokens from the generation nodes become `token` events (grader calls are not streamed). `ui/streamlit_app.py` is a chat page that calls `/ask` and shows sources and the step trace.

## Evaluation (`scripts/run_eval.py`, `scripts/score_eval.py`)

63 questions (single, multi, unanswerable, chit-chat; base and hard tiers). Both systems answer every question; an LLM
judge from a different model family scores correctness and faithfulness; source-hit rate and call counts are computed
without a model. Rows with errors or degraded graders are redone with `--resume`.
