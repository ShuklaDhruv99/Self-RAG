import json
import logging
import time
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from selfrag.bot.graph import RECURSION_LIMIT, build_graph
from selfrag.bot.llm import DailyQuotaExceeded
from selfrag.bot.state import initial_state
from selfrag.core.config import settings
from selfrag.core.logging import setup_logging

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class Source(BaseModel):
    source: str
    page: int
    text: str


class AskResponse(BaseModel):
    answer: str
    steps: list[str]
    sources: list[Source]
    latency_ms: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Compile the graph once at startup instead of per request."""
    setup_logging()
    app.state.graph = build_graph()
    yield


app = FastAPI(title="Self-RAG chatbot", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Liveness plus a database ping, so a dead Postgres shows up here rather than on the first question."""
    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        db = "ok"
    except Exception:
        logger.exception("health check: database unreachable")
        db = "down"
    return {"status": "ok" if db == "ok" else "degraded", "database": db, "provider": settings.llm_provider}


# A plain `def` endpoint: the graph is blocking, so FastAPI runs it in its thread pool
# and the event loop stays free for other requests.
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be blank")
    start = time.perf_counter()
    try:
        state = app.state.graph.invoke(initial_state(question), config={"recursion_limit": RECURSION_LIMIT})
    except DailyQuotaExceeded:
        raise HTTPException(status_code=503, detail="The model's daily quota is used up. Try again later.")
    except Exception:
        logger.exception("graph failed for question %r", question)
        raise HTTPException(status_code=502, detail="The model or database failed. Try again.")
    docs = state["relevant_docs"]
    return AskResponse(
        answer=state["final_answer"],
        steps=state["steps"],
        sources=[Source(source=d.metadata["source"], page=d.metadata["page"], text=d.page_content) for d in docs],
        latency_ms=int((time.perf_counter() - start) * 1000),
    )


GENERATION_NODES = {"generate_direct", "generate_from_context", "revise_answer"}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream_events(graph, question: str):
    """Yield server-sent events: `step` when a node finishes, `token` for answer text, then `final` (or `error`).

    Tokens are a DRAFT: Self-RAG checks the answer after generating it and may revise or replace it.
    Each token carries a `round` number that goes up whenever a generation node finishes, so a client
    can clear its draft when a new attempt starts. The `final` event holds the verified answer."""
    start = time.perf_counter()
    steps: list[str] = []
    final_answer, relevant_docs, gen_round = "", [], 0
    try:
        for mode, payload in graph.stream(
            initial_state(question), config={"recursion_limit": RECURSION_LIMIT}, stream_mode=["updates", "messages"]
        ):
            if mode == "messages":
                chunk, meta = payload
                if meta.get("langgraph_node") in GENERATION_NODES and isinstance(chunk.content, str) and chunk.content:
                    yield _sse("token", {"text": chunk.content, "round": gen_round})
                continue
            for node, update in payload.items():
                steps += update.get("steps", [])
                final_answer = update.get("final_answer", final_answer)
                relevant_docs = update.get("relevant_docs", relevant_docs)
                if node in GENERATION_NODES:
                    gen_round += 1
                yield _sse("step", {"node": node})
        result = AskResponse(
            answer=final_answer,
            steps=steps,
            sources=[Source(source=d.metadata["source"], page=d.metadata["page"], text=d.page_content) for d in relevant_docs],
            latency_ms=int((time.perf_counter() - start) * 1000),
        )
        yield _sse("final", result.model_dump())
    except DailyQuotaExceeded:
        yield _sse("error", {"detail": "The model's daily quota is used up. Try again later."})
    except Exception:
        logger.exception("streaming graph failed for question %r", question)
        yield _sse("error", {"detail": "The model or database failed. Try again."})


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Same as /ask, but streamed as server-sent events (text/event-stream)."""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be blank")
    return StreamingResponse(
        _stream_events(app.state.graph, question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
