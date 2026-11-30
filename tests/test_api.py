import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import selfrag.api.main as api
from selfrag.bot.llm import DailyQuotaExceeded


class FakeGraph:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def invoke(self, state, config=None):
        if self.error:
            raise self.error
        return self.result


def make_client(graph):
    client = TestClient(api.app)
    client.__enter__()          # runs lifespan, which builds the real graph (no network)
    api.app.state.graph = graph  # then swap in the fake
    return client


@pytest.fixture
def ok_client():
    doc = Document(page_content="Growth: INR 5,999", metadata={"source": "Product_and_Pricing.pdf", "page": 2})
    result = {"final_answer": "INR 5,999 per user per month.", "steps": ["decide_and_retrieve", "check_answer"], "relevant_docs": [doc]}
    client = make_client(FakeGraph(result))
    yield client
    client.__exit__(None, None, None)


def test_ask_returns_answer_steps_and_sources(ok_client):
    r = ok_client.post("/ask", json={"question": "Growth price?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "INR 5,999 per user per month."
    assert body["steps"] == ["decide_and_retrieve", "check_answer"]
    assert body["sources"] == [{"source": "Product_and_Pricing.pdf", "page": 2, "text": "Growth: INR 5,999"}]
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}])
def test_ask_rejects_bad_input(ok_client, payload):
    assert ok_client.post("/ask", json=payload).status_code == 422


def test_ask_maps_daily_quota_to_503():
    client = make_client(FakeGraph(error=DailyQuotaExceeded("x")))
    try:
        assert client.post("/ask", json={"question": "hi"}).status_code == 503
    finally:
        client.__exit__(None, None, None)


def test_ask_maps_other_failures_to_502():
    client = make_client(FakeGraph(error=RuntimeError("boom")))
    try:
        assert client.post("/ask", json={"question": "hi"}).status_code == 502
    finally:
        client.__exit__(None, None, None)


def test_health_reports_database_down(ok_client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no db")
    monkeypatch.setattr(api.psycopg, "connect", boom)
    body = ok_client.get("/health").json()
    assert body["status"] == "degraded" and body["database"] == "down"


class FakeStreamGraph:
    """Mimics graph.stream(stream_mode=["updates", "messages"])."""

    def __init__(self, events=None, error=None):
        self.events, self.error = events or [], error

    def stream(self, state, config=None, stream_mode=None):
        yield from self.events
        if self.error:
            raise self.error


def tok(text, node="generate_from_context"):
    from langchain_core.messages import AIMessageChunk
    return ("messages", (AIMessageChunk(content=text), {"langgraph_node": node}))


def parse_sse(body: str) -> list[tuple[str, dict]]:
    import json
    out = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n", 1)
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_ask_stream_sends_steps_tokens_then_final():
    doc = Document(page_content="Growth: INR 5,999", metadata={"source": "P.pdf", "page": 2})
    events = [
        ("updates", {"decide_and_retrieve": {"steps": ["decide_retrieval", "retrieve"]}}),
        tok("INR "), tok("5,999"),
        tok("ignored grader text", node="check_answer"),
        ("updates", {"generate_from_context": {"answer": "INR 5,999", "steps": ["generate_from_context"]}}),
        ("updates", {"check_answer": {"final_answer": "INR 5,999", "relevant_docs": [doc], "steps": ["check_support"]}}),
    ]
    client = make_client(FakeStreamGraph(events))
    try:
        r = client.post("/ask/stream", json={"question": "price?"})
    finally:
        client.__exit__(None, None, None)
    assert r.headers["content-type"].startswith("text/event-stream")
    got = parse_sse(r.text)
    kinds = [k for k, _ in got]
    assert kinds == ["step", "token", "token", "step", "step", "final"]
    assert [d["text"] for k, d in got if k == "token"] == ["INR ", "5,999"]
    final = got[-1][1]
    assert final["answer"] == "INR 5,999" and final["sources"][0]["page"] == 2
    assert final["steps"] == ["decide_retrieval", "retrieve", "generate_from_context", "check_support"]


def test_ask_stream_bumps_round_after_a_generation_finishes():
    events = [
        tok("draft one"),
        ("updates", {"generate_from_context": {"steps": ["generate_from_context"]}}),
        tok("draft two", node="revise_answer"),
        ("updates", {"revise_answer": {"final_answer": "ok", "relevant_docs": [], "steps": ["revise_answer"]}}),
    ]
    client = make_client(FakeStreamGraph(events))
    try:
        got = parse_sse(client.post("/ask/stream", json={"question": "q"}).text)
    finally:
        client.__exit__(None, None, None)
    rounds = [d["round"] for k, d in got if k == "token"]
    assert rounds == [0, 1]


def test_ask_stream_reports_errors_as_an_event():
    client = make_client(FakeStreamGraph(error=DailyQuotaExceeded("x")))
    try:
        got = parse_sse(client.post("/ask/stream", json={"question": "q"}).text)
    finally:
        client.__exit__(None, None, None)
    assert got[-1][0] == "error" and "quota" in got[-1][1]["detail"]


def test_ask_stream_rejects_blank_question(ok_client):
    assert ok_client.post("/ask/stream", json={"question": "  "}).status_code == 422
