import json
import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="NexaAI document assistant", page_icon="💬")
st.title("NexaAI document assistant")
st.caption("Self-RAG: retrieves, grades the chunks, answers, then checks the answer against its sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_details(msg: dict) -> None:
    if msg.get("sources"):
        with st.expander(f"Sources ({len(msg['sources'])})"):
            for s in msg["sources"]:
                st.markdown(f"**{s['source']}**, page {s['page']}")
                st.caption(s["text"])
    if msg.get("steps"):
        st.caption(f"{' → '.join(msg['steps'])} · {msg['latency_ms'] / 1000:.1f}s")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_details(m)

STEP_LABELS = {
    "decide_and_retrieve": "Searching the documents...",
    "check_relevance": "Checking which passages are relevant...",
    "generate_from_context": "Checking the answer against its sources...",
    "revise_answer": "Checking the revised answer...",
    "rewrite_question": "Rewording the question and searching again...",
}


def stream_answer(question: str, answer_box, status_box) -> dict:
    """Read the SSE stream: show the draft as it arrives, then replace it with the verified answer."""
    draft, current_round = "", 0
    with httpx.stream("POST", f"{API_URL}/ask/stream", json={"question": question}, timeout=180) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
                if event == "token":
                    if data["round"] != current_round:  # a new attempt started, drop the old draft
                        draft, current_round = "", data["round"]
                    draft += data["text"]
                    answer_box.markdown(draft + "▌")
                elif event == "step":
                    status_box.caption(STEP_LABELS.get(data["node"], ""))
                elif event == "final":
                    answer_box.markdown(data["answer"])
                    status_box.empty()
                    return {"role": "assistant", "content": data["answer"], "sources": data["sources"],
                            "steps": data["steps"], "latency_ms": data["latency_ms"]}
                elif event == "error":
                    raise RuntimeError(data["detail"])
    raise RuntimeError("The stream ended without an answer.")


if question := st.chat_input("Ask about NexaAI products, pricing, policies..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        answer_box, status_box = st.empty(), st.empty()
        status_box.caption("Thinking...")
        try:
            msg = stream_answer(question, answer_box, status_box)
        except httpx.HTTPError as e:
            msg = {"role": "assistant", "content": f"Could not reach the API at {API_URL}: {e}"}
            answer_box.markdown(msg["content"])
        except RuntimeError as e:
            msg = {"role": "assistant", "content": f"Sorry, that failed: {e}"}
            answer_box.markdown(msg["content"])
        status_box.empty()
        show_details(msg)
    st.session_state.messages.append(msg)
