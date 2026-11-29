"""Run the naive RAG baseline and Self-RAG on every question in eval/dataset.jsonl.

    python scripts/run_eval.py --limit 3          # smoke test
    python scripts/run_eval.py                    # full run, new run id
    python scripts/run_eval.py --run-id RUN --resume   # continue a crashed run

Writes one JSON line per (system, question) to eval/results/<run_id>.jsonl as it goes.
No scoring here: judging is a separate step so it can be re-run without regenerating answers.
"""
import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from selfrag.bot.graph import run_graph
from selfrag.bot.llm import DailyQuotaExceeded, call_counter, throttle_waited_s
from selfrag.core.config import PROJECT_ROOT
from selfrag.core.logging import setup_logging
from selfrag.rag import baseline

DATASET = PROJECT_ROOT / "eval" / "dataset.jsonl"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def run_naive(question: str) -> dict:
    resp = baseline.answer(question)
    return {
        "answer": resp.answer,
        "sources": [{"source": s.source, "page": s.page} for s in resp.sources],
        "context": "\n\n".join(s.text for s in resp.sources),
        "steps": ["retrieve", "generate"],
    }


def run_self_rag(question: str) -> dict:
    state = run_graph(question)
    return {
        "answer": state["final_answer"],
        "sources": [{"source": d.metadata["source"], "page": d.metadata["page"]} for d in state["relevant_docs"]],
        "context": state["context"],
        "steps": state["steps"],
    }


SYSTEMS = {"naive": run_naive, "self_rag": run_self_rag}


class FallbackCounter(logging.Handler):
    """Counts nodes that swallowed an LLM error and used their safe default.
    A row with fallbacks is not a clean measurement of the system, so it is flagged and redone on --resume."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1


fallbacks = FallbackCounter()
logging.getLogger("selfrag.bot.nodes").addHandler(fallbacks)


def measure(system: str, question: str) -> dict:
    """Run one system on one question; never raises, so one bad call cannot kill the run."""
    calls_before = call_counter.count
    waited_before = throttle_waited_s()
    fallbacks_before = fallbacks.count
    start = time.perf_counter()
    try:
        out = SYSTEMS[system](question)
        error = None
    except DailyQuotaExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - record and move on
        out = {"answer": None, "sources": [], "context": "", "steps": []}
        error = f"{type(exc).__name__}: {exc}"
    return {
        **out,
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "llm_calls": call_counter.count - calls_before,
        "throttle_wait_ms": round((throttle_waited_s() - waited_before) * 1000),
        "grader_errors": fallbacks.count - fallbacks_before,
        "error": error,
    }


def load_dataset(limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def already_done(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["error"] is None and not rec.get("grader_errors"):  # failed or degraded rows are retried on resume
                done.add((rec["system"], rec["question_id"]))
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--run-id", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--resume", action="store_true", help="skip (system, question) pairs already done")
    parser.add_argument("--sleep", type=float, default=1.0, help="seconds between calls (rate limits)")
    args = parser.parse_args()

    setup_logging()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.run_id}.jsonl"
    done = already_done(path) if args.resume else set()
    rows = load_dataset(args.limit)
    print(f"run_id={args.run_id}  questions={len(rows)}  already done={len(done)}  -> {path}")

    with path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            for system in SYSTEMS:
                if (system, row["id"]) in done:
                    continue
                result = measure(system, row["question"])
                record = {
                    "run_id": args.run_id,
                    "system": system,
                    "question_id": row["id"],
                    "question": row["question"],
                    "category": row["category"],
                    "ground_truth": row["ground_truth"],
                    **result,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                status = "ERROR " + result["error"][:60] if result["error"] else "ok"
                print(f"[{i}/{len(rows)}] {system:8} {row['category']:12} {result['latency_ms'] / 1000:5.1f}s "
                      f"{result['llm_calls']:2d} calls  {status}", flush=True)
                time.sleep(args.sleep)


if __name__ == "__main__":
    try:
        main()
    except DailyQuotaExceeded as exc:
        raise SystemExit(f"\nStopped: {exc}. Re-run with --resume after the reset; finished rows are kept.")
