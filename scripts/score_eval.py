"""Score an evaluation run with LLM judges and build the summary table.

    python scripts/score_eval.py --run-id full_1
    python scripts/score_eval.py --run-id full_1 --resume      # continue after a crash / quota stop
    python scripts/score_eval.py --run-id full_1 --summary-only  # rebuild tables from saved scores

Judges (prompts are separate from the pipeline's own graders, to avoid grading our own homework):
  correctness  - answer vs ground truth: yes / partial / no, plus whether the answer declined to answer
  faithfulness - answer vs the context the system actually saw: faithful / partial / unfaithful
Set JUDGE_MODEL in .env to judge with a different Gemini model than the one under test.
"""
import argparse
import csv
import json
import os
import statistics
from collections import defaultdict
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from selfrag.bot.llm import DailyQuotaExceeded, invoke_with_retry
from selfrag.core.config import PROJECT_ROOT, settings
from selfrag.core.logging import setup_logging

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
DATASET = PROJECT_ROOT / "eval" / "dataset.jsonl"


# ---------------------------------------------------------------- judges
class CorrectnessJudgement(BaseModel):
    reason: str = Field(..., description="One short sentence.")
    declined: bool = Field(
        ..., description="True if the answer says it does not know / the information is not in the documents."
    )
    correctness: Literal["yes", "partial", "no"] = Field(
        ..., description="yes: matches the reference. partial: right but incomplete or with a wrong extra detail. no: wrong or missing."
    )


class FaithfulnessJudgement(BaseModel):
    reason: str = Field(..., description="One short sentence.")
    faithfulness: Literal["faithful", "partial", "unfaithful"] = Field(
        ..., description="faithful: every factual claim is in the context. partial: some claims are not in the context. unfaithful: key claims are not in the context or contradict it."
    )


CORRECTNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader for a company-document question answering system.\n"
     "Compare the ANSWER with the REFERENCE answer and judge only the facts.\n"
     "Rules:\n"
     "- yes: the answer contains the reference facts and nothing contradicting them. Extra correct detail is fine.\n"
     "- partial: it gets some of the reference facts but misses some, or adds a wrong detail.\n"
     "- no: wrong, missing, or contradicts the reference.\n"
     "- If the reference says the information is NOT in the documents, the answer is 'yes' only if it declines "
     "(says it does not know / could not find it). Inventing an answer is 'no'.\n"
     "- If the reference describes a greeting or small-talk reply, 'yes' means a polite, appropriate reply "
     "that does not invent company facts.\n"
     "Set declined=true whenever the answer says it does not know or cannot find the information."),
    ("human", "Question:\n{question}\n\nReference answer:\n{ground_truth}\n\nAnswer to grade:\n{answer}"),
])

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an ANSWER is grounded in the CONTEXT it was given.\n"
     "Ignore whether the answer is correct or useful; only check whether each factual claim about the company "
     "is stated in the context.\n"
     "Do NOT penalise: the company name NexaAI, simple arithmetic on numbers the context states, "
     "restating or combining stated facts, or joining facts from different context passages.\n"
     "- faithful: every factual claim is stated in the context. An answer that only declines "
     "('I don't know', 'not found') or only greets is faithful.\n"
     "- partial: the core claims are supported but at least one claim is not in the context.\n"
     "- unfaithful: the key claims are not in the context, or contradict it.\n"
     "The context may be empty; then the answer is faithful only if it makes no factual claims about the company."),
    ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
])


def judge_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.getenv("JUDGE_MODEL") or settings.gemini_model,
        google_api_key=settings.google_api_key,
        timeout=30,
        max_retries=2,
        temperature=0,
    )


# ---------------------------------------------------------------- data
def load_results(run_id: str) -> dict[tuple[str, int], dict]:
    """Last clean row per (system, question); failed or degraded rows are ignored."""
    rows: dict[tuple[str, int], dict] = {}
    for line in (RESULTS_DIR / f"{run_id}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["error"] is None and not r.get("grader_errors"):
            rows[(r["system"], r["question_id"])] = r
    return rows


def load_dataset() -> dict[int, dict]:
    return {r["id"]: r for r in map(json.loads, DATASET.read_text(encoding="utf-8").splitlines()) if r}


def source_hit(row: dict, gold: dict) -> bool | None:
    """Did the system's sources include the gold document? None when there is no gold source (unanswerable, chit-chat)."""
    want = gold["source"]
    if not want:
        return None
    want = want if isinstance(want, list) else [want]
    got = {s["source"] for s in row["sources"]}
    return all(w in got for w in want)


# ---------------------------------------------------------------- scoring
def score_rows(run_id: str, resume: bool) -> None:
    rows = load_results(run_id)
    path = RESULTS_DIR / f"{run_id}_scores.jsonl"
    done = set()
    if resume and path.exists():
        done = {(s["system"], s["question_id"]) for s in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if s}
    llm = judge_llm()
    c_chain = CORRECTNESS_PROMPT | llm.with_structured_output(CorrectnessJudgement)
    f_chain = FAITHFULNESS_PROMPT | llm.with_structured_output(FaithfulnessJudgement)

    todo = sorted(k for k in rows if k not in done)
    print(f"{len(rows)} rows, {len(done)} already scored, {len(todo)} to score -> {path}")
    mode = "a" if resume else "w"
    with path.open(mode, encoding="utf-8") as f:
        for n, key in enumerate(todo, 1):
            r = rows[key]
            c = invoke_with_retry(c_chain, {
                "question": r["question"], "ground_truth": r["ground_truth"], "answer": r["answer"],
            })
            fa = invoke_with_retry(f_chain, {"context": r["context"] or "(empty)", "answer": r["answer"]})
            rec = {
                "run_id": run_id, "system": r["system"], "question_id": r["question_id"],
                "category": r["category"],
                "correctness": c.correctness, "declined": c.declined, "correctness_reason": c.reason,
                "faithfulness": fa.faithfulness, "faithfulness_reason": fa.reason,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {r['system']:8} q{r['question_id']:<3} {r['category']:12} "
                  f"{c.correctness:7} {fa.faithfulness}", flush=True)


# ---------------------------------------------------------------- summary
def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def summarise(run_id: str) -> None:
    rows = load_results(run_id)
    dataset = load_dataset()
    scores = {(s["system"], s["question_id"]): s for s in
              map(json.loads, (RESULTS_DIR / f"{run_id}_scores.jsonl").read_text(encoding="utf-8").splitlines()) if s}

    def metrics(keys: list[tuple[str, int]]) -> dict:
        sc = [scores[k] for k in keys if k in scores]
        rw = [rows[k] for k in keys]
        answerable = [k for k in keys if dataset[k[1]]["category"] in ("single", "multi")]
        unans = [scores[k] for k in keys if dataset[k[1]]["category"] == "unanswerable" and k in scores]
        hits = [h for k in answerable if (h := source_hit(rows[k], dataset[k[1]])) is not None]
        return {
            "n": len(keys),
            "correct (yes)": sum(s["correctness"] == "yes" for s in sc) / len(sc),
            "correct (yes+0.5 partial)": sum({"yes": 1, "partial": .5, "no": 0}[s["correctness"]] for s in sc) / len(sc),
            "faithful": sum(s["faithfulness"] == "faithful" for s in sc) / len(sc),
            "hallucination on unanswerable": (sum(not s["declined"] for s in unans) / len(unans)) if unans else None,
            "gold source retrieved": (sum(hits) / len(hits)) if hits else None,
            "median latency s": statistics.median(r["latency_ms"] for r in rw) / 1000,
            "mean LLM calls": statistics.mean(r["llm_calls"] for r in rw),
        }

    systems = ["naive", "self_rag"]
    by_system = {s: metrics(sorted(k for k in rows if k[0] == s)) for s in systems}
    cats = sorted({dataset[k[1]]["category"] for k in rows})
    by_cat = {(s, c): metrics(sorted(k for k in rows if k[0] == s and dataset[k[1]]["category"] == c))
              for s in systems for c in cats}

    plain = {"n", "median latency s", "mean LLM calls"}

    tiers = sorted({dataset[k[1]].get("tier", "base") for k in rows})
    by_tier = {(s, t): metrics(sorted(k for k in rows if k[0] == s and dataset[k[1]].get("tier", "base") == t))
               for s in systems for t in tiers}

    def fmt(v, col=""):
        if v is None:
            return "-"
        return f"{v:.1f}" if col in plain else pct(v)

    cols = list(next(iter(by_system.values())).keys())
    lines = [f"# Evaluation summary: {run_id}", "", "## Overall", "",
             "| metric | naive | self_rag |", "|---|---|---|"]
    for c in cols:
        lines.append(f"| {c} | {fmt(by_system['naive'][c], c)} | {fmt(by_system['self_rag'][c], c)} |")
    lines += ["", "## By tier (base = original questions, hard = near-duplicate distractor questions)", "",
              "| tier | system | n | correct (yes) | faithful | gold source retrieved | median latency s | mean calls |",
              "|---|---|---|---|---|---|---|---|"]
    for t in tiers:
        for s_ in systems:
            m = by_tier[(s_, t)]
            lines.append(f"| {t} | {s_} | {m['n']} | {fmt(m['correct (yes)'])} | {fmt(m['faithful'])} | "
                         f"{fmt(m['gold source retrieved'])} | {m['median latency s']:.1f} | {m['mean LLM calls']:.1f} |")
    lines += ["", "## By category", "",
              "| category | system | n | correct (yes) | faithful | gold source retrieved | median latency s | mean calls |",
              "|---|---|---|---|---|---|---|---|"]
    for c in cats:
        for s in systems:
            m = by_cat[(s, c)]
            lines.append(f"| {c} | {s} | {m['n']} | {fmt(m['correct (yes)'])} | {fmt(m['faithful'])} | "
                         f"{fmt(m['gold source retrieved'])} | {m['median latency s']:.1f} | {m['mean LLM calls']:.1f} |")
    (RESULTS_DIR / f"{run_id}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (RESULTS_DIR / f"{run_id}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope", "system", *cols])
        for s in systems:
            w.writerow(["overall", s, *[by_system[s][c] for c in cols]])
        for (s, c), m in by_cat.items():
            w.writerow([c, s, *[m[k] for k in cols]])
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    setup_logging()
    if not a.summary_only:
        score_rows(a.run_id, a.resume)
    summarise(a.run_id)


if __name__ == "__main__":
    try:
        main()
    except DailyQuotaExceeded as exc:
        raise SystemExit(f"\nStopped: {exc}. Re-run with --resume after the reset; scored rows are kept.")
