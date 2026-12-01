"""Part 7 — Benchmark every system on the same questions with the same generator.

    python -m kb.benchmark                              # all systems, all questions
    python -m kb.benchmark --systems flat,agentic --ids q01,q11
    python -m kb.benchmark --report                     # only rebuild out/benchmark.md

Metrics per (question, system): judged accuracy (0 / 0.5 / 1), gold-page recall of the pages
the system put in front of the generator, latency, tokens, cost. Indexing cost (wiki, graph)
comes from out/index_costs.json. Results are appended to out/bench_results.jsonl, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

from . import config, llm

RESULTS = config.OUT / "bench_results.jsonl"
REPORT = config.OUT / "benchmark.md"
ABSTAIN = "the documentation does not cover this"


def _systems() -> dict:
    from . import agentic_rag, compile_wiki, flat_rag, graph_rag
    return {
        "closed_book": flat_rag.closed_book,
        "flat": flat_rag.answer,
        "agentic": agentic_rag.answer,
        "wiki": compile_wiki.answer,
        "graph": graph_rag.answer,
        "hybrid": lambda q: graph_rag.answer(q, hybrid=True),
    }


def load_questions() -> list[dict]:
    return json.loads((config.DATA / "questions.json").read_text())


# --------------------------------------------------------------------------- metrics
def page_recall(pages: list[str], gold: list[str]) -> float | None:
    """Fraction of gold pages that appear in `pages`. None when there are no gold pages
    (unanswerable questions), so they do not distort the average."""
    if not gold:
        return None
    gset = set(gold)
    return len(set(pages) & gset) / len(gset)


JUDGE_SYSTEM = """You grade answers about a software SDK against a reference answer.
Reply with one JSON object: {"score": 0 | 0.5 | 1, "reason": "<one sentence>"}.
1   = all key facts of the reference are present and nothing contradicts it.
0.5 = partially correct: some key facts missing, or correct but hedged with a wrong extra claim.
0   = wrong, mostly missing, or invented.
Special cases:
- If the reference says the docs do not cover the question, score 1 only if the answer declines or
  says the docs do not cover it; any concrete invented answer scores 0.
- If the reference describes a CONTRADICTION between pages, score 1 only if the answer points out
  the contradiction; an answer that confidently picks one side scores 0.5.
Ignore citation format and wording."""


def judge(q: dict, answer: str) -> dict:
    """LLM-as-judge on the strong tier. Returns {"score": float in {0, 0.5, 1}, "reason": str}.
    Shortcut without an LLM call: for an unanswerable question, an answer containing ABSTAIN
    scores 1. Clamp anything unexpected to the nearest allowed value."""
    if q.get("type") == "unanswerable" and ABSTAIN in answer.lower():
        return {"score": 1.0, "reason": "Abstained on unanswerable question."}
    expected = "; ".join(q["expected"]) if isinstance(q["expected"], list) else str(q["expected"])
    prompt = f"Question ({q.get('type', '')}): {q['question']}\n\nReference answer: {expected}\n\nCandidate answer: {answer}"
    raw = llm.chat(prompt, system=JUDGE_SYSTEM, tier="strong", max_tokens=300)
    parsed = llm.parse_json(raw, default={})
    if not isinstance(parsed, dict) or "score" not in parsed:
        return {"score": 0.0, "reason": "Could not parse judge output."}
    try:
        val = float(parsed["score"])
    except (TypeError, ValueError):
        val = 0.0
    score = min((0.0, 0.5, 1.0), key=lambda x: abs(x - val))
    return {"score": score, "reason": str(parsed.get("reason", ""))}


# --------------------------------------------------------------------------- run
def run_one(system: str, fn, q: dict) -> dict:
    """Run one system on one question, measuring only the system (judge usage excluded)."""
    llm.reset_usage()
    t0 = time.perf_counter()
    try:
        out = fn(q["question"])
        error = None
    except Exception as e:                                   # a broken system must not kill the run
        out, error = {"answer": "", "pages": []}, f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - t0
    u = llm.reset_usage()
    verdict = judge(q, out["answer"]) if not error else {"score": 0.0, "reason": error}
    llm.reset_usage()
    return {"id": q["id"], "type": q["type"], "system": system, "answer": out["answer"],
            "pages": out.get("pages", []), "recall": page_recall(out.get("pages", []), q["gold_pages"]),
            "score": verdict["score"], "reason": verdict["reason"], "error": error,
            "latency_s": round(latency, 2), "llm_seconds": round(u.seconds, 2), "calls": u.calls,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cost_usd": round(u.cost_usd(), 5),
            # USD per 1M tokens (in, out) for the tiers this run used, so the report states the
            # prices the cost was computed with rather than whatever .env holds at report time.
            "price": {t: list(config.PRICE[t]) for t, (tin, tout) in u.by_tier.items() if tin or tout},
            "steps": out.get("steps"),
            "context_tokens": out.get("context_tokens")}


def run(systems: list[str], ids: list[str] | None = None) -> None:
    table = _systems()
    unknown = set(systems) - set(table)
    if unknown:
        raise SystemExit(f"unknown systems: {sorted(unknown)}; choose from {sorted(table)}")
    questions = [q for q in load_questions() if not ids or q["id"] in ids]
    done = set()
    if RESULTS.exists():
        done = {(r["system"], r["id"]) for r in map(json.loads, RESULTS.read_text().splitlines())}
    jobs = [(s, q) for s in systems for q in questions if (s, q["id"]) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {RESULTS.name}), {config.WORKERS} workers")
    with RESULTS.open("a") as f:
        for i, row in enumerate(llm.imap(lambda job: run_one(job[0], table[job[0]], job[1]), jobs), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  [{i}/{len(jobs)}] {row['system']:11s} {row['id']} score={row['score']} "
                  f"recall={row['recall']} {row['latency_s']}s" + (f"  ERROR {row['error']}" if row["error"] else ""))


# --------------------------------------------------------------------------- report
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _fmt(x, pct=False, nd=2):
    if x is None:
        return "–"
    return f"{100 * x:.0f}%" if pct else f"{x:.{nd}f}"


def _price_line(rows) -> str:
    """One line naming the prices the rows were costed at; flags tiers priced inconsistently."""
    seen = defaultdict(set)
    for r in rows:
        if "price" not in r:
            seen["?"].add(None)
        for tier, p in (r.get("price") or {}).items():
            seen[tier].add(None if p is None else tuple(p))
    parts = []
    for tier in ("strong", "fast"):
        if tier in seen:
            vals = sorted(("not recorded" if v is None else f"{v[0]:g} / {v[1]:g}") for v in seen[tier])
            parts.append(f"{tier} {' and '.join(vals)}" + (" (MIXED: costs not comparable)" if len(vals) > 1 else ""))
    line = "prices (USD per 1M tokens in / out, as recorded per row): " + (" · ".join(parts) or "none")
    if "?" in seen:
        line += " · some rows have no recorded price"
    return line


def report() -> str:
    if not RESULTS.exists():
        raise SystemExit("no results yet: run `python -m kb.benchmark` first")
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    latest = {(r["system"], r["id"]): r for r in rows}          # last run wins
    by_sys = defaultdict(list)
    for r in latest.values():
        by_sys[r["system"]].append(r)
    order = [s for s in ["closed_book", "flat", "agentic", "wiki", "graph", "hybrid"] if s in by_sys]
    types = sorted({r["type"] for r in latest.values()})
    lines = ["# Benchmark results", "",
             f"{len({r['id'] for r in latest.values()})} questions · generator = MODEL_STRONG "
             f"(`{config.MODEL_STRONG}`) · judge = same model, judge cost excluded", "",
             _price_line(latest.values()), "",
             "| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |",
             "|---|---|---|---|---|---|---|---|"]
    for s in order:
        rs = by_sys[s]
        lines.append(f"| {s} | {_fmt(_mean(r['score'] for r in rs), True)} | {_fmt(_mean(r['recall'] for r in rs), True)} "
                     f"| {_fmt(_mean(max(r['latency_s'], r['llm_seconds']) for r in rs))} | {_fmt(_mean(r['calls'] for r in rs), nd=1)} "
                     f"| {_fmt(_mean(r['input_tokens'] for r in rs), nd=0)} / {_fmt(_mean(r['output_tokens'] for r in rs), nd=0)} "
                     f"| {_fmt(_mean(r['cost_usd'] for r in rs), nd=4)} | {sum(bool(r['error']) for r in rs)} |")
    lines += ["", "## Accuracy by question type", "", "| type | " + " | ".join(order) + " |",
              "|---|" + "---|" * len(order)]
    for t in types:
        cells = [_fmt(_mean(r["score"] for r in by_sys[s] if r["type"] == t), True) for s in order]
        n = len({r["id"] for r in latest.values() if r["type"] == t})
        lines.append(f"| {t} (n={n}) | " + " | ".join(cells) + " |")
    costs_path = config.OUT / "index_costs.json"
    if costs_path.exists():
        costs = json.loads(costs_path.read_text())
        lines += ["", "## One-off indexing cost", "", "| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |",
                  "|---|---|---|---|---|"]
        for name, c in costs.items():
            lines.append(f"| {name} | {c.get('calls')} | {c.get('input_tokens')} / {c.get('output_tokens')} "
                         f"| {c.get('llm_seconds')} | {c.get('cost_usd')} |")
    lines += ["", "## Per-question scores", "", "| id | type | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for qid in sorted({r["id"] for r in latest.values()}):
        typ = next(r["type"] for r in latest.values() if r["id"] == qid)
        lines.append(f"| {qid} | {typ} | " + " | ".join(_fmt(latest.get((s, qid), {}).get("score"), nd=1) for s in order) + " |")
    lines += ["", "Prices come from PRICE_* in .env at run time (placeholders unless you set them); "
              "indexing cost is priced when the index is built. "
              "Latency = max(wall time, recorded LLM time): cache hits replay the original call latency."]
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="closed_book,flat,agentic,wiki,graph,hybrid")
    ap.add_argument("--ids", help="comma-separated question ids, e.g. q01,q11")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    args = ap.parse_args()
    if not args.report:
        run(args.systems.split(","), args.ids.split(",") if args.ids else None)
    print(report())
