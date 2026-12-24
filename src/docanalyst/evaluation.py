"""Offline evaluation over a labelled question set.

Per question:
  - retrieval_hit   : an expected source document is among the retrieved chunks (answerable questions)
  - correctness     : LLM judge vs the human reference answer (0 / 0.5 / 1)
  - faithfulness    : LLM judge — fraction of answer claims supported by the retrieved context
  - route_correct   : router picked the labelled route
  - latency / tokens / tokens-per-sec / cost from the request trace

`--compare` runs the set with self-check off and on and reports the deltas, which is
how you measure what the self-check agent buys you in faithfulness vs. latency/cost.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from . import prompts as P
from .config import Settings
from .graph import DocAnalystGraph
from .llm import LLM, QuotaExhausted
from .schemas import JudgeVerdict
from .tracing import Trace


@dataclass
class EvalItem:
    id: str
    question: str
    reference_answer: str
    category: str
    expected_route: str = "retrieve"
    expected_sources: list[str] | None = None


def load_dataset(path: str) -> list[EvalItem]:
    with open(path) as f:
        return [EvalItem(**json.loads(line)) for line in f if line.strip()]


def _judge(llm: LLM, settings: Settings, task: str, system: str, prompt: str, inputs: dict) -> float:
    v: JudgeVerdict = llm.structured(
        task=task, model=settings.judge_model, system=system, prompt=prompt, schema=JudgeVerdict, inputs=inputs
    )
    return max(0.0, min(1.0, float(v.score)))


def _score(judge: LLM, settings: Settings, item: EvalItem, answer: str, route: str | None, docs: list[dict], memo: dict) -> tuple[float, float | None]:
    """Judge one answer. `memo` reuses scores when two variants produced the identical answer + context."""
    key = (answer, tuple(d["chunk_id"] for d in docs))
    if key in memo:
        return memo[key]
    correctness = _judge(
        judge, settings, "judge_correctness", P.JUDGE_CORRECTNESS_SYSTEM,
        P.JUDGE_CORRECTNESS_PROMPT.format(question=item.question, reference=item.reference_answer, answer=answer),
        {"question": item.question, "reference": item.reference_answer, "answer": answer},
    )
    faithfulness = None
    if route == "retrieve":
        context = "\n\n".join(d["text"] for d in docs)
        faithfulness = _judge(
            judge, settings, "judge_faithfulness", P.JUDGE_FAITHFULNESS_SYSTEM,
            P.JUDGE_FAITHFULNESS_PROMPT.format(context=context or "(empty)", answer=answer),
            {"context": context, "answer": answer},
        )
    memo[key] = (correctness, faithfulness)
    return memo[key]


def _row(item: EvalItem, res: dict, answer: str, docs: list[dict], verified, revisions: int,
         summary: dict, scores: tuple[float, float | None]) -> dict:
    retrieved = [d["doc_id"] for d in docs]
    return {
        "id": item.id,
        "category": item.category,
        "question": item.question,
        "answer": answer,
        "route": res["route"],
        "route_correct": res["route"] == item.expected_route,
        "verified": verified,
        "revisions": revisions,
        "retrieval_hit": any(s in retrieved for s in item.expected_sources) if item.expected_sources else None,
        "correctness": scores[0],
        "faithfulness": scores[1],
        "latency_ms": summary["total_latency_ms"],
        "throttle_ms": summary.get("throttle_ms", 0.0),
        "latency_ms_by_step": summary["latency_ms_by_step"],
        "input_tokens": summary["input_tokens"],
        "output_tokens": summary["output_tokens"],
        "tokens_per_sec": summary["tokens_per_sec"],
        "cost_usd": summary["cost_usd"],
    }


def evaluate_item(graph: DocAnalystGraph, judge: LLM, settings: Settings, item: EvalItem, self_check: bool) -> dict:
    trace = Trace()
    try:
        res = graph.ask(item.question, self_check=self_check, trace=trace)
    except QuotaExhausted:
        raise  # daily quota gone: stop the run (progress is saved; re-run later to resume)
    except Exception as e:  # keep going; count as failure
        return {"id": item.id, "category": item.category, "error": repr(e)}
    scores = _score(judge, settings, item, res["answer"], res["route"], res["documents"], {})
    return _row(item, res, res["answer"], res["documents"], res["verified"], res["revisions"], trace.summary(), scores)


def evaluate_item_paired(graph: DocAnalystGraph, judge: LLM, settings: Settings, item: EvalItem) -> list[dict]:
    """One self-check-ON run yields both arms. With self-check off the pipeline is exactly
    router -> retriever -> answer, so the OFF arm is the ON run's first draft, costed and timed on that
    prefix of the trace. Both arms start from the identical draft; the only difference is self-check."""
    trace = Trace()
    try:
        res = graph.ask(item.question, self_check=True, trace=trace)
    except QuotaExhausted:
        raise
    except Exception as e:
        err = {"id": item.id, "category": item.category, "error": repr(e)}
        return [err | {"self_check": False}, err | {"self_check": True}]
    memo: dict = {}
    on_scores = _score(judge, settings, item, res["answer"], res["route"], res["documents"], memo)
    on = _row(item, res, res["answer"], res["documents"], res["verified"], res["revisions"], trace.summary(), on_scores)
    first = res.get("first_draft")
    names = [s.name for s in trace.spans]
    if first is None or "answer" not in names:  # direct / refuse routes: self-check never runs
        off = dict(on, verified=None)
    else:
        upto = names.index("answer") + 1
        off_scores = _score(judge, settings, item, first["answer"], res["route"], first["documents"], memo)
        off = _row(item, res, first["answer"], first["documents"], None, 0, trace.summary(upto=upto), off_scores)
    return [off | {"self_check": False}, on | {"self_check": True}]


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 1)
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 1)


def _mean(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    lat = [r["latency_ms"] for r in ok]
    steps: dict[str, list[float]] = {}
    for r in ok:
        for k, v in r["latency_ms_by_step"].items():
            steps.setdefault(k, []).append(v)
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in ok}):
        rs = [r for r in ok if r["category"] == cat]
        by_cat[cat] = {
            "n": len(rs),
            "correctness": _mean([r["correctness"] for r in rs]),
            "faithfulness": _mean([r["faithfulness"] for r in rs]),
        }
    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "correctness": _mean([r["correctness"] for r in ok]),
        "answerable_correctness": _mean([r["correctness"] for r in ok if r["category"] in ("factual", "multi_hop")]),
        # Judge scores a decline as 1.0 against the "not available" reference, so this is the share of
        # unanswerable questions the system correctly refused instead of answering from related text.
        "refusal_accuracy": _mean([r["correctness"] for r in ok if r["category"] == "unanswerable"]),
        "faithfulness": _mean([r["faithfulness"] for r in ok]),
        "retrieval_hit_rate": _mean([r["retrieval_hit"] for r in ok]),
        "route_accuracy": _mean([r["route_correct"] for r in ok]),
        "verified_rate": _mean([r["verified"] for r in ok if r["verified"] is not None]),
        "avg_revisions": _mean([r["revisions"] for r in ok]),
        "latency_p50_ms": _pct(lat, 50),
        "latency_p95_ms": _pct(lat, 95),
        "step_latency_p50_ms": {k: _pct(v, 50) for k, v in steps.items()},
        "tokens_per_sec_mean": _mean([r["tokens_per_sec"] for r in ok]),
        "cost_per_request_usd": _mean([r["cost_usd"] for r in ok]),
        "by_category": by_cat,
    }


def run_eval(
    graph: DocAnalystGraph, judge: LLM, settings: Settings, items: list[EvalItem], self_check: bool, concurrency: int = 4
) -> dict:
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        rows = list(pool.map(lambda it: evaluate_item(graph, judge, settings, it, self_check), items))
    return {"self_check": self_check, "summary": aggregate(rows), "rows": rows}


def run_paired(
    graph: DocAnalystGraph,
    judge: LLM,
    settings: Settings,
    items: list[EvalItem],
    modes: list[bool],
    progress_path: str,
    concurrency: int = 1,
    log=print,
) -> list[dict]:
    """Run every question under each self-check mode back to back, appending each result to a JSONL
    progress file. Re-running with the same file resumes (useful when a free-tier daily quota stops a run).
    Summaries are computed only over questions that succeeded in EVERY mode, so the A/B stays paired."""
    done: dict[tuple[str, bool], dict] = {}
    if os.path.exists(progress_path):
        with open(progress_path) as f:
            for line in f:
                r = json.loads(line)
                if "error" not in r:
                    done[(r["id"], r["self_check"])] = r
    # A question is redone in full unless every mode is cached (paired arms must come from one run).
    todo = [(it, m) for it in items for m in modes if not all((it.id, mm) in done for mm in modes)]
    log(f"{len(done)} results cached in {progress_path}; {len(todo)} to run")

    def record(it: EvalItem, row: dict) -> None:
        m = row["self_check"]
        with open(progress_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        status = "ERROR " + row["error"][:120] if "error" in row else f"correct={row['correctness']} faithful={row['faithfulness']} {row['latency_ms']:.0f}ms"
        log(f"[{it.id} self-check {'ON ' if m else 'OFF'}] {status}")
        if "error" not in row:
            done[(it.id, m)] = row

    paired = sorted(modes) == [False, True]
    if paired:  # one graph run per question gives both arms
        units = list({it.id: it for it, _ in todo}.values())
        work = lambda it: [record(it, r) for r in evaluate_item_paired(graph, judge, settings, it)]
    else:
        units = todo
        work = lambda pair: record(pair[0], evaluate_item(graph, judge, settings, pair[0], pair[1]) | {"self_check": pair[1]})

    os.makedirs(os.path.dirname(progress_path) or ".", exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(work, units))

    complete = [it for it in items if all((it.id, m) in done for m in modes)]
    missing = len(items) - len(complete)
    runs = []
    for m in modes:
        rows = [done[(it.id, m)] for it in complete]
        summary = aggregate(rows) if rows else {"n": 0}
        summary["incomplete_questions"] = missing
        runs.append({"self_check": m, "summary": summary, "rows": rows})
    return runs


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "–"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:,.6f}" if isinstance(v, float) and v < 0.01 else f"{v:,}" if isinstance(v, int) else f"{v:,.1f}"


METRICS = [
    ("Correctness (all)", "correctness", True),
    ("Correctness (answerable)", "answerable_correctness", True),
    ("Refusal accuracy (unanswerable)", "refusal_accuracy", True),
    ("Faithfulness", "faithfulness", True),
    ("Retrieval hit rate", "retrieval_hit_rate", True),
    ("Route accuracy", "route_accuracy", True),
    ("Verified by self-check", "verified_rate", True),
    ("p50 latency (ms)", "latency_p50_ms", False),
    ("p95 latency (ms)", "latency_p95_ms", False),
    ("Output tokens/sec", "tokens_per_sec_mean", False),
    ("Cost / request (USD)", "cost_per_request_usd", False),
]


def markdown_report(runs: list[dict], meta: dict) -> str:
    labels = [f"self-check {'ON' if r['self_check'] else 'OFF'}" for r in runs]
    lines = [
        "# Evaluation report",
        "",
        f"- dataset: `{meta['dataset']}` ({runs[0]['summary']['n']} questions)",
        f"- backend: `{meta['backend']}` · answer model: `{meta['answer_model']}` · judge: `{meta['judge_model']}`",
        f"- run at: {meta['timestamp']}",
        *([f"- **{runs[0]['summary']['incomplete_questions']} question(s) excluded**: they did not complete in every "
           "mode (quota or API errors), so the comparison covers only questions that ran in all modes."]
          if runs[0]["summary"].get("incomplete_questions") else []),
        *([f"- note: {meta['note']}"] if meta.get("note") else []),
        "",
        "| Metric | " + " | ".join(labels) + (" | Δ |" if len(runs) == 2 else ""),
        "|---|" + "---|" * len(runs) + ("---|" if len(runs) == 2 else ""),
    ]
    for name, key, pct in METRICS:
        vals = [r["summary"][key] for r in runs]
        row = f"| {name} | " + " | ".join(_fmt(v, pct) for v in vals) + " |"
        if len(runs) == 2:
            a, b = vals
            if a is None or b is None:
                row += " – |"
            elif pct:
                row += f" {(b - a) * 100:+.1f} pp |"
            else:
                row += f" {((b - a) / a * 100) if a else 0:+.1f}% |"
        lines.append(row)
    for r, label in zip(runs, labels):
        lines += ["", f"## {label}: step latency p50 (ms)", ""]
        lines += [f"- {k}: {v}" for k, v in r["summary"]["step_latency_p50_ms"].items()]
        lines += ["", f"## {label}: by category", "", "| Category | n | Correctness | Faithfulness |", "|---|---|---|---|"]
        for cat, c in r["summary"]["by_category"].items():
            lines.append(f"| {cat} | {c['n']} | {_fmt(c['correctness'], True)} | {_fmt(c['faithfulness'], True)} |")
    return "\n".join(lines) + "\n"


def save_results(runs: list[dict], meta: dict, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    stamp = meta["timestamp"].replace(":", "").replace("-", "")
    json_path = os.path.join(out_dir, f"eval_{stamp}.json")
    md_path = os.path.join(out_dir, f"eval_{stamp}.md")
    with open(json_path, "w") as f:
        json.dump({"meta": meta, "runs": runs}, f, indent=2, default=str)
    with open(md_path, "w") as f:
        f.write(markdown_report(runs, meta))
    return json_path, md_path
