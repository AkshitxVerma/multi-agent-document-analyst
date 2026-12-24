"""Command line: ingest, ask, eval, provision-index."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

from .config import get_settings
from .factory import build_embedder, build_graph, build_llm, build_store
from .tracing import Trace


def cmd_ingest(args: argparse.Namespace) -> None:
    from .ingest import ingest

    s = get_settings()
    stats = ingest(args.path, build_embedder(s), build_store(s), s.chunk_size, s.chunk_overlap)
    print(json.dumps(stats))


def cmd_ask(args: argparse.Namespace) -> None:
    s = get_settings()
    graph = build_graph(s)
    trace = Trace()
    res = graph.ask(args.question, top_k=args.top_k, self_check=False if args.no_self_check else None, trace=trace)
    if args.json:
        res.pop("documents", None)
        print(json.dumps({**res, "trace": trace.summary()}, indent=2, default=str))
        return
    print(res["answer"], "\n")
    for c in res["citations"]:
        print(f"  [{c['index']}] {c['title']} ({c['doc_id']}, score={c['score']})")
    t = trace.summary()
    print(
        f"\nroute={res['route']} verified={res['verified']} revisions={res['revisions']} "
        f"latency={t['total_latency_ms']}ms tokens={t['input_tokens']}/{t['output_tokens']} cost=${t['cost_usd']}"
    )
    print("steps:", ", ".join(f"{k}={v}ms" for k, v in t["latency_ms_by_step"].items()))


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import load_dataset, markdown_report, run_eval, run_paired, save_results

    s = get_settings()
    graph = build_graph(s)
    judge = build_llm(s)
    items = load_dataset(args.dataset)[: args.limit or None]
    modes = [False, True] if args.compare else [s.self_check_enabled if args.self_check is None else args.self_check == "on"]
    if args.progress:
        runs = run_paired(graph, judge, s, items, modes, args.progress, args.concurrency,
                          log=lambda m: print(m, file=sys.stderr, flush=True))
    else:
        runs = []
        for mode in modes:
            print(f"running {len(items)} questions with self-check {'ON' if mode else 'OFF'} ...", file=sys.stderr)
            runs.append(run_eval(graph, judge, s, items, self_check=mode, concurrency=args.concurrency))
    real = s.backend in ("vertex", "gemini_api")
    meta = {
        "dataset": args.dataset,
        "backend": s.backend,
        "answer_model": s.answer_model if real else "fake (offline heuristic — numbers not meaningful)",
        "critic_model": s.critic_model if real else "fake",
        "judge_model": s.judge_model if real else "fake",
        "top_k": s.top_k,
        "embedding_model": s.embedding_model if real else "hash (offline)",
        "router_model": s.router_model if real else "fake",
        "note": args.note,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    json_path, md_path = save_results(runs, meta, args.out)
    print(markdown_report(runs, meta))
    print(f"saved {json_path}\nsaved {md_path}", file=sys.stderr)


def cmd_provision_index(args: argparse.Namespace) -> None:
    """Create a stream-update Vector Search index + public endpoint and deploy it (takes ~20-40 min)."""
    from google.cloud import aiplatform

    s = get_settings()
    aiplatform.init(project=s.project, location=s.location)
    index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
        display_name=args.name,
        dimensions=s.embedding_dim,
        approximate_neighbors_count=50,
        distance_measure_type="DOT_PRODUCT_DISTANCE",
        feature_norm_type="UNIT_L2_NORM",
        index_update_method="STREAM_UPDATE",
        description="docanalyst chunk embeddings",
    )
    print(f"index: {index.resource_name}", file=sys.stderr)
    endpoint = aiplatform.MatchingEngineIndexEndpoint.create(display_name=f"{args.name}-endpoint", public_endpoint_enabled=True)
    print(f"endpoint: {endpoint.resource_name}", file=sys.stderr)
    endpoint.deploy_index(
        index=index,
        deployed_index_id=s.deployed_index_id,
        machine_type=args.machine_type,
        min_replica_count=1,
        max_replica_count=args.max_replicas,
    )
    print(json.dumps({
        "VECTOR_INDEX_ID": index.resource_name,
        "VECTOR_INDEX_ENDPOINT_ID": endpoint.resource_name,
        "VECTOR_DEPLOYED_INDEX_ID": s.deployed_index_id,
    }, indent=2))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="docanalyst")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("ingest", help="chunk + embed + index documents from a folder, file or gs:// prefix")
    sp.add_argument("path")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("ask", help="ask one question through the agent graph")
    sp.add_argument("question")
    sp.add_argument("--top-k", type=int)
    sp.add_argument("--no-self-check", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_ask)

    sp = sub.add_parser("eval", help="run the labelled evaluation set")
    sp.add_argument("--dataset", default="eval/dataset.jsonl")
    sp.add_argument("--out", default="eval/results")
    sp.add_argument("--compare", action="store_true", help="run with self-check OFF and ON and report deltas")
    sp.add_argument("--self-check", choices=["on", "off"])
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--concurrency", type=int, default=4)
    sp.add_argument("--progress", help="JSONL file: run modes back to back per question, save as it goes, resume if re-run")
    sp.add_argument("--note", default="", help="free-text note added to the report header")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("provision-index", help="create + deploy a Vertex AI Vector Search index")
    sp.add_argument("--name", default="docanalyst-index")
    sp.add_argument("--machine-type", default="e2-standard-2")
    sp.add_argument("--max-replicas", type=int, default=2)
    sp.set_defaults(func=cmd_provision_index)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
