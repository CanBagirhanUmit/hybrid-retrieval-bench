"""Evaluate the BM25 baseline on one dataset split."""

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from retrieval_bench.config import load_config
from retrieval_bench.data.loader import load_processed
from retrieval_bench.data.validation import validate_dataset
from retrieval_bench.eval.metrics import evaluate_run
from retrieval_bench.retrievers.base import benchmark_latency
from retrieval_bench.retrievers.bm25 import BM25Retriever, corpus_fingerprint

ROOT = Path(__file__).resolve().parents[1]
HEADLINE_METRICS = ("ndcg@10", "mrr@10", "recall@10", "recall@50")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--no-stemming", action="store_true", help="ablation: disable the stemmer")
    parser.add_argument("--rebuild", action="store_true", help="ignore a saved index")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.dataset not in config.datasets:
        parser.error(f"unknown dataset; configured: {sorted(config.datasets)}")
    if missing := {10, 50} - set(config.evaluation.k_values):
        parser.error(f"evaluation.k_values must include {sorted(missing)}")
    bm25_config = config.bm25
    system = "bm25"
    if args.no_stemming:
        bm25_config = bm25_config.model_copy(update={"stemmer": None})
        system = "bm25-nostem"

    source = config.datasets[args.dataset]
    dataset = load_processed(source, ROOT / "data" / "processed" / args.dataset)
    if args.split not in dataset.qrels:
        parser.error(f"{args.dataset} has no {args.split} split; use {sorted(dataset.qrels)}")
    validate_dataset(dataset).raise_if_failed()

    # Load the saved index only if it was built from this corpus with these settings.
    index_dir = ROOT / "artifacts" / "indexes" / args.dataset / system
    doc_ids, texts = dataset.doc_ids(), dataset.doc_texts()
    fingerprint = corpus_fingerprint(doc_ids, texts)
    build_seconds = None
    if args.rebuild or not BM25Retriever.is_current(index_dir, bm25_config, fingerprint):
        retriever = BM25Retriever(bm25_config)
        start = time.perf_counter()
        retriever.index(doc_ids, texts)
        build_seconds = time.perf_counter() - start
        retriever.save(index_dir)
    retriever = BM25Retriever.load(index_dir)

    depth = config.evaluation.run_depth
    query_ids, queries = dataset.evaluation_queries(args.split)
    rankings = retriever.retrieve_batch(queries, depth, show_progress=True)
    run = dict(zip(query_ids, rankings, strict=True))
    result = evaluate_run(run, dataset.qrels_dict(args.split), config.evaluation.k_values)
    latency = benchmark_latency(retriever, queries, depth, config.latency.warmup_queries)
    ram_bytes = retriever.memory_footprint_bytes()
    disk_bytes = sum(f.stat().st_size for f in index_dir.iterdir() if f.is_file())

    output = {
        "summary": {
            "system": system,
            "dataset": args.dataset,
            "split": args.split,
            "n_docs": len(doc_ids),
            "n_queries": len(query_ids),
            "metrics": result.aggregate,
            "latency": asdict(latency),
            "index": {
                "ram_bytes": ram_bytes,
                "disk_bytes": disk_bytes,
                "build_seconds": build_seconds,  # null when a saved index was reused
            },
        },
        "provenance": {
            "bm25": bm25_config.model_dump(),
            "source": source.model_dump(),
            "corpus_sha256": fingerprint,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "packages": {p: version(p) for p in ("bm25s", "numpy", "PyStemmer")},
        },
        "per_query": result.per_query,
        "run": run,
    }
    output_path = ROOT / "artifacts" / "runs" / args.dataset / args.split / f"{system}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output), encoding="utf-8")

    print(f"{system} on {args.dataset}/{args.split}: {len(query_ids)} queries, {len(doc_ids)} docs")
    for name in HEADLINE_METRICS:
        print(f"  {name:<10} {result.aggregate[name]:.4f}")
    print(f"  latency    p50 {latency.p50_ms:.2f} ms, p95 {latency.p95_ms:.2f} ms (k={depth})")
    print(f"  index      RAM {ram_bytes / 2**20:.1f} MiB, disk {disk_bytes / 2**20:.1f} MiB")
    print(f"  written to {output_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
