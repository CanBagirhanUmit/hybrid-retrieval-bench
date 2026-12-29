"""Evaluate retrieval systems from the config on one dataset split."""

import argparse
import json
import platform
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from retrieval_bench.config import ExperimentConfig, SystemConfig, load_config
from retrieval_bench.data.loader import RetrievalDataset, load_processed
from retrieval_bench.data.validation import validate_dataset
from retrieval_bench.eval.metrics import evaluate_run
from retrieval_bench.retrievers.base import (
    Retriever,
    Searcher,
    benchmark_latency,
    corpus_fingerprint,
)
from retrieval_bench.retrievers.bm25 import BM25Retriever
from retrieval_bench.retrievers.dense import DenseRetriever, TextEncoder
from retrieval_bench.retrievers.hybrid import (
    HybridRetriever,
    best_alpha,
    linear_fusion,
    rrf_fusion,
    sweep_alpha,
)
from retrieval_bench.retrievers.reranker import CrossEncoder, RerankingRetriever
from retrieval_bench.retrievers.torch_utils import (
    peak_vram_bytes,
    release_cuda_memory,
    reset_peak_vram,
    resolve_device,
    synchronize,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"
SWEEP_FILE = "hybrid_linear_sweep.json"
PACKAGES = ("bm25s", "numpy", "PyStemmer", "torch", "transformers", "tokenizers")
MIB = 2**20


@dataclass(frozen=True)
class Corpus:
    """A validated dataset with the derived values every system needs."""

    dataset: RetrievalDataset
    doc_ids: list[str]
    texts: list[str]
    fingerprint: str

    @classmethod
    def load(cls, name: str, config: ExperimentConfig) -> "Corpus":
        dataset = load_processed(config.datasets[name], ROOT / "data" / "processed" / name)
        validate_dataset(dataset).raise_if_failed()
        doc_ids, texts = dataset.doc_ids(), dataset.doc_texts()
        return cls(dataset, doc_ids, texts, corpus_fingerprint(doc_ids, texts))

    def index_dir(self, key: str) -> Path:
        return ROOT / "artifacts" / "indexes" / self.dataset.name / key


class IndexStore:
    """Loads saved indexes, building the missing, stale or explicitly rebuilt ones."""

    def __init__(self, config: ExperimentConfig, device: torch.device, rebuild: bool) -> None:
        self.config = config
        self.device = device
        self.rebuild = rebuild
        self.built: set[Path] = set()  # indexes built by this process

    def _must_build(self, directory: Path, is_current: bool) -> bool:
        return directory not in self.built and (self.rebuild or not is_current)

    def bm25(self, corpus: Corpus) -> BM25Retriever:
        directory = corpus.index_dir("bm25")
        current = BM25Retriever.is_current(directory, self.config.bm25, corpus.fingerprint)
        if self._must_build(directory, current):
            retriever = BM25Retriever(self.config.bm25)
            retriever.index(corpus.doc_ids, corpus.texts)
            retriever.save(directory)
            self.built.add(directory)
        return BM25Retriever.load(directory)

    def dense(self, key: str, corpus: Corpus) -> DenseRetriever:
        directory = corpus.index_dir(key)
        model_config = self.config.dense[key]
        encoder = TextEncoder.from_config(model_config, self.device)
        current = DenseRetriever.is_current(directory, model_config, corpus.fingerprint)
        if self._must_build(directory, current):
            retriever = DenseRetriever(encoder)
            retriever.index(corpus.doc_ids, corpus.texts, show_progress=True)
            retriever.save(directory)
            self.built.add(directory)
            del retriever
            release_cuda_memory()
        return DenseRetriever.load(directory, encoder)


def select_alpha(
    config: ExperimentConfig, dense_key: str, store: IndexStore, retune: bool
) -> dict[str, Any]:
    """Tune the linear fusion weight on the configured validation split, or reuse a saved sweep.

    This is the only place that chooses alpha, and it never sees the split being evaluated
    unless that split is the tuning split itself.
    """
    linear = config.fusion.linear
    corpus = Corpus.load(linear.tune_dataset, config)
    inputs = {
        "dataset": linear.tune_dataset,
        "split": linear.tune_split,
        "metric": linear.metric,
        "alpha_grid": list(linear.alpha_grid),
        "candidates": config.fusion.candidates,
        "bm25": config.bm25.model_dump(),
        "dense": config.dense[dense_key].model_dump(),
        "corpus_sha256": corpus.fingerprint,
    }
    path = RUNS / linear.tune_dataset / linear.tune_split / SWEEP_FILE
    if path.exists() and not retune:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["inputs"] == inputs:
            return saved

    print(f"tuning alpha on {linear.tune_dataset}/{linear.tune_split}")
    query_ids, queries = corpus.dataset.evaluation_queries(linear.tune_split)
    runs = [
        dict(zip(query_ids, r.retrieve_batch(queries, config.fusion.candidates, True), strict=True))
        for r in (store.bm25(corpus), store.dense(dense_key, corpus))
    ]
    sweep = sweep_alpha(
        *runs,
        corpus.dataset.qrels_dict(linear.tune_split),
        linear.alpha_grid,
        config.evaluation.k_values,
    )
    result = {
        "best_alpha": best_alpha(sweep, linear.metric),
        "n_queries": len(query_ids),
        "inputs": inputs,
        "sweep": sweep,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def describe_alpha(config: ExperimentConfig, alpha: float, dataset: str, split: str) -> dict:
    linear = config.fusion.linear
    if dataset != linear.tune_dataset:
        transfer = "out-of-domain"
    elif split != linear.tune_split:
        transfer = "in-domain held-out"
    else:
        transfer = "tuning split, optimistic"
    return {
        "alpha": alpha,
        "alpha_tuned_on": f"{linear.tune_dataset}/{linear.tune_split}",
        "alpha_transfer": transfer,
    }


def percentiles_ms(seconds: np.ndarray, prefix: str) -> dict[str, float]:
    p50, p95 = np.percentile(seconds, [50, 95]) * 1000
    return {f"{prefix}_p50_ms": float(p50), f"{prefix}_p95_ms": float(p95)}


def run_system(
    name: str,
    config: ExperimentConfig,
    corpus: Corpus,
    split: str,
    store: IndexStore,
    fusion_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one system, evaluate it, time it, and write its run file."""
    system: SystemConfig = config.systems[name]
    device = store.device
    uses_gpu = device.type == "cuda" and (system.dense is not None or system.rerank)

    # Retrievers with an index of their own, by index directory name.
    parts: dict[str, Retriever] = {}
    if system.lexical:
        parts["bm25"] = store.bm25(corpus)
    if system.dense is not None:
        parts[system.dense] = store.dense(system.dense, corpus)
    searcher: Searcher
    if system.fusion is None:
        (searcher,) = parts.values()
    else:
        fusion = (
            partial(rrf_fusion, rrf_k=config.fusion.rrf_k)
            if system.fusion == "rrf"
            else partial(linear_fusion, alpha=fusion_info["alpha"])
        )
        searcher = HybridRetriever(*parts.values(), fusion, config.fusion.candidates)
    if system.rerank:
        searcher = RerankingRetriever(
            searcher,
            CrossEncoder.from_config(config.reranker, device),
            dict(zip(corpus.doc_ids, corpus.texts, strict=True)),
        )

    depth = config.evaluation.run_depth
    query_ids, queries = corpus.dataset.evaluation_queries(split)
    reset_peak_vram(device)
    rankings = searcher.retrieve_batch(queries, depth, show_progress=True)
    run = dict(zip(query_ids, rankings, strict=True))
    result = evaluate_run(run, corpus.dataset.qrels_dict(split), config.evaluation.k_values)
    latency = benchmark_latency(
        searcher,
        queries,
        depth,
        config.latency.warmup_queries,
        partial(synchronize, device) if uses_gpu else lambda: None,
    )
    query_peak = peak_vram_bytes(device) if uses_gpu else 0

    directories = [corpus.index_dir(key) for key in parts]
    index_peak = max(getattr(part, "build_peak_vram_bytes", None) or 0 for part in parts.values())
    build_seconds = [part.build_seconds for part in parts.values()]
    index_time = None if None in build_seconds else sum(build_seconds)
    hardware = {
        "device": device.type if uses_gpu else "cpu",
        "gpu": torch.cuda.get_device_name(device) if uses_gpu else None,
        "peak_vram_mb": max(index_peak, query_peak) / MIB,
        "index_peak_vram_mb": index_peak / MIB,
        "query_peak_vram_mb": query_peak / MIB,
        # Measured when each index was built, which may have been in an earlier run.
        "index_time_sec": index_time,
    }
    if isinstance(searcher, RerankingRetriever):
        stages = np.array(searcher.stage_seconds[-latency.n_queries :])
        hardware |= percentiles_ms(stages[:, 0], "stage1") | percentiles_ms(stages[:, 1], "stage2")

    summary = {
        "system": name,
        "dataset": corpus.dataset.name,
        "split": split,
        "n_docs": len(corpus.doc_ids),
        "n_queries": len(query_ids),
        "metrics": result.aggregate,
        "latency": asdict(latency),
        "index": {
            "ram_bytes": searcher.memory_footprint_bytes(),
            "disk_bytes": sum(f.stat().st_size for d in directories for f in d.iterdir()),
            # null when a saved index was reused
            "build_seconds": index_time if store.built.issuperset(directories) else None,
        },
        "hardware": hardware,
    }
    provenance = {
        "bm25": config.bm25.model_dump() if system.lexical else None,
        "dense": config.dense[system.dense].model_dump() if system.dense else None,
        "fusion": dict(fusion_info) if system.fusion else None,
        "reranker": config.reranker.model_dump() if system.rerank else None,
        "source": config.datasets[corpus.dataset.name].model_dump(),
        "corpus_sha256": corpus.fingerprint,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {p: version(p) for p in PACKAGES},
        "cuda": torch.version.cuda if uses_gpu else None,
    }
    path = RUNS / corpus.dataset.name / split / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "summary": summary,
        "provenance": provenance,
        "per_query": result.per_query,
        "run": run,
    }
    path.write_text(json.dumps(output), encoding="utf-8")
    return summary


def print_table(summaries: list[dict[str, Any]]) -> None:
    print(
        f"\n{'system':<28}{'ndcg@10':>9}{'mrr@10':>9}{'r@10':>8}{'r@50':>8}{'p50 ms':>9}"
        f"{'p95 ms':>9}{'index MiB':>11}{'VRAM MiB':>10}{'index s':>9}"
    )
    for s in summaries:
        m, hw = s["metrics"], s["hardware"]
        seconds = "n/a" if hw["index_time_sec"] is None else f"{hw['index_time_sec']:.1f}"
        print(
            f"{s['system']:<28}{m['ndcg@10']:>9.4f}{m['mrr@10']:>9.4f}{m['recall@10']:>8.4f}"
            f"{m['recall@50']:>8.4f}{s['latency']['p50_ms']:>9.2f}{s['latency']['p95_ms']:>9.2f}"
            f"{s['index']['ram_bytes'] / MIB:>11.1f}{hw['peak_vram_mb']:>10.0f}{seconds:>9}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--dataset", choices=["scifact", "fiqa"], required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--systems", nargs="+", metavar="SYSTEM", help="names from the config")
    selection.add_argument("--all", action="store_true", help="every system in the config")
    parser.add_argument("--rebuild", action="store_true", help="ignore saved indexes and sweeps")
    parser.add_argument("--device", help="default: cuda if available, else cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    names = list(config.systems) if args.all else args.systems
    if unknown := set(names) - set(config.systems):
        parser.error(f"unknown systems {sorted(unknown)}; configured: {sorted(config.systems)}")
    if missing := {10, 50} - set(config.evaluation.k_values):
        parser.error(f"evaluation.k_values must include {sorted(missing)}")
    corpus = Corpus.load(args.dataset, config)
    if args.split not in corpus.dataset.qrels:
        parser.error(
            f"{args.dataset} has no {args.split} split; use {sorted(corpus.dataset.qrels)}"
        )

    store = IndexStore(config, resolve_device(args.device), args.rebuild)
    summaries = []
    for name in names:
        system = config.systems[name]
        fusion_info: dict[str, Any] = {
            "method": system.fusion,
            "candidates": config.fusion.candidates,
        }
        if system.fusion == "rrf":
            fusion_info["rrf_k"] = config.fusion.rrf_k
        elif system.fusion == "linear":
            alpha = select_alpha(config, system.dense, store, args.rebuild)["best_alpha"]
            fusion_info |= describe_alpha(config, alpha, args.dataset, args.split)
        release_cuda_memory()
        print(f"{name} on {args.dataset}/{args.split}")
        summaries.append(run_system(name, config, corpus, args.split, store, fusion_info))
        release_cuda_memory()
    print_table(summaries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
