"""Turn saved benchmark runs into the summaries and figures of ``reports/ANALYSIS.md``.

Reads ``artifacts/runs/`` and ``data/processed/`` and writes ``reports/data/*.json`` and
``reports/figures/*.png``. No retrieval model is run. The cross-encoder's tokenizer is needed to
count truncated inputs, and the weight files are opened only to count parameters. Both come from
the local Hugging Face cache after ``run_benchmark.py``.
"""

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator
from safetensors import safe_open
from transformers import AutoTokenizer

from retrieval_bench.config import BM25Config, ExperimentConfig, load_config
from retrieval_bench.data.loader import RetrievalDataset, load_processed
from retrieval_bench.data.validation import validate_dataset
from retrieval_bench.eval.metrics import evaluate_run, ndcg_at_k
from retrieval_bench.eval.significance import (
    PairComparison,
    bootstrap_mean_ci,
    compare_system_pairs,
    holm_bonferroni,
)
from retrieval_bench.eval.slices import (
    content_tokens,
    has_numeric_token,
    median_split,
    relevant_overlaps,
    relevant_ranks,
    select_rank_drops,
    select_wins,
    word_count,
)
from retrieval_bench.retrievers.base import corpus_fingerprint
from retrieval_bench.run_files import MIB, provenance_mismatches, run_hardware

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"

METRIC = "ndcg@10"
SPLITS = (("scifact", "test"), ("fiqa", "validation"), ("fiqa", "test"))
TEST_SPLITS = (("scifact", "test"), ("fiqa", "test"))
TITLES = {"scifact": "SciFact", "fiqa": "FiQA"}

BM25 = "bm25"
SMALL = "dense_bge_small"
BASE = "dense_bge_base"
RRF_SMALL = "hybrid_rrf_bge_small"
RRF = "hybrid_rrf_bge_base"
LINEAR = "hybrid_linear_bge_base"
BM25_RERANK = "bm25_rerank"
RRF_RERANK = "hybrid_rrf_bge_base_rerank"
SYSTEMS = (BM25, SMALL, BASE, RRF_SMALL, RRF, LINEAR, BM25_RERANK, RRF_RERANK)
# Reranked system -> the system whose top 50 it reorders.
FIRST_STAGE = {BM25_RERANK: BM25, RRF_RERANK: RRF}

# (system, baseline). These 13 comparisons form one family per test split.
VS_BM25 = tuple((system, BM25) for system in SYSTEMS if system != BM25)
TARGETED = (
    (BASE, SMALL),
    (RRF, BASE),
    (LINEAR, BASE),
    (BM25_RERANK, SMALL),
    (RRF_RERANK, RRF),
    (RRF_RERANK, LINEAR),
)
# Borderline p-values depend on the resampling, so the families are repeated with more resamples.
SENSITIVITY_RESAMPLES = 50_000
SLICE_PAIRS = ((BASE, BM25), (LINEAR, BASE), (BM25_RERANK, BM25))

PerQuery = dict[str, dict[str, float]]


@dataclass(frozen=True)
class SplitData:
    """One dataset split with the saved runs of every system."""

    dataset: RetrievalDataset
    split: str
    files: dict[str, dict[str, Any]]  # system -> content of its run file

    @property
    def name(self) -> str:
        return self.dataset.name

    @property
    def key(self) -> str:
        return f"{self.name}/{self.split}"

    @cached_property
    def queries(self) -> dict[str, str]:
        return dict(zip(*self.dataset.evaluation_queries(self.split), strict=True))

    @cached_property
    def qrels(self) -> dict[str, dict[str, int]]:
        return self.dataset.qrels_dict(self.split)

    @cached_property
    def texts(self) -> dict[str, str]:
        return dict(zip(self.dataset.doc_ids(), self.dataset.doc_texts(), strict=True))

    @cached_property
    def per_query(self) -> dict[str, PerQuery]:
        return {system: content["per_query"] for system, content in self.files.items()}

    @cached_property
    def rankings(self) -> dict[str, dict[str, list[str]]]:
        return {
            system: {q: [doc_id for doc_id, _ in ranking] for q, ranking in content["run"].items()}
            for system, content in self.files.items()
        }

    @cached_property
    def overlaps(self) -> dict[str, float]:
        config = BM25Config.model_validate(self.files[BM25]["provenance"]["bm25"])
        return relevant_overlaps(self.queries, self.qrels, self.texts, config)

    def scores(self, system: str, metric: str = METRIC) -> dict[str, float]:
        return {q: values[metric] for q, values in self.per_query[system].items()}

    def summary(self, system: str) -> dict[str, Any]:
        return self.files[system]["summary"]


def load_split(
    config: ExperimentConfig, dataset: RetrievalDataset, split: str, fingerprint: str
) -> SplitData:
    """Load every run of a split and check it against the data, the config and its own metrics."""
    files = {}
    for system in SYSTEMS:
        path = RUNS / dataset.name / split / f"{system}.json"
        content = json.loads(path.read_text(encoding="utf-8"))
        provenance, spec = content["provenance"], config.systems[system]
        expected = {
            "corpus_sha256": fingerprint,
            "source": config.datasets[dataset.name].model_dump(),
            "bm25": config.bm25.model_dump() if spec.lexical else None,
            "dense": config.dense[spec.dense].model_dump() if spec.dense else None,
            "reranker": config.reranker.model_dump() if spec.rerank else None,
        }
        if stale := provenance_mismatches(provenance, expected):
            raise ValueError(f"{path} does not match the current data or config: {stale}")
        summary = content["summary"]
        if "hardware" not in summary:
            # Older BM25 runs did not record it. Those always ran on the CPU.
            if spec.dense or spec.rerank:
                raise ValueError(f"{path} has no hardware record; run the benchmark again")
            summary["hardware"] = run_hardware(index_time_sec=summary["index"]["build_seconds"])
        run = {q: [doc_id for doc_id, _ in r] for q, r in content["run"].items()}
        result = evaluate_run(run, dataset.qrels_dict(split), config.evaluation.k_values)
        for metric, value in result.aggregate.items():
            if not math.isclose(value, content["summary"]["metrics"][metric], abs_tol=1e-9):
                raise ValueError(f"{path}: stored {metric} differs from the recomputed value")
        content["per_query"] = result.per_query
        files[system] = content
    return SplitData(dataset, split, files)


# --- statistics ---------------------------------------------------------------------------


def comparison_row(comparison: PairComparison) -> dict[str, Any]:
    result = asdict(comparison.result)
    return {
        "system": comparison.system,
        "baseline": comparison.baseline,
        "metric": comparison.metric,
        "mean_delta": result["mean_delta"],
        "ci95": [result["ci_low"], result["ci_high"]],
        "p_raw": result["p_value"],
        "p_adj": comparison.p_adj,
        "significant": comparison.p_adj < 0.05,
        **{key: result[key] for key in ("wins", "ties", "losses", "n_queries")},
    }


def compare_groups(
    config: ExperimentConfig,
    groups: Mapping[str, tuple[Mapping[str, PerQuery], Sequence[tuple[str, str]], str]],
) -> dict[str, list[dict[str, Any]]]:
    """Compare pairs within each ``{group: (per_query, pairs, metric)}``.

    The Holm-Bonferroni correction runs over all groups together, as one family.
    """
    rows = {
        group: [
            comparison_row(c)
            for c in compare_system_pairs(
                per_query, pairs, metric, config.bootstrap.n_resamples, config.bootstrap.seed
            )
        ]
        for group, (per_query, pairs, metric) in groups.items()
    }
    flat = [row for group in rows.values() for row in group]
    for row, p_adj in zip(flat, holm_bonferroni([row["p_raw"] for row in flat]), strict=True):
        row |= {"p_adj": p_adj, "significant": p_adj < 0.05}
    return rows


def restrict(
    per_query: Mapping[str, PerQuery], query_ids: Iterable[str]
) -> dict[str, dict[str, dict[str, float]]]:
    query_ids = list(query_ids)
    return {system: {q: rows[q] for q in query_ids} for system, rows in per_query.items()}


def significance_summary(
    config: ExperimentConfig, splits: Mapping[str, SplitData]
) -> dict[str, Any]:
    families, sensitivity = {}, {}
    for name, split in TEST_SPLITS:
        data = splits[f"{name}/{split}"]
        rows = compare_groups(
            config,
            {
                "vs_bm25": (data.per_query, VS_BM25, METRIC),
                "targeted": (data.per_query, TARGETED, METRIC),
            },
        )
        families[data.key] = {"family_size": len(VS_BM25) + len(TARGETED), **rows}
        sensitivity[data.key] = [
            {
                "system": c.system,
                "baseline": c.baseline,
                "p_raw": c.result.p_value,
                "p_adj": c.p_adj,
            }
            for c in compare_system_pairs(
                data.per_query,
                [*VS_BM25, *TARGETED],
                METRIC,
                SENSITIVITY_RESAMPLES,
                config.bootstrap.seed,
            )
        ]
    return {
        "method": {
            "test": "paired bootstrap over queries, two-sided",
            "correction": "Holm-Bonferroni within each family",
            "n_resamples": config.bootstrap.n_resamples,
            "seed": config.bootstrap.seed,
            "smallest_possible_p_raw": 2 / (config.bootstrap.n_resamples + 1),
            "delta": "system minus baseline",
        },
        "ndcg@10": families,
        "ndcg@10_resampling_sensitivity": {"n_resamples": SENSITIVITY_RESAMPLES, **sensitivity},
        "encoder_size_recall@50": {
            "family_size": len(TEST_SPLITS),
            **compare_groups(
                config,
                {
                    f"{name}/{split}": (
                        splits[f"{name}/{split}"].per_query,
                        [(BASE, SMALL)],
                        "recall@50",
                    )
                    for name, split in TEST_SPLITS
                },
            ),
        },
    }


# --- benchmark summary --------------------------------------------------------------------


def pareto_frontier(points: Mapping[str, tuple[float, float]]) -> list[str]:
    """Names of non-dominated ``(cost, quality)`` points, cheapest first."""
    frontier, best = [], -math.inf
    for name, (_, quality) in sorted(points.items(), key=lambda p: (p[1][0], -p[1][1], p[0])):
        if quality > best:
            frontier.append(name)
            best = quality
    return frontier


def latency_quality(data: SplitData) -> dict[str, tuple[float, float]]:
    return {
        s: (data.summary(s)["latency"]["p95_ms"], data.summary(s)["metrics"][METRIC])
        for s in SYSTEMS
    }


def system_record(data: SplitData, system: str) -> dict[str, Any]:
    summary = data.summary(system)
    index, hardware = summary["index"], summary["hardware"]
    metrics = ("ndcg@10", "mrr@10", "recall@10", "recall@50", "recall@100")
    record = {
        "metrics": {name: summary["metrics"][name] for name in metrics},
        "latency_ms": {k: summary["latency"][f"{k}_ms"] for k in ("p50", "p95", "mean")},
        "device": hardware["device"],
        "index_ram_mib": index["ram_bytes"] / MIB,
        "index_disk_mib": index["disk_bytes"] / MIB,
        "index_time_sec": hardware["index_time_sec"],
        "index_peak_vram_mib": hardware["index_peak_vram_mb"],
        "query_peak_vram_mib": hardware["query_peak_vram_mb"],
        "max_ranking_length": max(len(r) for r in data.rankings[system].values()),
    }
    if system in FIRST_STAGE:
        record["stage_latency_ms"] = {
            f"{stage}_{p}": hardware[f"{stage}_{p}_ms"]
            for stage in ("stage1", "stage2")
            for p in ("p50", "p95")
        }
    return record


def count_parameters(model: str, revision: str) -> dict[str, Any]:
    """Trainable parameters, from the weight file's header."""
    path = hf_hub_download(model, "model.safetensors", revision=revision)
    with safe_open(path, "np") as weights:
        shapes = {
            name: weights.get_slice(name).get_shape()
            for name in weights.keys()  # noqa: SIM118 (not a mapping)
            if not name.endswith("position_ids")  # an integer buffer
        }
    return {
        "model": model,
        "revision": revision,
        "parameters": sum(math.prod(shape) for shape in shapes.values()),
        "hidden_size": next(
            s[1] for n, s in shapes.items() if n.endswith("word_embeddings.weight")
        ),
    }


def empty_documents_in_rankings(data: SplitData) -> dict[str, int]:
    empty = {doc_id for doc_id, text in data.texts.items() if not text}
    return {
        f"in_any_top{k}": sum(
            len(empty.intersection(ranking[:k]))
            for system in SYSTEMS
            for ranking in data.rankings[system].values()
        )
        for k in (10, 100)
    }


def benchmark_summary(config: ExperimentConfig, splits: Mapping[str, SplitData]) -> dict[str, Any]:
    datasets = {d.dataset.name: d.dataset for d in splits.values()}
    runs = {
        key: {
            "n_queries": len(data.queries),
            "role": "alpha tuning" if data.split == "validation" else "held-out evaluation",
            "systems": {system: system_record(data, system) for system in SYSTEMS},
            "pareto_frontier_p95_ndcg@10": pareto_frontier(latency_quality(data)),
            "empty_documents": empty_documents_in_rankings(data),
        }
        for key, data in splits.items()
    }

    def latency_range(systems: Sequence[str]) -> dict[str, Any]:
        return {
            p: {
                "min_ms": min(
                    r["systems"][s]["latency_ms"][p] for r in runs.values() for s in systems
                ),
                "max_ms": max(
                    r["systems"][s]["latency_ms"][p] for r in runs.values() for s in systems
                ),
            }
            for p in ("p50", "p95")
        }

    encoder_systems = [s for s in SYSTEMS if s != BM25 and s not in FIRST_STAGE]
    provenance = splits["fiqa/test"].files[RRF_RERANK]["provenance"]
    return {
        "configuration": {
            "bm25": config.bm25.model_dump(),
            "fusion": {
                "candidates": config.fusion.candidates,
                "rrf_k": config.fusion.rrf_k,
                "alpha": splits["fiqa/test"].files[LINEAR]["provenance"]["fusion"]["alpha"],
            },
            "reranker_depth": config.reranker.top_k,
            "models": {
                **{k: count_parameters(m.model, m.revision) for k, m in config.dense.items()},
                "reranker": count_parameters(config.reranker.model, config.reranker.revision),
            },
            "gpu": splits["fiqa/test"].summary(RRF_RERANK)["hardware"]["gpu"],
            "software": {k: provenance[k] for k in ("python", "platform", "cuda", "packages")},
        },
        "datasets": {
            name: {
                "source": config.datasets[name].model_dump(),
                "validation": validate_dataset(dataset).model_dump(),
            }
            for name, dataset in datasets.items()
        },
        "runs": runs,
        "latency_regimes_all_splits": {
            "bm25_cpu": latency_range([BM25]),
            "single_encoder_gpu": latency_range([SMALL, BASE]),
            "encoder_and_fusion_gpu": latency_range(encoder_systems),
            "cross_encoder_gpu": latency_range(list(FIRST_STAGE)),
        },
        "derived": {
            key: {
                "relevant_documents_per_query": float(
                    np.mean([sum(s > 0 for s in judged.values()) for judged in data.qrels.values()])
                ),
                "recall@10_base_minus_small": (
                    data.summary(BASE)["metrics"]["recall@10"]
                    - data.summary(SMALL)["metrics"]["recall@10"]
                ),
                "p95_ms_dense_base_minus_rrf_base": (
                    data.summary(BASE)["latency"]["p95_ms"] - data.summary(RRF)["latency"]["p95_ms"]
                ),
            }
            for key, data in splits.items()
        },
        "encoder_size_cost_ratio_base_over_small": {
            key: {
                field: run["systems"][BASE][field] / run["systems"][SMALL][field]
                for field in ("index_ram_mib", "index_time_sec", "query_peak_vram_mib")
            }
            for key, run in runs.items()
        },
    }


def alpha_summary(config: ExperimentConfig, splits: Mapping[str, SplitData]) -> dict[str, Any]:
    path = RUNS / "fiqa" / "validation" / "hybrid_linear_sweep.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    alpha = saved["best_alpha"]
    by_alpha = {row["alpha"]: row[METRIC] for row in saved["sweep"]}
    plateau = {a: v for a, v in by_alpha.items() if 0.7 <= a <= 0.95}

    def evaluation(data: SplitData) -> dict[str, Any]:
        fusion = data.files[LINEAR]["provenance"]["fusion"]
        if fusion["alpha"] != alpha:
            raise ValueError(f"{data.key} was evaluated with alpha {fusion['alpha']}, not {alpha}")
        values = {s: data.summary(s)["metrics"][METRIC] for s in (BM25, BASE, RRF, LINEAR)}
        (row,) = compare_groups(config, {"": (data.per_query, [(LINEAR, BASE)], METRIC)})[""]
        return {
            "transfer": fusion["alpha_transfer"],
            "ndcg@10": values,
            # p-values belong to the corrected family in significance_tests.json.
            "linear_minus_dense": {"mean_delta": row["mean_delta"], "ci95": row["ci95"]},
        }

    return {
        "tuned_on": "fiqa/validation",
        "n_queries": saved["n_queries"],
        "metric": METRIC,
        "best_alpha": alpha,
        "sweep": [
            {k: row[k] for k in ("alpha", "ndcg@10", "mrr@10", "recall@10", "recall@50")}
            for row in saved["sweep"]
        ],
        "plateau": {
            "alpha_min": min(plateau),
            "alpha_max": max(plateau),
            "ndcg@10_min": min(plateau.values()),
            "ndcg@10_max": max(plateau.values()),
            "ndcg@10_range": max(plateau.values()) - min(plateau.values()),
        },
        "evaluation_at_best_alpha": {key: evaluation(data) for key, data in splits.items()},
    }


# --- slices and diagnostics ---------------------------------------------------------------


def slice_summary(config: ExperimentConfig, data: SplitData) -> dict[str, Any]:
    overlap = median_split(data.overlaps)
    length = median_split({q: word_count(text) for q, text in data.queries.items()})
    numeric = sorted(q for q, text in data.queries.items() if has_numeric_token(text))
    verbal = sorted(set(data.queries) - set(numeric))
    slices = {
        "lexical_overlap": {"low": overlap.low, "high": overlap.high},
        "query_length": {"short": length.low, "long": length.high},
        "numeric": {"numeric": numeric, "verbal": verbal},
    }
    members = {(kind, name): ids for kind, s in slices.items() for name, ids in s.items()}
    tests = compare_groups(
        config,
        {
            f"{kind}/{name}": (restrict(data.per_query, ids), SLICE_PAIRS, METRIC)
            for (kind, name), ids in members.items()
        },
    )

    def describe(kind: str, name: str, ids: Sequence[str]) -> dict[str, Any]:
        systems = {}
        for system in SYSTEMS:
            scores = {q: data.per_query[system][q][METRIC] for q in ids}
            interval = bootstrap_mean_ci(
                scores, config.bootstrap.n_resamples, config.bootstrap.seed
            )
            systems[system] = {
                "ndcg@10": float(np.mean(list(scores.values()))),
                "ci95": list(interval),
            }
        return {
            "n_queries": len(ids),
            "mean_overlap": float(np.mean([data.overlaps[q] for q in ids])),
            "systems": systems,
            "comparisons": tests[f"{kind}/{name}"],
        }

    thresholds = {
        "lexical_overlap": {"median_threshold": overlap.threshold, "low_rule": "<= median"},
        "query_length": {"median_threshold_words": length.threshold, "short_rule": "<= median"},
        "numeric": {"rule": "query contains a digit or a percent sign"},
    }
    return {
        "comparison_family_size": len(members) * len(SLICE_PAIRS),
        **{
            kind: thresholds[kind] | {n: describe(kind, n, ids) for n, ids in parts.items()}
            for kind, parts in slices.items()
        },
    }


class PairLengths:
    """Cross-encoder input lengths in tokens, before truncation."""

    def __init__(self, config: ExperimentConfig) -> None:
        reranker = config.reranker
        self.tokenizer = AutoTokenizer.from_pretrained(reranker.model, revision=reranker.revision)
        self.max_length = reranker.max_length
        self.pair_overhead = self.tokenizer.num_special_tokens_to_add(pair=True)
        self.single_overhead = self.tokenizer.num_special_tokens_to_add(pair=False)

    def count(self, texts: Mapping[str, str]) -> dict[str, int]:
        """Tokens of each text without special tokens."""
        encoded = self.tokenizer(
            list(texts.values()), add_special_tokens=False, truncation=False, verbose=False
        )["input_ids"]
        return {key: len(ids) for key, ids in zip(texts, encoded, strict=True)}

    def check(self, query: str, document: str, expected: int) -> None:
        """Encode one real pair to confirm that lengths add up."""
        actual = len(self.tokenizer(query, document, truncation=False, verbose=False)["input_ids"])
        if actual != expected:
            raise ValueError(f"pair has {actual} tokens, expected {expected}")


def truncation_summary(
    config: ExperimentConfig, data: SplitData, lengths: PairLengths, doc_tokens: Mapping[str, int]
) -> dict[str, Any]:
    """How much reranker input is cut off, and whether reranking works where nothing is cut."""
    depth, limit = config.reranker.top_k, lengths.max_length
    query_tokens = lengths.count(data.queries)
    stages, groups = {}, {}
    for reranked, first in FIRST_STAGE.items():
        pairs = {
            (q, d): query_tokens[q] + doc_tokens[d] + lengths.pair_overhead
            for q in data.queries
            for d in data.rankings[first][q][:depth]
        }
        for q in data.queries:
            if set(data.rankings[first][q][:depth]) != set(data.rankings[reranked][q]):
                raise ValueError(f"{reranked} did not rerank the top {depth} of {first}: {q}")
        for q, d in list(pairs)[:: len(pairs) // 200]:
            lengths.check(data.queries[q], data.texts[d], pairs[q, d])

        values = np.array(list(pairs.values()))
        cut = values > limit
        relevant = {p for p in pairs if data.qrels[p[0]].get(p[1], 0) > 0}
        cut_relevant = {p for p in relevant if pairs[p] > limit}
        touched = {q for (q, _), n in pairs.items() if n > limit}
        subsets = {
            "all_queries": set(data.queries),
            "no_truncated_candidate": set(data.queries) - touched,
            "no_truncated_relevant_candidate": set(data.queries) - {q for q, _ in cut_relevant},
        }
        for name, ids in subsets.items():
            groups[f"{reranked}/{name}"] = (
                restrict(data.per_query, sorted(ids)),
                [(reranked, first), (reranked, BASE)],
                METRIC,
            )
        ceiling = [
            ndcg_at_k(
                sorted(data.rankings[first][q][:depth], key=lambda d: -data.qrels[q].get(d, 0)),
                data.qrels[q],
                10,
            )
            for q in data.queries
        ]
        stages[reranked] = {
            "first_stage": first,
            "n_pairs": len(pairs),
            "n_truncated_pairs": int(cut.sum()),
            "pct_truncated_pairs": 100 * float(cut.mean()),
            "pair_tokens": {
                "p50": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "max": int(values.max()),
            },
            "mean_pct_tokens_lost_in_truncated_pairs": (
                100 * float(np.mean(1 - limit / values[cut])) if cut.any() else 0.0
            ),
            "n_relevant_pairs": len(relevant),
            "n_truncated_relevant_pairs": len(cut_relevant),
            "pct_truncated_relevant_pairs": 100 * len(cut_relevant) / len(relevant),
            # NDCG@10 if the reranker had ordered its candidates perfectly.
            "candidate_ceiling_ndcg@10": float(np.mean(ceiling)),
        }
    tests = compare_groups(config, groups)
    for reranked, stage in stages.items():
        stage["reranking_effect"] = {
            name.partition("/")[2]: {"n_queries": rows[0]["n_queries"], "comparisons": rows}
            for name, rows in tests.items()
            if name.startswith(f"{reranked}/")
        }
    n_long = sum(n + lengths.single_overhead > limit for n in doc_tokens.values())
    return {
        "max_length": limit,
        "comparison_family_size": sum(len(rows) for rows in tests.values()),
        "corpus_documents_over_max_length": {
            "note": "the bi-encoders have the same limit and vocabulary, and truncate these too",
            "n": n_long,
            "pct": 100 * n_long / len(doc_tokens),
        },
        "rerankers": stages,
    }


def fusion_summary(config: ExperimentConfig, data: SplitData) -> dict[str, Any]:
    """Relevant documents that fusion moves into and out of the dense top 10."""
    dense, lexical = data.rankings[BASE], data.rankings[BM25]

    def top_relevant(ranking: Sequence[str], q: str) -> set[str]:
        return set(relevant_ranks(ranking[:10], data.qrels[q]))

    result: dict[str, Any] = {
        "mean_shared_documents_in_bm25_and_dense_top10": float(
            np.mean([len(set(dense[q][:10]) & set(lexical[q][:10])) for q in data.queries])
        ),
        "n_relevant_in_dense_top10": sum(len(top_relevant(dense[q], q)) for q in data.queries),
    }
    for system in (RRF, LINEAR):
        lost, gained, lost_lexical_ranks = 0, 0, []
        for q in data.queries:
            before, after = top_relevant(dense[q], q), top_relevant(data.rankings[system][q], q)
            gained += len(after - before)
            lost += len(before - after)
            position = {d: rank for rank, d in enumerate(lexical[q], start=1)}
            lost_lexical_ranks += [position.get(d) for d in before - after]
        result[system] = {
            "relevant_lost_from_top10": lost,
            "relevant_gained_in_top10": gained,
            "lost_and_outside_bm25_top10": sum(r is None or r > 10 for r in lost_lexical_ranks),
            "lost_and_absent_from_bm25_candidates": lost_lexical_ranks.count(None),
        }
    k = config.fusion.rrf_k
    return result | {
        # A document at this rank in both lists still outscores one ranked first in one list only.
        "rrf_worst_shared_rank_beating_single_list_top1": max(
            r for r in range(1, config.fusion.candidates + 1) if 2 / (k + r) > 1 / (k + 1)
        )
    }


# --- cases --------------------------------------------------------------------------------


def snippet(text: str, width: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width].rsplit(" ", 1)[0] + " ..."


class CaseBuilder:
    def __init__(
        self, data: SplitData, doc_tokens: Mapping[str, int], lengths: PairLengths
    ) -> None:
        self.data = data
        self.lengths = lengths
        self.doc_tokens = doc_tokens
        self.query_tokens = lengths.count(data.queries)
        self.terms = dict(zip(data.texts, content_tokens(list(data.texts.values())), strict=True))
        self.document_frequency: dict[str, int] = {}
        for terms in self.terms.values():
            for term in terms:
                self.document_frequency[term] = self.document_frequency.get(term, 0) + 1

    def pair_tokens(self, query_id: str, doc_id: str) -> int:
        overhead = self.lengths.pair_overhead
        return self.query_tokens[query_id] + self.doc_tokens[doc_id] + overhead

    def describe(self, query_id: str, systems: Sequence[str]) -> dict[str, Any]:
        data = self.data
        judged = data.qrels[query_id]
        (query_terms,) = content_tokens([data.queries[query_id]])
        relevant = sorted(d for d, score in judged.items() if score > 0)
        best = max(relevant, key=lambda d: len(query_terms & self.terms[d]))
        matched = query_terms & self.terms[best]

        def frequencies(terms: set[str]) -> dict[str, int]:
            df = {term: self.document_frequency.get(term, 0) for term in terms}
            return dict(sorted(df.items(), key=lambda item: (item[1], item[0])))

        def system_view(system: str) -> dict[str, Any]:
            ranking = data.rankings[system][query_id]
            ranks = relevant_ranks(ranking, judged)
            return {
                "ndcg@10": data.per_query[system][query_id][METRIC],
                "first_relevant_rank": min(ranks.values(), default=None),
                "top3": [
                    {
                        "doc_id": d,
                        "relevant": judged.get(d, 0) > 0,
                        "text": snippet(data.texts[d]),
                    }
                    for d in ranking[:3]
                ],
            }

        return {
            "query_id": query_id,
            "query": data.queries[query_id],
            "n_relevant": len(relevant),
            "lexical_overlap": data.overlaps[query_id],
            "closest_relevant_document": {
                "doc_id": best,
                "text": snippet(data.texts[best]),
                "matched_terms_document_frequency": frequencies(matched),
                "unmatched_terms_document_frequency": frequencies(query_terms - matched),
            },
            "systems": {system: system_view(system) for system in systems},
        }


def case_summary(data: SplitData, builder: CaseBuilder, n_cases: int = 3) -> dict[str, Any]:
    scores = {system: data.scores(system) for system in SYSTEMS}
    overlap = data.overlaps
    main = (BM25, BASE, LINEAR)

    def wins(
        winner: str, losers: Sequence[str], tie_break: Mapping[str, float], rule: str
    ) -> dict[str, Any]:
        ids = select_wins(scores, winner, losers, tie_break)
        return {
            "selection": rule,
            "n_eligible": len(ids),
            "mean_lexical_overlap": float(np.mean([overlap[q] for q in ids])),
            "cases": [builder.describe(q, main) for q in ids[:n_cases]],
        }

    drops = select_rank_drops(
        [data.rankings[BASE], data.rankings[RRF]], data.rankings[RRF_RERANK], data.qrels
    )
    logits = {q: dict(ranking) for q, ranking in data.files[RRF_RERANK]["run"].items()}

    def drop_case(drop: Any) -> dict[str, Any]:
        top = data.rankings[RRF_RERANK][drop.query_id][0]
        tokens = builder.pair_tokens(drop.query_id, drop.doc_id)
        return builder.describe(drop.query_id, (BASE, RRF, RRF_RERANK)) | {
            "demoted_document": {
                "doc_id": drop.doc_id,
                "text": snippet(data.texts[drop.doc_id]),
                "rank_dense": drop.ranks_before[0],
                "rank_rrf": drop.ranks_before[1],
                "rank_reranked": drop.rank_after,
                "reranker_logit": logits[drop.query_id][drop.doc_id],
                "reranker_logit_of_new_top1": logits[drop.query_id][top],
                "pair_tokens": tokens,
                "truncated": tokens > builder.lengths.max_length,
            }
        }

    rank_one = [
        (q, d)
        for q in data.queries
        for d in data.rankings[BASE][q][:1]
        if data.rankings[RRF][q][:1] == [d] and data.qrels[q].get(d, 0) > 0
    ]
    ranks_after = [data.rankings[RRF_RERANK][q].index(d) + 1 for q, d in rank_one]
    return {
        "bm25_beats_dense": wins(
            BM25,
            [BASE],
            {q: -v for q, v in overlap.items()},
            "largest NDCG@10 margin, ties by higher lexical overlap, then query_id",
        ),
        "dense_beats_bm25": wins(
            BASE,
            [BM25],
            overlap,
            "largest NDCG@10 margin, ties by lower lexical overlap, then query_id",
        ),
        "hybrid_beats_both": wins(
            LINEAR,
            [BM25, BASE],
            {},
            "largest NDCG@10 margin over the better of the two, then query_id",
        ),
        "reranker_demotes_top1": {
            "selection": "relevant document ranked 1 by dense and RRF, largest rank after "
            "reranking, at least 11",
            "n_relevant_top1_in_dense_and_rrf": len(rank_one),
            "rank_after_reranking": {
                "1": sum(r == 1 for r in ranks_after),
                "2-3": sum(2 <= r <= 3 for r in ranks_after),
                "4-10": sum(4 <= r <= 10 for r in ranks_after),
                "11-50": sum(r > 10 for r in ranks_after),
            },
            "n_eligible": len(drops),
            "n_eligible_truncated": sum(
                builder.pair_tokens(d.query_id, d.doc_id) > builder.lengths.max_length
                for d in drops
            ),
            "cases": [drop_case(drop) for drop in drops[:n_cases]],
        },
    }


# --- figures ------------------------------------------------------------------------------

# Okabe-Ito palette. Colour follows the kind of system in every figure.
ORANGE, SKY, GREEN, BLUE, VERMILION, PURPLE = (
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
)
INK, MUTED, GRID = "#222222", "#666666", "#E3E3E3"
KINDS = {
    "BM25 (CPU)": (ORANGE, "s", (BM25,)),
    "Dense": (BLUE, "o", (SMALL, BASE)),
    "Hybrid": (GREEN, "D", (RRF_SMALL, RRF, LINEAR)),
    "Cross-encoder reranking": (PURPLE, "^", (BM25_RERANK, RRF_RERANK)),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK,
    "axes.edgecolor": "#999999",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "figure.dpi": 200,
}


def save_figure(figure: plt.Figure, path: Path) -> None:
    # Without the version string, identical results give identical files.
    figure.savefig(path, metadata={"Software": None}, facecolor="white")
    plt.close(figure)


# Label offsets in points and horizontal alignment, by panel and system.
PARETO_LABELS = {
    "scifact": {
        BM25: (0, -14, "center"),
        SMALL: (14, 0, "left"),
        BASE: (-14, 2, "right"),
        RRF_SMALL: (14, 2, "left"),
        RRF: (-14, -2, "right"),
        LINEAR: (0, 11, "center"),
        BM25_RERANK: (0, -15, "center"),
        RRF_RERANK: (0, 11, "center"),
    },
    "fiqa": {
        BM25: (0, -14, "center"),
        SMALL: (14, -8, "left"),
        BASE: (-14, 0, "right"),
        RRF_SMALL: (3, -15, "center"),
        RRF: (-13, 13, "left"),
        LINEAR: (0, 11, "center"),
        BM25_RERANK: (0, -15, "center"),
        RRF_RERANK: (0, -15, "center"),
    },
}


def plot_pareto(benchmark: Mapping[str, Any], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    noise = benchmark["latency_regimes_all_splits"]["encoder_and_fusion_gpu"]["p95"]
    for ax, (name, split) in zip(axes, TEST_SPLITS, strict=True):
        run = benchmark["runs"][f"{name}/{split}"]
        points = {
            s: (r["latency_ms"]["p95"], r["metrics"][METRIC]) for s, r in run["systems"].items()
        }
        frontier = run["pareto_frontier_p95_ndcg@10"]
        ax.axvspan(noise["min_ms"], noise["max_ms"], color="#F1F1F1", zorder=0, linewidth=0)
        ax.plot(
            *zip(*(points[s] for s in frontier), strict=True),
            color=INK,
            linewidth=1.3,
            linestyle=(0, (5, 2)),
            zorder=2,
        )
        for color, marker, systems in KINDS.values():
            for system in systems:
                on_frontier = system in frontier
                ax.scatter(
                    *points[system],
                    s=58,
                    marker=marker,
                    facecolor=color if on_frontier else "white",
                    edgecolor=color,
                    linewidth=1.6,
                    zorder=4,
                )
                dx, dy, align = PARETO_LABELS[name][system]
                ax.annotate(
                    system,
                    points[system],
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    fontsize=8,
                    fontweight="bold" if on_frontier else "normal",
                    color=INK if on_frontier else MUTED,
                    zorder=5,
                )
        values = [y for _, y in points.values()]
        span = max(values) - min(values)
        ax.set_xscale("log")
        ax.set_xlim(0.18, 420)
        ax.set_ylim(min(values) - 0.16 * span, max(values) + 0.14 * span)
        ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30, 100, 300]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_title(f"{TITLES[name]} {split} (n = {run['n_queries']})")
        ax.set_xlabel("p95 single-query latency (ms, log scale)")
        ax.set_ylabel("NDCG@10")
    handles = [
        Line2D([], [], marker=m, color=c, linestyle="", markersize=7, label=label)
        for label, (c, m, _) in KINDS.items()
    ]
    handles += [
        Line2D([], [], color=INK, linestyle=(0, (5, 2)), linewidth=1.3, label="Pareto frontier"),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=MUTED,
            linestyle="",
            markersize=7,
            label="Hollow: dominated",
        ),
        Patch(color="#E4E4E4", label="Encoder p95 range, all splits"),
    ]
    figure.legend(handles=handles, loc="upper center", ncols=7, fontsize=8, columnspacing=1.4)
    figure.text(
        0.5,
        0.015,
        f"Shaded band: p95 of all encoder and fusion systems over three splits "
        f"({noise['min_ms']:.1f} to {noise['max_ms']:.1f} ms). "
        "Latency order inside the band changes between splits.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0.045, 1, 0.94), w_pad=2.5)
    save_figure(figure, path)


def plot_deltas(significance: Mapping[str, Any], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 6.6), sharex=True, sharey=True)
    for ax, (name, split) in zip(axes, TEST_SPLITS, strict=True):
        family = significance["ndcg@10"][f"{name}/{split}"]
        n_queries = family["vs_bm25"][0]["n_queries"]
        labels, y = [], 0.0
        for group in ("vs_bm25", "targeted"):
            for row in family[group]:
                delta, (low, high) = row["mean_delta"], row["ci95"]
                color = MUTED
                if row["significant"]:
                    color = BLUE if delta > 0 else VERMILION
                ax.errorbar(
                    delta,
                    y,
                    xerr=[[delta - low], [high - delta]],
                    fmt="o",
                    color=color,
                    markerfacecolor=color if row["significant"] else "white",
                    markersize=6,
                    markeredgewidth=1.5,
                    elinewidth=1.7,
                    capsize=3,
                    zorder=3,
                )
                ax.annotate(
                    f"{delta:+.3f}{'*' if row['significant'] else ''}",
                    (1.01, y),
                    xycoords=("axes fraction", "data"),
                    va="center",
                    fontsize=8,
                    fontweight="bold" if row["significant"] else "normal",
                )
                labels.append((y, f"{row['system']}\nvs {row['baseline']}"))
                y += 1.0
            if group == "vs_bm25":
                ax.axhline(y - 0.35, color="#999999", linewidth=0.8)
                y += 0.3
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_yticks([position for position, _ in labels], [text for _, text in labels])
        ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(y - 0.4, -0.7)
        ax.set_title(f"{TITLES[name]} {split} (n = {n_queries})")
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.set_xlabel("ΔNDCG@10 with 95% bootstrap CI")
    handles = [
        Line2D([], [], marker="o", color=BLUE, label="Better, adjusted p < 0.05 (*)"),
        Line2D([], [], marker="o", color=VERMILION, label="Worse, adjusted p < 0.05 (*)"),
        Line2D([], [], marker="o", color=MUTED, markerfacecolor="white", label="Not significant"),
    ]
    figure.legend(handles=handles, loc="upper center", ncols=3, fontsize=8.5)
    size = significance["ndcg@10"]["fiqa/test"]["family_size"]
    figure.text(
        0.5,
        0.012,
        f"Holm-Bonferroni over all {size} comparisons of a panel. Intervals are not adjusted.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0.035, 0.985, 0.95), w_pad=4)
    save_figure(figure, path)


def plot_alpha(alpha: Mapping[str, Any], path: Path) -> None:
    figure, ax = plt.subplots(figsize=(7.4, 4.5))
    x = [row["alpha"] for row in alpha["sweep"]]
    y = [row[METRIC] for row in alpha["sweep"]]
    plateau, best = alpha["plateau"], alpha["best_alpha"]
    references = alpha["evaluation_at_best_alpha"]["fiqa/validation"]["ndcg@10"]
    ax.axvspan(plateau["alpha_min"], plateau["alpha_max"], color="#EAF3F8", zorder=0, linewidth=0)
    for system, color in ((BASE, BLUE), (RRF, VERMILION), (BM25, ORANGE)):
        value = references[system]
        ax.axhline(value, color=color, linestyle=(0, (5, 3)), linewidth=1.3, zorder=1)
        ax.annotate(
            f"{system}  {value:.4f}",
            (0.01 if system != BM25 else 0.99, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left" if system != BM25 else "right",
            fontsize=8.5,
        )
    ax.plot(x, y, color=GREEN, linewidth=2, marker="o", markersize=4.5, zorder=3)
    top = y[x.index(best)]
    ax.scatter([best], [top], s=110, color=GREEN, edgecolor=INK, linewidth=1.3, zorder=4)
    ax.annotate(
        f"selected alpha = {best:.2f}\nNDCG@10 = {top:.4f}",
        (best, top),
        xytext=(0, 13),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
    )
    middle = (plateau["alpha_min"] + plateau["alpha_max"]) / 2
    ax.text(
        middle,
        0.305,
        f"plateau {plateau['alpha_min']:.2f} to {plateau['alpha_max']:.2f}\n"
        f"range {plateau['ndcg@10_range']:.4f}",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.24, 0.47)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("alpha (0 = BM25 only, 1 = dense only)")
    ax.set_ylabel("NDCG@10")
    ax.set_title(f"Linear fusion weight on FiQA validation (n = {alpha['n_queries']})")
    figure.tight_layout()
    save_figure(figure, path)


def plot_slices(slices: Mapping[str, Any], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    series = ((BM25, ORANGE), (BASE, BLUE), (LINEAR, GREEN), (BM25_RERANK, PURPLE))
    width = 0.2
    for ax, (name, split) in zip(axes, TEST_SPLITS, strict=True):
        overlap = slices["splits"][f"{name}/{split}"]["lexical_overlap"]
        for i, (system, color) in enumerate(series):
            for x, part in enumerate(("low", "high")):
                cell = overlap[part]["systems"][system]
                value, (low, high) = cell[METRIC], cell["ci95"]
                position = x + (i - 1.5) * (width + 0.015)
                ax.bar(position, value, width, color=color, label=system if x == 0 else None)
                ax.errorbar(
                    position,
                    value,
                    yerr=[[value - low], [high - value]],
                    color=INK,
                    elinewidth=1.1,
                    capsize=3,
                )
                ax.text(position, high + 0.012, f"{value:.3f}", ha="center", fontsize=8)
        threshold = overlap["median_threshold"]
        ax.set_xticks(
            [0, 1],
            [
                f"Low overlap (≤ {threshold:.2f})\nn = {overlap['low']['n_queries']}",
                f"High overlap (> {threshold:.2f})\nn = {overlap['high']['n_queries']}",
            ],
        )
        ax.tick_params(axis="x", length=0, labelcolor=INK, labelsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("NDCG@10")
        ax.set_title(f"{TITLES[name]} {split}")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=4, fontsize=9)
    figure.text(
        0.5,
        0.012,
        "Overlap: share of a query's BM25 terms found in its best-matching relevant document, "
        "split at the median. Bars show 95% bootstrap CIs.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94), w_pad=2.5)
    save_figure(figure, path)


# --- output -------------------------------------------------------------------------------


def rounded(value: Any, digits: int = 6) -> Any:
    """Plain JSON types with rounded floats, so that files are small and diffs readable."""
    if isinstance(value, Mapping):
        return {str(k): rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(v, digits) for v in value]
    return round(value, digits) if isinstance(value, float) else value


def write_json(content: Any, path: Path) -> None:
    text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    config = load_config(args.config)

    print("loading and checking runs")
    splits: dict[str, SplitData] = {}
    for name in dict.fromkeys(name for name, _ in SPLITS):
        dataset = load_processed(config.datasets[name], ROOT / "data" / "processed" / name)
        fingerprint = corpus_fingerprint(dataset.doc_ids(), dataset.doc_texts())
        for split in (s for n, s in SPLITS if n == name):
            data = load_split(config, dataset, split, fingerprint)
            splits[data.key] = data

    print("significance, benchmark and alpha summaries")
    results: dict[str, Any] = {
        "significance_tests": significance_summary(config, splits),
        "benchmark_summary": benchmark_summary(config, splits),
        "alpha_sweep": alpha_summary(config, splits),
    }

    lengths = PairLengths(config)
    slices: dict[str, Any] = {
        "metric": METRIC,
        "correction": "Holm-Bonferroni within each split, separately for slices and reranking",
        "splits": {},
    }
    cases: dict[str, Any] = {"metric": METRIC, "splits": {}}
    for name, split in TEST_SPLITS:
        data = splits[f"{name}/{split}"]
        print(f"slices, truncation and cases of {data.key}")
        doc_tokens = lengths.count(data.texts)
        slices["splits"][data.key] = slice_summary(config, data) | {
            "reranker_truncation": truncation_summary(config, data, lengths, doc_tokens),
            "fusion_displacement": fusion_summary(config, data),
        }
        cases["splits"][data.key] = case_summary(data, CaseBuilder(data, doc_tokens, lengths))
    results |= {"slice_analysis": slices, "error_cases": cases}

    results = rounded(results)
    data_dir, figure_dir = args.output / "data", args.output / "figures"
    for directory in (data_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for name, content in results.items():
        write_json(content, data_dir / f"{name}.json")

    print("figures")
    figures: dict[str, tuple[Callable[[Any, Path], None], str]] = {
        "pareto_ndcg_latency": (plot_pareto, "benchmark_summary"),
        "delta_vs_dense_ci": (plot_deltas, "significance_tests"),
        "alpha_sensitivity": (plot_alpha, "alpha_sweep"),
        "query_slices_comparison": (plot_slices, "slice_analysis"),
    }
    with plt.rc_context(STYLE):
        for name, (plot, source) in figures.items():
            plot(results[source], figure_dir / f"{name}.png")
    for path in sorted([*data_dir.glob("*.json"), *figure_dir.glob("*.png")]):
        print(f"{path.stat().st_size:>9,}  {path.relative_to(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
