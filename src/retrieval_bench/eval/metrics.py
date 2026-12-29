"""Ranking metrics in NumPy, with per-query results for paired significance tests.

A document is relevant when its qrel score is above 0. Documents without a judgment count as
not relevant. The per-query functions return 0.0 for a query with no relevant document, where
the metrics are undefined; ``evaluate_run`` leaves such queries out of the averages.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

Qrels = Mapping[str, Mapping[str, int]]
# Each ranking is best first: either doc_ids or the (doc_id, score) pairs a retriever returns.
Run = Mapping[str, Sequence[str] | Sequence[tuple[str, float]]]


def _check_inputs(ranked_doc_ids: Sequence[str], k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if len(set(ranked_doc_ids)) != len(ranked_doc_ids):
        raise ValueError("ranking contains duplicate doc_ids")


def _dcg(relevances: Sequence[int]) -> float:
    gains = np.exp2(np.maximum(np.asarray(relevances, dtype=np.float64), 0.0)) - 1.0
    discounts = np.log2(np.arange(len(gains), dtype=np.float64) + 2.0)
    return float(np.sum(gains / discounts))


def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels_for_query: Mapping[str, int], k: int) -> float:
    """NDCG with gain ``2**rel - 1`` and discount ``log2(rank + 1)``.

    The ideal ranking uses every judged document, including those that were not retrieved.
    """
    _check_inputs(ranked_doc_ids, k)
    ideal = _dcg(sorted(qrels_for_query.values(), reverse=True)[:k])
    if ideal == 0.0:
        return 0.0
    return _dcg([qrels_for_query.get(doc_id, 0) for doc_id in ranked_doc_ids[:k]]) / ideal


def mrr_at_k(ranked_doc_ids: Sequence[str], qrels_for_query: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document in the top k, or 0.0."""
    _check_inputs(ranked_doc_ids, k)
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if qrels_for_query.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_doc_ids: Sequence[str], qrels_for_query: Mapping[str, int], k: int) -> float:
    """Share of all relevant documents that appear in the top k."""
    _check_inputs(ranked_doc_ids, k)
    relevant = {doc_id for doc_id, score in qrels_for_query.items() if score > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked_doc_ids[:k])) / len(relevant)


_METRICS = {"ndcg": ndcg_at_k, "mrr": mrr_at_k, "recall": recall_at_k}


@dataclass(frozen=True)
class EvaluationResult:
    """Metric names have the form ``ndcg@10``."""

    aggregate: dict[str, float]
    per_query: dict[str, dict[str, float]]  # query_id -> metric -> value
    n_missing_from_run: int  # evaluated queries absent from the run, scored 0
    n_ignored_run_queries: int  # run queries without a positive qrel

    def scores(self, metric: str) -> dict[str, float]:
        """One metric as ``{query_id: value}``, the input of ``paired_bootstrap_test``."""
        return {query_id: values[metric] for query_id, values in self.per_query.items()}


def _doc_ids(query_id: str, ranking: Sequence[str] | Sequence[tuple[str, float]]) -> list[str]:
    if isinstance(ranking, str | Mapping):
        raise TypeError(f"ranking for query {query_id!r} must be an ordered sequence")
    doc_ids = [item[0] if isinstance(item, tuple) else item for item in ranking]
    if any(not isinstance(doc_id, str) for doc_id in doc_ids):
        raise TypeError(f"ranking for query {query_id!r} contains non-str doc_ids")
    return doc_ids


def evaluate_run(run: Run, qrels: Qrels, k_values: Sequence[int] = (10, 50)) -> EvaluationResult:
    """Score a run on every query that has a positive qrel.

    Queries missing from the run score 0 and stay in the average, so a system cannot gain by
    skipping hard queries. IDs must be ``str``: an ``int`` ID would match nothing and look like
    a poor result.
    """
    if not k_values:
        raise ValueError("k_values is empty")
    if any(not isinstance(query_id, str) for query_id in [*run, *qrels]):
        raise TypeError("query_ids must be str in both run and qrels")
    if any(not isinstance(doc_id, str) for judged in qrels.values() for doc_id in judged):
        raise TypeError("doc_ids in qrels must be str")

    evaluated = [q for q, judged in qrels.items() if any(s > 0 for s in judged.values())]
    if not evaluated:
        raise ValueError("no query has a positive qrel")
    n_missing = sum(query_id not in run for query_id in evaluated)
    if n_missing == len(evaluated):
        raise ValueError("run and qrels have no evaluated query in common")

    per_query = {}
    for query_id in evaluated:
        doc_ids = _doc_ids(query_id, run.get(query_id, []))
        per_query[query_id] = {
            f"{name}@{k}": metric(doc_ids, qrels[query_id], k)
            for name, metric in _METRICS.items()
            for k in k_values
        }
    names = next(iter(per_query.values()))
    return EvaluationResult(
        aggregate={n: float(np.mean([v[n] for v in per_query.values()])) for n in names},
        per_query=per_query,
        n_missing_from_run=n_missing,
        n_ignored_run_queries=len(run) - (len(evaluated) - n_missing),
    )
