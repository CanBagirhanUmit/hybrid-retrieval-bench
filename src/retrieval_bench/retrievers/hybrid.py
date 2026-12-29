"""Fusion of a lexical and a dense ranking: reciprocal rank fusion and tuned linear fusion."""

from collections.abc import Callable, Mapping, Sequence

from retrieval_bench.eval.metrics import Qrels, evaluate_run
from retrieval_bench.retrievers.base import Ranking, Searcher, rank_by_score

# Maps (lexical ranking, dense ranking, k) to the fused top k.
Fusion = Callable[[Ranking, Ranking, int], Ranking]


def rrf_fusion(lexical: Ranking, dense: Ranking, k: int, *, rrf_k: int = 60) -> Ranking:
    """Sum ``1 / (rrf_k + rank)`` over the rankings that contain a document. Ranks start at 1."""
    scores: dict[str, float] = {}
    for ranking in (lexical, dense):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return rank_by_score(scores.items(), k)


def min_max_normalize(ranking: Ranking) -> dict[str, float]:
    """Rescale one query's scores to [0, 1].

    If all scores are equal, including a single result, every document gets 1.0: it was
    retrieved, so it must not look like a document missing from the list, which counts as 0.0.
    """
    if not ranking:
        return {}
    values = [score for _, score in ranking]
    low, high = min(values), max(values)
    if high == low:
        return {doc_id: 1.0 for doc_id, _ in ranking}
    return {doc_id: (score - low) / (high - low) for doc_id, score in ranking}


def linear_fusion(lexical: Ranking, dense: Ranking, k: int, *, alpha: float) -> Ranking:
    """Rank by ``alpha * dense + (1 - alpha) * lexical`` over min-max normalized scores."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    lexical_scores, dense_scores = min_max_normalize(lexical), min_max_normalize(dense)
    return rank_by_score(
        (
            (
                doc_id,
                alpha * dense_scores.get(doc_id, 0.0)
                + (1.0 - alpha) * lexical_scores.get(doc_id, 0.0),
            )
            for doc_id in lexical_scores.keys() | dense_scores.keys()
        ),
        k,
    )


def sweep_alpha(
    lexical: Mapping[str, Ranking],
    dense: Mapping[str, Ranking],
    qrels: Qrels,
    alphas: Sequence[float],
    k_values: Sequence[int],
) -> list[dict[str, float]]:
    """Evaluate linear fusion for every alpha on ``{query_id: ranking}`` runs."""
    if lexical.keys() != dense.keys():
        raise ValueError("lexical and dense runs cover different queries")
    rows = []
    for alpha in alphas:
        run = {
            query_id: linear_fusion(lexical[query_id], dense[query_id], max(k_values), alpha=alpha)
            for query_id in lexical
        }
        rows.append({"alpha": alpha, **evaluate_run(run, qrels, k_values).aggregate})
    return rows


def best_alpha(sweep: Sequence[Mapping[str, float]], metric: str) -> float:
    """The alpha with the highest metric. Ties go to the smallest alpha."""
    if not sweep:
        raise ValueError("empty sweep")
    return min(sweep, key=lambda row: (-row[metric], row["alpha"]))["alpha"]


class HybridRetriever(Searcher):
    """Runs both retrievers on each query and fuses their top ``candidates``."""

    def __init__(
        self, lexical: Searcher, dense: Searcher, fusion: Fusion, candidates: int = 100
    ) -> None:
        self.lexical = lexical
        self.dense = dense
        self.fusion = fusion
        self.candidates = candidates

    def retrieve(self, query: str, k: int) -> Ranking:
        return self.fusion(
            self.lexical.retrieve(query, self.candidates),
            self.dense.retrieve(query, self.candidates),
            k,
        )

    def memory_footprint_bytes(self) -> int:
        return self.lexical.memory_footprint_bytes() + self.dense.memory_footprint_bytes()
