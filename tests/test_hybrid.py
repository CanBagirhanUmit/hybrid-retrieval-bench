import pytest

from retrieval_bench.retrievers.base import Searcher, benchmark_latency
from retrieval_bench.retrievers.hybrid import (
    HybridRetriever,
    best_alpha,
    linear_fusion,
    min_max_normalize,
    rrf_fusion,
    sweep_alpha,
)


class FixedSearcher(Searcher):
    def __init__(self, ranking):
        self.ranking = ranking
        self.calls = []

    def retrieve(self, query, k):
        self.calls.append((query, k))
        return self.ranking[:k]

    def memory_footprint_bytes(self):
        return 10


def test_rrf_scores():
    fused = rrf_fusion([("a", 9.0), ("b", 5.0)], [("b", 0.9), ("c", 0.8)], 10, rrf_k=60)
    assert [doc_id for doc_id, _ in fused] == ["b", "a", "c"]
    assert dict(fused) == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})


def test_rrf_ties_are_broken_by_doc_id():
    # x and a swap ranks, so their scores are equal.
    lexical, dense = [("x", 2.0), ("a", 1.0)], [("a", 2.0), ("x", 1.0)]
    assert [d for d, _ in rrf_fusion(lexical, dense, 10)] == ["a", "x"]
    assert [d for d, _ in rrf_fusion(lexical, dense, 1)] == ["a"]


def test_rrf_with_an_empty_list():
    assert rrf_fusion([], [("a", 0.5)], 10, rrf_k=1) == [("a", 0.5)]
    assert rrf_fusion([], [], 10) == []


def test_min_max_normalize():
    assert min_max_normalize([("a", 6.0), ("b", 3.0), ("c", 2.0)]) == {"a": 1.0, "b": 0.25, "c": 0}
    assert min_max_normalize([("a", 7.0)]) == {"a": 1.0}
    assert min_max_normalize([("a", 0.0), ("b", 0.0)]) == {"a": 1.0, "b": 1.0}
    assert min_max_normalize([]) == {}


def test_linear_fusion_scores():
    lexical = [("a", 10.0), ("b", 5.0), ("c", 0.0)]
    dense = [("b", 0.8), ("d", 0.7), ("a", 0.6)]
    fused = dict(linear_fusion(lexical, dense, 10, alpha=0.6))
    assert fused == pytest.approx({"a": 0.4, "b": 0.6 + 0.4 * 0.5, "c": 0.0, "d": 0.6 * 0.5})


def test_linear_fusion_of_disjoint_lists():
    fused = linear_fusion([("z", 3.0)], [("a", 0.9)], 10, alpha=0.5)
    assert fused == [("a", 0.5), ("z", 0.5)]  # each scores 0 in the other list; tie by doc_id


def test_linear_fusion_endpoints_and_validation():
    lexical, dense = [("a", 2.0), ("b", 1.0)], [("b", 2.0), ("a", 1.0)]
    assert linear_fusion(lexical, dense, 1, alpha=0.0) == [("a", 1.0)]
    assert linear_fusion(lexical, dense, 1, alpha=1.0) == [("b", 1.0)]
    with pytest.raises(ValueError, match="alpha"):
        linear_fusion(lexical, dense, 1, alpha=1.5)
    with pytest.raises(ValueError, match="k must be"):
        linear_fusion(lexical, dense, 0, alpha=0.5)


def test_alpha_selection():
    # Only a dense-leaning weight puts the relevant document first for both queries.
    lexical = {"q1": [("x", 2.0), ("a", 1.0)], "q2": [("b", 2.0), ("x", 1.0)]}
    dense = {"q1": [("a", 0.9), ("x", 0.1)], "q2": [("b", 0.9), ("x", 0.1)]}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    sweep = sweep_alpha(lexical, dense, qrels, [0.0, 0.25, 0.75, 1.0], [1, 10])
    assert [row["alpha"] for row in sweep] == [0.0, 0.25, 0.75, 1.0]
    assert [row["ndcg@1"] for row in sweep] == [0.5, 0.5, 1.0, 1.0]
    assert best_alpha(sweep, "ndcg@1") == 0.75  # tie with 1.0 goes to the smaller alpha
    with pytest.raises(ValueError, match="different queries"):
        sweep_alpha(lexical, {"q1": []}, qrels, [0.5], [1])


def test_hybrid_retriever_composes_both_stages():
    lexical = FixedSearcher([("a", 2.0), ("b", 1.0)])
    dense = FixedSearcher([("b", 0.9), ("c", 0.8)])
    hybrid = HybridRetriever(lexical, dense, rrf_fusion, candidates=7)
    assert [d for d, _ in hybrid.retrieve("q", 2)] == ["b", "a"]
    assert lexical.calls == dense.calls == [("q", 7)]
    assert hybrid.memory_footprint_bytes() == 20


def test_latency_synchronizes_around_each_timed_query():
    events = []
    searcher = FixedSearcher([("a", 1.0)])
    searcher.retrieve = lambda query, k: events.append(query)
    benchmark_latency(
        searcher, ["q1", "q2"], 1, n_warmup=1, synchronize=lambda: events.append("sync")
    )
    assert events == ["q1", "sync", "q1", "sync", "sync", "q2", "sync"]
