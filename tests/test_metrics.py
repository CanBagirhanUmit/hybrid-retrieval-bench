import math

import pytest

from retrieval_bench.eval.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k

METRICS = [ndcg_at_k, mrr_at_k, recall_at_k]


def test_ndcg_binary():
    # Relevant at ranks 1 and 3: DCG = 1/log2(2) + 1/log2(4) = 1.5.
    # Ideal is ranks 1 and 2: IDCG = 1 + 1/log2(3) = 1.6309297535714575.
    value = ndcg_at_k(["a", "x", "b"], {"a": 1, "b": 1}, 3)
    assert value == pytest.approx(1.5 / 1.6309297535714575, abs=1e-12)
    assert value == pytest.approx(0.9197207891481876, abs=1e-12)


def test_ndcg_graded_uses_exponential_gain():
    # Gains are 2**rel - 1, so rel 3, 2, 1 -> 7, 3, 1.
    qrels = {"a": 3, "b": 2, "c": 1}
    dcg = 3 / 1 + 7 / math.log2(3) + 1 / 2
    idcg = 7 / 1 + 3 / math.log2(3) + 1 / 2
    assert ndcg_at_k(["b", "a", "c"], qrels, 3) == pytest.approx(dcg / idcg, abs=1e-12)
    assert ndcg_at_k(["a", "b", "c"], qrels, 3) == pytest.approx(1.0, abs=1e-12)


def test_ndcg_ideal_is_truncated_at_k():
    # With three relevant documents and k=1, one hit at rank 1 is a perfect score.
    assert ndcg_at_k(["a"], {"a": 1, "b": 1, "c": 1}, 1) == 1.0


def test_ndcg_ideal_counts_relevant_documents_that_were_not_retrieved():
    expected = 1 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a"], {"a": 1, "b": 1}, 10) == pytest.approx(expected, abs=1e-12)


def test_ndcg_treats_negative_judgments_as_not_relevant():
    assert ndcg_at_k(["bad", "a"], {"a": 1, "bad": -1}, 2) == pytest.approx(1 / math.log2(3))


def test_mrr_uses_first_relevant_document():
    qrels = {"a": 1, "b": 2, "zero": 0}
    assert mrr_at_k(["a", "b"], qrels, 10) == 1.0
    assert mrr_at_k(["zero", "x", "b", "a"], qrels, 10) == pytest.approx(1 / 3)


def test_mrr_cutoff_is_inclusive():
    ranking = ["x", "y", "a"]
    assert mrr_at_k(ranking, {"a": 1}, 3) == pytest.approx(1 / 3)
    assert mrr_at_k(ranking, {"a": 1}, 2) == 0.0


def test_recall():
    qrels = {"a": 1, "b": 2, "c": 1, "d": 1, "zero": 0}
    ranking = ["a", "zero", "b", "x", "c"]
    assert recall_at_k(ranking, qrels, 1) == 0.25
    assert recall_at_k(ranking, qrels, 3) == 0.5
    assert recall_at_k(ranking, qrels, 5) == 0.75
    assert recall_at_k(ranking, qrels, 100) == 0.75


@pytest.mark.parametrize("metric", METRICS)
def test_edge_cases(metric):
    assert metric([], {"a": 1}, 10) == 0.0
    assert metric(["a"], {}, 10) == 0.0
    assert metric(["a"], {"a": 0}, 10) == 0.0
    with pytest.raises(ValueError, match="duplicate"):
        metric(["a", "b", "a"], {"a": 1}, 10)
    with pytest.raises(ValueError, match="duplicate"):
        metric(["a", "b", "b"], {"a": 1}, 1)  # duplicate below the cutoff
    with pytest.raises(ValueError, match="k must be"):
        metric(["a"], {"a": 1}, 0)


def test_evaluate_run_returns_macro_average_and_per_query_values():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1, "c": 1}}
    run = {"q1": ["a", "x"], "q2": ["x", "b"]}
    result = evaluate_run(run, qrels, k_values=(1, 2))

    assert result.per_query["q1"]["recall@1"] == 1.0
    assert result.per_query["q2"]["recall@1"] == 0.0
    assert result.per_query["q2"]["mrr@2"] == 0.5
    assert result.aggregate["mrr@2"] == pytest.approx(0.75)
    # Averaged over queries (0.75), not over the three relevant documents (2/3).
    assert result.aggregate["recall@2"] == pytest.approx(0.75)
    assert result.scores("recall@2") == {"q1": 1.0, "q2": 0.5}
    assert set(result.aggregate) == {f"{m}@{k}" for m in ("ndcg", "mrr", "recall") for k in (1, 2)}


def test_evaluate_run_accepts_scored_pairs():
    qrels = {"q1": {"a": 1}}
    plain = evaluate_run({"q1": ["x", "a"]}, qrels)
    scored = evaluate_run({"q1": [("x", 2.0), ("a", 1.0)]}, qrels)
    assert plain == scored


def test_missing_query_scores_zero_and_stays_in_the_average():
    result = evaluate_run({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}})
    assert result.per_query["q2"]["ndcg@10"] == 0.0
    assert result.aggregate["ndcg@10"] == 0.5
    assert result.n_missing_from_run == 1


def test_queries_without_positive_qrels_are_excluded():
    qrels = {"q1": {"a": 1}, "q2": {"b": 0}}
    result = evaluate_run({"q1": ["a"], "q2": ["b"], "q3": ["c"]}, qrels)
    assert set(result.per_query) == {"q1"}
    assert result.aggregate["recall@10"] == 1.0
    assert result.n_ignored_run_queries == 2


@pytest.mark.parametrize(
    ("run", "qrels", "error"),
    [
        ({1: ["a"]}, {"1": {"a": 1}}, TypeError),
        ({"1": ["a"]}, {1: {"a": 1}}, TypeError),
        ({"1": [7]}, {"1": {"7": 1}}, TypeError),
        ({"1": ["7"]}, {"1": {7: 1}}, TypeError),
        ({"1": {"a": 0.1}}, {"1": {"a": 1}}, TypeError),
        ({"1": ["a", "a"]}, {"1": {"a": 1}}, ValueError),
        ({"other": ["a"]}, {"1": {"a": 1}}, ValueError),
        ({"1": ["a"]}, {"1": {"a": 0}}, ValueError),
    ],
)
def test_evaluate_run_rejects_input_that_would_silently_score_wrong(run, qrels, error):
    with pytest.raises(error):
        evaluate_run(run, qrels)
