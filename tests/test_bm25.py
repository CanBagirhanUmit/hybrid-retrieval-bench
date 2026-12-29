import math

import numpy as np
import pytest

from retrieval_bench.config import BM25Config
from retrieval_bench.retrievers.base import benchmark_latency, top_k_positions
from retrieval_bench.retrievers.bm25 import BM25Retriever, corpus_fingerprint

DOCS = {
    "007": "cats purr softly",
    "7": "dogs bark",
    "d3": "cats chase dogs while dogs bark",
    "d4": "",
    "d5": "stock markets crashed yesterday",
}


def build(config=None, docs=DOCS):
    retriever = BM25Retriever(config)
    retriever.index(list(docs), list(docs.values()))
    return retriever


def ids(ranking):
    return [doc_id for doc_id, _ in ranking]


def test_scores_match_the_lucene_formula():
    ranking = dict(build().retrieve("dogs", 10))
    # "dogs" occurs in 2 of 5 documents. Lengths are 3, 2, 6, 0, 4 ("while" is not a stopword).
    idf = math.log(1 + (5 - 2 + 0.5) / (2 + 0.5))
    average_length = 15 / 5

    def expected(tf, length):
        return idf * tf / (tf + 1.5 * (1 - 0.75 + 0.75 * length / average_length))

    assert ranking["7"] == pytest.approx(expected(1, 2), rel=1e-5)
    assert ranking["d3"] == pytest.approx(expected(2, 6), rel=1e-5)


def test_ranking_returns_exact_ids_best_first():
    ranking = build().retrieve("purring cat", 10)
    assert ids(ranking) == ["007", "d3"]
    assert ranking[0][1] > ranking[1][1] > 0
    assert all(type(d) is str and type(s) is float for d, s in ranking)


def test_only_matching_documents_are_returned():
    retriever = build()
    assert ids(retriever.retrieve("markets", 100)) == ["d5"]
    assert retriever.retrieve("zebra", 10) == []
    assert retriever.retrieve("the and of", 10) == []
    assert retriever.retrieve("", 10) == []


def test_k_limits_the_ranking():
    retriever = build()
    assert retriever.retrieve("cats dogs", 1) == retriever.retrieve("cats dogs", 10)[:1]
    with pytest.raises(ValueError, match="k must be"):
        retriever.retrieve("cats", 0)


def test_ties_are_broken_by_doc_id():
    names = ["c", "a", "d", "b"]
    retriever = build(docs=dict.fromkeys(names, "same text"))
    assert ids(retriever.retrieve("text", 10)) == ["a", "b", "c", "d"]
    assert ids(retriever.retrieve("text", 2)) == ["a", "b"]


def test_top_k_matches_a_full_sort():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 20, size=500).astype(np.float32)  # many ties
    tie_rank = rng.permutation(500)
    full = sorted(range(500), key=lambda i: (-scores[i], tie_rank[i]))
    for k in (1, 10, 499, 500, 1000):
        assert top_k_positions(scores, k, tie_rank).tolist() == full[:k]


def test_stemming_can_be_disabled():
    assert ids(build().retrieve("crash", 10)) == ["d5"]
    assert build(BM25Config(stemmer=None)).retrieve("crash", 10) == []


def test_batch_matches_single_queries():
    retriever = build()
    queries = ["cats", "zebra", "dogs bark"]
    assert retriever.retrieve_batch(queries, 3) == [retriever.retrieve(q, 3) for q in queries]


@pytest.mark.parametrize("stemmer", ["english", None])
def test_save_and_load_round_trip(tmp_path, stemmer):
    retriever = build(BM25Config(stemmer=stemmer, k1=0.9, b=0.4))
    retriever.save(tmp_path / "index")
    loaded = BM25Retriever.load(tmp_path / "index")
    assert loaded.config == retriever.config
    for query in ("cats dogs", "barking", "crashed markets"):
        assert loaded.retrieve(query, 10) == retriever.retrieve(query, 10)
    assert loaded.memory_footprint_bytes() > 0


def test_stale_index_is_detected(tmp_path):
    config = BM25Config()
    fingerprint = corpus_fingerprint(list(DOCS), list(DOCS.values()))
    assert not BM25Retriever.is_current(tmp_path, config, fingerprint)
    build(config).save(tmp_path)
    assert BM25Retriever.is_current(tmp_path, config, fingerprint)
    assert not BM25Retriever.is_current(tmp_path, BM25Config(stemmer=None), fingerprint)
    changed = corpus_fingerprint(list(DOCS), ["edited", *list(DOCS.values())[1:]])
    assert not BM25Retriever.is_current(tmp_path, config, changed)


@pytest.mark.parametrize(
    ("doc_ids", "texts", "error"),
    [
        (["a"], ["x y", "z w"], ValueError),
        (["a", "a"], ["cats", "dogs"], ValueError),
        ([1, 2], ["cats", "dogs"], TypeError),
        (["a"], [""], ValueError),
    ],
)
def test_invalid_corpus(doc_ids, texts, error):
    with pytest.raises(error):
        BM25Retriever().index(doc_ids, texts)


def test_retrieve_before_index():
    with pytest.raises(RuntimeError, match="no index"):
        BM25Retriever().retrieve("cats", 1)


def test_latency_report(monkeypatch):
    retriever = build()
    calls = []
    original = retriever.retrieve
    monkeypatch.setattr(retriever, "retrieve", lambda q, k: calls.append((q, k)) or original(q, k))
    queries = ["cats", "dogs", "markets"]
    report = benchmark_latency(retriever, queries, k=5, n_warmup=2)

    assert calls == [(q, 5) for q in ["cats", "dogs", *queries]]
    assert (report.n_queries, report.n_warmup, report.k) == (3, 2, 5)
    assert 0 < report.p50_ms <= report.p95_ms
    assert report.qps == pytest.approx(1000 / report.mean_ms)
    with pytest.raises(ValueError, match="no queries"):
        benchmark_latency(retriever, [], k=5)
