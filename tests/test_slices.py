import pytest

from retrieval_bench.config import BM25Config
from retrieval_bench.eval.slices import (
    RankDrop,
    content_tokens,
    has_numeric_token,
    lexical_overlap,
    median_split,
    relevant_overlaps,
    relevant_ranks,
    select_rank_drops,
    select_wins,
    word_count,
)
from retrieval_bench.retrievers.bm25 import BM25Retriever

DOCS = {
    "d1": "Cats are chasing the dogs.",
    "d2": "Stock markets crashed in 2008",
    "d3": "",
    "d4": "A dog barked",
}


def test_content_tokens_drop_stopwords_and_stem():
    chasing, empty = content_tokens(["The cats are CHASING a cat", ""])
    assert chasing == {"cat", "chase"}
    assert empty == set()


@pytest.mark.parametrize("config", [BM25Config(), BM25Config(stemmer=None, stopwords=None)])
def test_content_tokens_match_the_bm25_tokenizer(config):
    texts = list(DOCS.values())
    expected = [set(tokens) for tokens in BM25Retriever(config)._tokenize(texts)]
    assert content_tokens(texts, config) == expected


def test_lexical_overlap_takes_the_best_document():
    query = {"cat", "chase", "dog", "ball"}
    assert lexical_overlap(query, [{"cat"}, {"cat", "dog", "fish"}]) == 0.5
    # Coverage by different documents does not add up.
    assert lexical_overlap(query, [{"cat", "chase"}, {"dog", "ball"}]) == 0.5
    assert lexical_overlap(query, [query | {"fish"}]) == 1.0
    assert lexical_overlap(query, []) == 0.0
    assert lexical_overlap(set(), [{"cat"}]) == 0.0


def test_relevant_overlaps_ignore_documents_judged_not_relevant():
    queries = {"q1": "are the cats chasing a dog", "q2": "market crash", "q3": "dogs"}
    qrels = {"q1": {"d1": 1, "d4": 1}, "q2": {"d2": 1}, "q3": {"d1": 0, "d3": 1}}
    assert relevant_overlaps(queries, qrels, DOCS) == {"q1": 1.0, "q2": 1.0, "q3": 0.0}


def test_word_count_includes_stopwords():
    assert word_count("What is the P/E ratio?") == 6
    assert word_count("") == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a 5% increase", True),
        ("percent sign %", True),
        ("IL-6 signalling", True),
        ("my 401k", True),
        ("two hundred percent", False),
        ("", False),
    ],
)
def test_has_numeric_token(text, expected):
    assert has_numeric_token(text) is expected


def test_median_split_is_a_partition():
    split = median_split({"b": 0.2, "a": 0.1, "d": 0.9, "c": 0.4})
    assert split.threshold == pytest.approx(0.3)
    assert (split.low, split.high) == (("a", "b"), ("c", "d"))


def test_median_split_keeps_ties_together():
    split = median_split({"a": 1, "b": 2, "c": 2, "d": 2, "e": 3})
    assert split.threshold == 2.0
    assert (split.low, split.high) == (("a", "b", "c", "d"), ("e",))
    with pytest.raises(ValueError):
        median_split({})


def test_relevant_ranks():
    assert relevant_ranks(["d4", "d1", "d2"], {"d1": 1, "d2": 2, "d4": 0, "d9": 1}) == {
        "d1": 2,
        "d2": 3,
    }


def test_select_wins_orders_by_margin_then_tie_break_then_id():
    scores = {
        "a": {"q1": 1.0, "q2": 1.0, "q3": 0.5, "q4": 0.3, "q5": 0.1 + 0.2, "q6": 1.0},
        "b": {"q1": 0.0, "q2": 0.0, "q3": 0.0, "q4": 0.6, "q5": 0.3, "q6": 0.0},
    }
    # q4 is a loss and q5 a floating-point tie.
    assert select_wins(scores, "a", ["b"]) == ["q1", "q2", "q6", "q3"]
    assert select_wins(scores, "a", ["b"], {"q1": 0.9, "q2": 0.1, "q6": 0.9}) == [
        "q2",
        "q1",
        "q6",
        "q3",
    ]
    assert select_wins(scores, "b", ["a"]) == ["q4"]


def test_select_wins_must_beat_every_loser():
    scores = {
        "hybrid": {"q1": 1.0, "q2": 0.8, "q3": 0.5},
        "bm25": {"q1": 0.2, "q2": 0.0, "q3": 0.0},
        "dense": {"q1": 0.9, "q2": 0.3, "q3": 0.5},
    }
    assert select_wins(scores, "hybrid", ["bm25", "dense"]) == ["q2", "q1"]
    with pytest.raises(ValueError):
        select_wins(scores, "hybrid", [])


def test_select_rank_drops():
    filler = [f"x{i}" for i in range(20)]
    dense = {"q1": ["r", *filler], "q2": ["r", *filler], "q3": ["x0", "r"], "q4": ["r", "x0"]}
    fused = {"q1": ["r", *filler], "q2": ["r", *filler], "q3": ["r", "x0"], "q4": ["r", "x0"]}
    reranked = {
        "q1": [*filler[:11], "r"],
        "q2": [*filler[:14], "r"],
        "q3": [*filler[:14], "r"],  # not first in the dense ranking
        "q4": ["x0"],  # never rescored
    }
    qrels = {q: {"r": 1, "x0": 0} for q in dense}
    assert select_rank_drops([dense, fused], reranked, qrels) == [
        RankDrop("q2", "r", (1, 1), 15),
        RankDrop("q1", "r", (1, 1), 12),
    ]
    assert select_rank_drops([dense], reranked, qrels, max_rank_before=2, min_rank_after=15) == [
        RankDrop("q2", "r", (1,), 15),
        RankDrop("q3", "r", (2,), 15),
    ]
    with pytest.raises(ValueError):
        select_rank_drops([], reranked, qrels)
