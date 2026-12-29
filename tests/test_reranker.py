import math
from types import SimpleNamespace

import pytest
import torch

from retrieval_bench.config import RerankerConfig
from retrieval_bench.retrievers.bm25 import BM25Retriever
from retrieval_bench.retrievers.hybrid import HybridRetriever, rrf_fusion
from retrieval_bench.retrievers.reranker import CrossEncoder, RerankingRetriever

DOCS = {
    "a": "cats purr",
    "b": "cats chase dogs dogs",
    "c": "dogs bark",
    "d": "",
    "e": "cats dogs dogs dogs",
}


class CountToken(torch.nn.Module):
    """The logit is the number of times a token occurs in the document segment."""

    def __init__(self, token_id, n_labels=1, scale=1.0):
        super().__init__()
        self.token_id, self.n_labels, self.scale = token_id, n_labels, scale
        self.batches = []

    def forward(self, input_ids, attention_mask, token_type_ids):
        self.batches.append(tuple(input_ids.shape))
        count = ((input_ids == self.token_id) & (token_type_ids == 1)).sum(dim=1, keepdim=True)
        return SimpleNamespace(logits=count.float().expand(-1, self.n_labels) * self.scale)


@pytest.fixture
def make_encoder(tokenizer):
    def make(top_k=50, batch_size=50, max_length=32, **model_args):
        config = RerankerConfig(
            model="tiny", revision="none", top_k=top_k, batch_size=batch_size, max_length=max_length
        )
        model = CountToken(tokenizer.convert_tokens_to_ids("dogs"), **model_args)
        return CrossEncoder(model, tokenizer, config, torch.device("cpu"))

    return make


@pytest.fixture
def bm25():
    retriever = BM25Retriever()
    retriever.index(list(DOCS), list(DOCS.values()))
    return retriever


def test_scores_keep_input_order_across_batches(make_encoder):
    encoder = make_encoder(batch_size=2)
    assert encoder.score("dogs cats", list(DOCS.values())) == [0.0, 2.0, 1.0, 0.0, 3.0]
    assert [batch[0] for batch in encoder.model.batches] == [2, 2, 1]
    assert encoder.score("dogs", []) == []


def test_long_documents_are_truncated(make_encoder):
    encoder = make_encoder(max_length=10)
    (score,) = encoder.score("cats", ["dogs " * 100])
    assert encoder.model.batches == [(1, 10)]
    assert score == 6.0  # 10 tokens minus [CLS], the query and two [SEP]


def test_unusable_logits_are_rejected(make_encoder):
    with pytest.raises(ValueError, match="one logit"):
        make_encoder(n_labels=2).score("cats", ["dogs"])
    with pytest.raises(FloatingPointError):
        make_encoder(scale=math.nan).score("cats", ["dogs"])


def test_candidates_are_reordered_by_logit(bm25, make_encoder):
    reranker = RerankingRetriever(bm25, make_encoder(), DOCS)
    assert bm25.retrieve("cats", 10)[0][0] == "a"
    assert reranker.retrieve("cats", 10) == [("e", 3.0), ("b", 2.0), ("a", 0.0)]
    assert reranker.retrieve("cats", 1) == [("e", 3.0)]


def test_only_the_top_k_candidates_are_scored(bm25, make_encoder):
    encoder = make_encoder(top_k=2)
    reranker = RerankingRetriever(bm25, encoder, DOCS)
    ranking = reranker.retrieve("cats", 10)
    assert {d for d, _ in ranking} == {d for d, _ in bm25.retrieve("cats", 2)}
    assert encoder.model.batches[0][0] == 2


def test_ties_are_broken_by_doc_id(make_encoder):
    texts = dict.fromkeys(["z", "y", "x"], "dogs")
    first_stage = BM25Retriever()
    first_stage.index(["z", "y", "x"], ["dogs", "dogs dogs", "dogs cats"])
    reranker = RerankingRetriever(first_stage, make_encoder(), texts)
    assert [d for d, _ in reranker.retrieve("dogs", 10)] == ["x", "y", "z"]


def test_empty_documents_and_empty_candidate_lists(bm25, make_encoder):
    assert make_encoder().score("cats", ["", ""]) == [0.0, 0.0]
    reranker = RerankingRetriever(bm25, make_encoder(), DOCS)
    assert reranker.retrieve("markets", 10) == []


def test_composition_with_a_hybrid_first_stage(bm25, make_encoder):
    hybrid = HybridRetriever(bm25, bm25, rrf_fusion)
    reranker = RerankingRetriever(hybrid, make_encoder(), DOCS)
    assert [d for d, _ in reranker.retrieve("cats", 10)] == ["e", "b", "a"]
    assert reranker.memory_footprint_bytes() == hybrid.memory_footprint_bytes()
    assert len(reranker.stage_seconds) == 1
    assert all(seconds > 0 for seconds in reranker.stage_seconds[0])
