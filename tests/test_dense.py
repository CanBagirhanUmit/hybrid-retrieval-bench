import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel

from retrieval_bench.config import DenseConfig
from retrieval_bench.retrievers.dense import DenseRetriever, TextEncoder, l2_normalize, pool

CPU = torch.device("cpu")
DOCS = {
    "d3": "cats chase dogs",
    "007": "cats purr",
    "7": "dogs bark",
    "empty": "",
    "d5": "stock markets crashed the markets crashed",
}


def make_config(**overrides):
    values = {"model": "tiny", "revision": "none", "pooling": "cls", "batch_size": 2}
    return DenseConfig(**(values | overrides))


@pytest.fixture
def bert():
    torch.manual_seed(0)
    return BertModel(
        BertConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=16,
        )
    )


@pytest.fixture
def make_retriever(bert, tokenizer):
    def make(docs=DOCS, **overrides):
        config = make_config(**({"max_length": 16} | overrides))
        retriever = DenseRetriever(TextEncoder(bert, tokenizer, config, CPU))
        retriever.index(list(docs), list(docs.values()))
        return retriever

    return make


class BagOfTokens(torch.nn.Module):
    """Hidden state of every token is the one-hot sum of the text's non-special tokens."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = scale
        self.batches = []

    def forward(self, input_ids, attention_mask, **_):
        self.batches.append(tuple(input_ids.shape))
        one_hot = torch.nn.functional.one_hot(input_ids, 32).float()
        one_hot[..., :5] = 0  # padding and special tokens
        total = one_hot.sum(dim=1, keepdim=True) * self.scale
        return SimpleNamespace(last_hidden_state=total.expand(-1, input_ids.shape[1], -1))


def test_pooling_modes():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [100.0, 100.0]], [[4.0, 0.0]] * 3])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    assert pool(hidden, mask, "cls").tolist() == [[1.0, 2.0], [4.0, 0.0]]
    assert pool(hidden, mask, "mean").tolist() == [[2.0, 4.0], [4.0, 0.0]]  # padding is ignored
    assert pool(hidden, torch.zeros(2, 3), "mean").tolist() == [[0.0, 0.0], [0.0, 0.0]]
    with pytest.raises(ValueError, match="pooling"):
        pool(hidden, mask, "max")


def test_l2_normalize():
    result = l2_normalize(torch.tensor([[3.0, 4.0], [0.0, 0.0]], dtype=torch.float16))
    assert result.dtype == torch.float32
    assert torch.allclose(result, torch.tensor([[0.6, 0.8], [0.0, 0.0]]))


def test_pooling_mode_changes_the_embedding(bert, tokenizer):
    cls, mean = (
        TextEncoder(bert, tokenizer, make_config(pooling=mode, max_length=16), CPU).encode(["cats"])
        for mode in ("cls", "mean")
    )
    assert not torch.allclose(cls, mean)


def test_embeddings_match_unbatched_encoding(bert, tokenizer):
    encoder = TextEncoder(bert, tokenizer, make_config(max_length=16), CPU)
    texts = list(DOCS.values())
    embeddings = encoder.encode(texts)
    assert embeddings.dtype == torch.float32
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(len(texts)), atol=1e-6)
    alone = torch.cat([encoder.encode([text]) for text in texts])
    assert torch.allclose(embeddings, alone, atol=1e-5)  # input order, no padding effects


def test_batches_are_sorted_by_length_and_truncated(tokenizer):
    model = BagOfTokens()
    encoder = TextEncoder(model, tokenizer, make_config(max_length=6), CPU)
    encoder.encode(["cats", "cats " * 50, "", "cats dogs bark"])
    assert model.batches == [(2, 6), (2, 3)]


def test_empty_documents_are_finite(make_retriever):
    ranking = make_retriever().retrieve("cats", 10)
    assert {doc_id for doc_id, _ in ranking} == set(DOCS)
    assert all(math.isfinite(score) and -1.001 <= score <= 1.001 for _, score in ranking)


def test_zero_vectors_score_zero(tokenizer):
    # This model maps an empty text to an all-zero vector, the worst case for normalization.
    retriever = DenseRetriever(TextEncoder(BagOfTokens(), tokenizer, make_config(), CPU))
    retriever.index(list(DOCS), list(DOCS.values()))
    scores = dict(retriever.retrieve("cats", 10))
    assert scores["empty"] == 0.0
    assert scores["007"] == pytest.approx(1 / math.sqrt(2))
    assert scores["d3"] == pytest.approx(1 / math.sqrt(3))
    assert all(score == 0.0 for _, score in retriever.retrieve("", 10))


def test_non_finite_embeddings_are_rejected(tokenizer):
    encoder = TextEncoder(BagOfTokens(scale=math.nan), tokenizer, make_config(), CPU)
    with pytest.raises(FloatingPointError):
        encoder.encode(["cats"])


def test_query_prefix_applies_to_queries_only(tokenizer):
    encoder = TextEncoder(BagOfTokens(), tokenizer, make_config(query_prefix="query: "), CPU)
    assert torch.equal(encoder.encode_query("cats"), encoder.encode(["query: cats"])[0])
    retriever = DenseRetriever(encoder)
    retriever.index(["a"], ["cats"])
    assert retriever.retrieve("cats", 1)[0][1] == pytest.approx(1 / math.sqrt(3))


def test_ties_are_broken_by_doc_id(tokenizer):
    retriever = DenseRetriever(TextEncoder(BagOfTokens(), tokenizer, make_config(), CPU))
    retriever.index(["c", "a", "d", "b"], ["cats"] * 4)
    assert [d for d, _ in retriever.retrieve("cats", 10)] == ["a", "b", "c", "d"]
    assert [d for d, _ in retriever.retrieve("cats", 2)] == ["a", "b"]


def test_batch_matches_single_queries(make_retriever):
    retriever = make_retriever()
    queries = ["cats", "stock markets crashed", ""]
    assert retriever.retrieve_batch(queries, 3) == [retriever.retrieve(q, 3) for q in queries]


def test_save_and_load_round_trip(tmp_path, make_retriever):
    retriever = make_retriever()
    retriever.save(tmp_path / "index")
    stored = np.load(tmp_path / "index" / "embeddings.npy")
    assert (stored.dtype, stored.shape) == (np.float32, (len(DOCS), 16))

    loaded = DenseRetriever.load(tmp_path / "index", retriever.encoder)
    assert loaded.retrieve("cats dogs", 10) == retriever.retrieve("cats dogs", 10)
    assert loaded.build_seconds == retriever.build_seconds > 0
    assert loaded.memory_footprint_bytes() > stored.nbytes

    other = SimpleNamespace(config=make_config(pooling="mean"), device=CPU)
    with pytest.raises(ValueError, match="configuration"):
        DenseRetriever.load(tmp_path / "index", other)


def test_stale_index_is_detected(tmp_path, make_retriever):
    retriever = make_retriever()
    config, fingerprint = retriever.encoder.config, retriever.fingerprint
    assert not DenseRetriever.is_current(tmp_path, config, fingerprint)
    retriever.save(tmp_path)
    assert DenseRetriever.is_current(tmp_path, config, fingerprint)
    assert not DenseRetriever.is_current(tmp_path, make_config(pooling="mean"), fingerprint)
    assert not DenseRetriever.is_current(tmp_path, config, "other corpus")


def test_invalid_use(bert, tokenizer):
    retriever = DenseRetriever(TextEncoder(bert, tokenizer, make_config(), CPU))
    with pytest.raises(RuntimeError, match="no index"):
        retriever.retrieve("cats", 1)
    with pytest.raises(ValueError, match="unique"):
        retriever.index(["a", "a"], ["cats", "dogs"])
    with pytest.raises(ValueError, match="no texts"):
        retriever.index([], [])
