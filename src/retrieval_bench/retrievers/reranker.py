"""Second-stage reranking with a cross-encoder, in plain PyTorch."""

import time
from collections.abc import Mapping, Sequence
from typing import Any, Self

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from retrieval_bench.config import RerankerConfig
from retrieval_bench.retrievers.base import Ranking, Searcher, rank_by_score
from retrieval_bench.retrievers.torch_utils import autocast, resolve_device, synchronize


class CrossEncoder:
    """Scores (query, document) pairs with a single-logit sequence classifier."""

    def __init__(self, model: Any, tokenizer: Any, config: RerankerConfig, device: torch.device):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    @classmethod
    def from_config(cls, config: RerankerConfig, device: torch.device | None = None) -> Self:
        tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            config.model, revision=config.revision, dtype=torch.float32, use_safetensors=True
        )
        return cls(model, tokenizer, config, device or resolve_device())

    @torch.inference_mode()
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Raw logits, one per text."""
        chunks = []
        for start in range(0, len(texts), self.config.batch_size):
            batch_texts = list(texts[start : start + self.config.batch_size])
            batch = self.tokenizer(
                [query] * len(batch_texts),
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            ).to(self.device)
            with autocast(self.device, self.config.fp16):
                logits = self.model(**batch).logits
            if logits.shape != (len(batch_texts), 1):
                raise ValueError(f"expected one logit per pair, got shape {tuple(logits.shape)}")
            chunks.append(logits[:, 0].float())
        if not chunks:
            return []
        scores = torch.cat(chunks)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("the cross-encoder produced non-finite logits")
        return scores.tolist()


class RerankingRetriever(Searcher):
    """Re-sorts the first stage's top ``config.top_k`` by logit, breaking ties by doc_id.

    Only reranked documents are returned, so rankings hold at most ``top_k`` documents and
    metrics beyond that cutoff are limited by it.
    """

    def __init__(
        self, first_stage: Searcher, cross_encoder: CrossEncoder, texts: Mapping[str, str]
    ) -> None:
        self.first_stage = first_stage
        self.cross_encoder = cross_encoder
        self.texts = texts
        # (first stage, second stage) seconds of every retrieve call, in call order.
        self.stage_seconds: list[tuple[float, float]] = []

    def retrieve(self, query: str, k: int) -> Ranking:
        device = self.cross_encoder.device
        synchronize(device)
        start = time.perf_counter()
        candidates = [
            doc_id
            for doc_id, _ in self.first_stage.retrieve(query, self.cross_encoder.config.top_k)
        ]
        synchronize(device)
        middle = time.perf_counter()
        scores = self.cross_encoder.score(query, [self.texts[doc_id] for doc_id in candidates])
        ranking = rank_by_score(zip(candidates, scores, strict=True), k)
        synchronize(device)
        self.stage_seconds.append((middle - start, time.perf_counter() - middle))
        return ranking

    def memory_footprint_bytes(self) -> int:
        """The first stage's index. The corpus text it also needs is not counted."""
        return self.first_stage.memory_footprint_bytes()
