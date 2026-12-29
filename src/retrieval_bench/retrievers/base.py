"""Interface shared by all retrievers, and a single-query latency benchmark."""

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from tqdm import tqdm

Ranking = list[tuple[str, float]]  # (doc_id, score), best first


class Retriever(ABC):
    """Ranks documents for text queries. Every ranking uses the exact doc_ids given to index."""

    @abstractmethod
    def index(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        """Build the index, replacing any previous one."""

    @abstractmethod
    def retrieve(self, query: str, k: int) -> Ranking:
        """Return at most k documents, best first."""

    def retrieve_batch(
        self, queries: Sequence[str], k: int, show_progress: bool = False
    ) -> list[Ranking]:
        """Return one ranking per query. Override this where batching is faster."""
        return [
            self.retrieve(query, k)
            for query in tqdm(queries, desc="retrieve", disable=not show_progress)
        ]

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist the index to a directory."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> Self:
        """Restore an index written by ``save``."""

    @abstractmethod
    def memory_footprint_bytes(self) -> int:
        """Approximate RAM held by the index."""


def top_k_positions(scores: np.ndarray, k: int, tie_rank: np.ndarray) -> np.ndarray:
    """Positions of the k highest scores. Equal scores are ordered by ascending ``tie_rank``.

    A plain ``argpartition`` picks arbitrarily among documents tied at the cutoff.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    positions = np.arange(len(scores))
    if len(scores) > k:
        threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
        positions = np.flatnonzero(scores >= threshold)
    order = np.lexsort((tie_rank[positions], -scores[positions]))
    return positions[order[:k]]


@dataclass(frozen=True)
class LatencyReport:
    n_queries: int
    n_warmup: int
    k: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    qps: float


def benchmark_latency(
    retriever: Retriever, queries: Sequence[str], k: int, n_warmup: int = 50
) -> LatencyReport:
    """Time ``retrieve`` one query at a time, from raw text to ranked doc_ids.

    The first ``n_warmup`` queries run once untimed. QPS is sequential single-client throughput.
    """
    if not queries:
        raise ValueError("no queries to time")
    warmup = queries[:n_warmup]
    for query in warmup:
        retriever.retrieve(query, k)

    seconds = np.empty(len(queries))
    for i, query in enumerate(queries):
        start = time.perf_counter()
        retriever.retrieve(query, k)
        seconds[i] = time.perf_counter() - start

    p50, p95 = np.percentile(seconds, [50, 95]) * 1000
    return LatencyReport(
        n_queries=len(queries),
        n_warmup=len(warmup),
        k=k,
        p50_ms=float(p50),
        p95_ms=float(p95),
        mean_ms=float(seconds.mean() * 1000),
        qps=float(len(queries) / seconds.sum()),
    )
