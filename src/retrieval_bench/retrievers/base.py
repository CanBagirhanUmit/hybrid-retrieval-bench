"""Interfaces shared by all retrievers, and a single-query latency benchmark."""

import hashlib
import json
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from tqdm import tqdm

Ranking = list[tuple[str, float]]  # (doc_id, score), best first


class Searcher(ABC):
    """Ranks documents for text queries. Fusion and reranking compose searchers."""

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
    def memory_footprint_bytes(self) -> int:
        """Approximate memory held by the index, excluding model weights."""


class Retriever(Searcher):
    """A searcher with its own index. Rankings use the exact doc_ids given to ``index``."""

    @abstractmethod
    def index(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        """Build the index, replacing any previous one."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist the index to a directory."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> Self:
        """Restore an index written by ``save``."""


def check_corpus(doc_ids: Sequence[str], texts: Sequence[str]) -> None:
    if len(doc_ids) != len(texts):
        raise ValueError(f"got {len(doc_ids)} doc_ids but {len(texts)} texts")
    if any(not isinstance(doc_id, str) for doc_id in doc_ids):
        raise TypeError("doc_ids must be str")
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("doc_ids must be unique")


def corpus_fingerprint(doc_ids: Sequence[str], texts: Sequence[str]) -> str:
    """Hash of the indexed content, used to detect an index built from other data."""
    digest = hashlib.sha256()
    for doc_id, text in zip(doc_ids, texts, strict=True):
        digest.update(json.dumps([doc_id, text]).encode("ascii"))
    return digest.hexdigest()


def doc_id_ranks(doc_ids: Sequence[str]) -> np.ndarray:
    """Position of each doc_id in sorted order, the ``tie_rank`` of ``top_k_positions``."""
    ranks = np.empty(len(doc_ids), dtype=np.int64)
    ranks[sorted(range(len(doc_ids)), key=doc_ids.__getitem__)] = np.arange(len(doc_ids))
    return ranks


def doc_ids_bytes(doc_ids: list[str]) -> int:
    """RAM of a doc_id list, including Python object overhead."""
    return sys.getsizeof(doc_ids) + sum(map(sys.getsizeof, doc_ids))


def rank_by_score(scores: Iterable[tuple[str, float]], k: int) -> Ranking:
    """The k best (doc_id, score) pairs, with equal scores ordered by doc_id."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:k]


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
    retriever: Searcher,
    queries: Sequence[str],
    k: int,
    n_warmup: int = 50,
    synchronize: Callable[[], None] = lambda: None,
) -> LatencyReport:
    """Time ``retrieve`` one query at a time, from raw text to ranked doc_ids.

    The first ``n_warmup`` queries run once untimed. QPS is sequential single-client throughput.
    ``synchronize`` runs before each clock reading and must block until pending GPU work is done.
    """
    if not queries:
        raise ValueError("no queries to time")
    warmup = queries[:n_warmup]
    for query in warmup:
        retriever.retrieve(query, k)

    seconds = np.empty(len(queries))
    for i, query in enumerate(queries):
        synchronize()
        start = time.perf_counter()
        retriever.retrieve(query, k)
        synchronize()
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
