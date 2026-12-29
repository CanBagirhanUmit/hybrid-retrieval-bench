"""BM25 baseline built on ``bm25s``."""

import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import bm25s
import numpy as np
import Stemmer

from retrieval_bench.config import BM25Config
from retrieval_bench.retrievers.base import Ranking, Retriever, top_k_positions

_METADATA = "retriever.json"


def corpus_fingerprint(doc_ids: Sequence[str], texts: Sequence[str]) -> str:
    """Hash of the indexed content, used to detect an index built from other data."""
    digest = hashlib.sha256()
    for doc_id, text in zip(doc_ids, texts, strict=True):
        digest.update(json.dumps([doc_id, text]).encode("ascii"))
    return digest.hexdigest()


class BM25Retriever(Retriever):
    """BM25 with optional stopword removal and stemming.

    Only documents that share a term with the query are returned, so a ranking can be shorter
    than k. ``bm25s.retrieve`` would fill it up with arbitrary zero-score documents. Ties are
    broken by doc_id, which keeps rankings reproducible.
    """

    def __init__(self, config: BM25Config | None = None) -> None:
        self.config = config or BM25Config()
        self.fingerprint: str | None = None
        self._stemmer = Stemmer.Stemmer(self.config.stemmer) if self.config.stemmer else None
        self._bm25: bm25s.BM25 | None = None
        self._doc_ids: list[str] = []
        self._tie_rank = np.empty(0, dtype=np.int64)

    def _tokenize(self, texts: Sequence[str]) -> list[list[str]]:
        return bm25s.tokenize(
            list(texts),
            stopwords=self.config.stopwords,
            stemmer=self._stemmer,
            return_ids=False,
            show_progress=False,
        )

    def _set_doc_ids(self, doc_ids: list[str]) -> None:
        self._doc_ids = doc_ids
        self._tie_rank = np.empty(len(doc_ids), dtype=np.int64)
        self._tie_rank[sorted(range(len(doc_ids)), key=doc_ids.__getitem__)] = np.arange(
            len(doc_ids)
        )

    def index(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        if len(doc_ids) != len(texts):
            raise ValueError(f"got {len(doc_ids)} doc_ids but {len(texts)} texts")
        if any(not isinstance(doc_id, str) for doc_id in doc_ids):
            raise TypeError("doc_ids must be str")
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("doc_ids must be unique")

        tokens = self._tokenize(texts)
        # Sorted, because bm25s numbers terms in set order, which changes between processes.
        vocabulary = {term: i for i, term in enumerate(sorted({t for doc in tokens for t in doc}))}
        if not vocabulary:
            raise ValueError("corpus contains no indexable terms")
        token_ids = [[vocabulary[term] for term in doc] for doc in tokens]

        bm25 = bm25s.BM25(method=self.config.method, k1=self.config.k1, b=self.config.b)
        bm25.index((token_ids, vocabulary), show_progress=False)
        self._bm25 = bm25
        self._set_doc_ids(list(doc_ids))
        self.fingerprint = corpus_fingerprint(doc_ids, texts)

    def _require_index(self) -> bm25s.BM25:
        if self._bm25 is None:
            raise RuntimeError("no index: call index() or load() first")
        return self._bm25

    def retrieve(self, query: str, k: int) -> Ranking:
        bm25 = self._require_index()
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        term_ids = bm25.get_tokens_ids(self._tokenize([query])[0])
        if not term_ids:
            return []
        scores = bm25.get_scores_from_ids(term_ids)
        matching = np.flatnonzero(scores > 0)
        best = matching[top_k_positions(scores[matching], k, self._tie_rank[matching])]
        return [(self._doc_ids[i], float(scores[i])) for i in best]

    def save(self, directory: Path) -> None:
        bm25 = self._require_index()
        directory.mkdir(parents=True, exist_ok=True)
        metadata = directory / _METADATA
        # Written last, so an interrupted save is not mistaken for a usable index.
        metadata.unlink(missing_ok=True)
        bm25.save(directory, show_progress=False)
        content = {
            "config": self.config.model_dump(),
            "bm25s_version": bm25s.__version__,
            "fingerprint": self.fingerprint,
            "doc_ids": self._doc_ids,
        }
        metadata.write_text(json.dumps(content), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> Self:
        content = json.loads((directory / _METADATA).read_text(encoding="utf-8"))
        retriever = cls(BM25Config.model_validate(content["config"]))
        retriever._bm25 = bm25s.BM25.load(directory, show_progress=False)
        retriever._set_doc_ids(content["doc_ids"])
        retriever.fingerprint = content["fingerprint"]
        return retriever

    @staticmethod
    def is_current(directory: Path, config: BM25Config, fingerprint: str) -> bool:
        """Whether a saved index matches this configuration, corpus and bm25s version."""
        metadata = directory / _METADATA
        if not metadata.exists():
            return False
        content = json.loads(metadata.read_text(encoding="utf-8"))
        return (
            content["config"] == config.model_dump()
            and content["fingerprint"] == fingerprint
            and content["bm25s_version"] == bm25s.__version__
        )

    def memory_footprint_bytes(self) -> int:
        """Score matrix, vocabulary and doc_ids, including Python object overhead."""
        bm25 = self._require_index()
        arrays = sum(a.nbytes for a in bm25.scores.values() if isinstance(a, np.ndarray))
        vocabulary = sys.getsizeof(bm25.vocab_dict) + sum(
            sys.getsizeof(term) + sys.getsizeof(i) for term, i in bm25.vocab_dict.items()
        )
        doc_ids = sys.getsizeof(self._doc_ids) + sum(map(sys.getsizeof, self._doc_ids))
        return arrays + vocabulary + doc_ids + self._tie_rank.nbytes
