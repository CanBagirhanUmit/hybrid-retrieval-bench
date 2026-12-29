"""Integrity checks for normalized retrieval datasets."""

import logging
import re
from collections.abc import Iterable
from itertools import combinations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from retrieval_bench.data.loader import RetrievalDataset

logger = logging.getLogger(__name__)

_WORD = re.compile(r"\w+")


class DataIntegrityError(ValueError):
    """Raised when a dataset breaks an invariant that evaluation depends on."""


class LengthStats(BaseModel):
    """Length percentiles in ``\\w+`` word tokens, before stopword removal or stemming."""

    p50: float
    p95: float


class SplitReport(BaseModel):
    n_qrels: int
    n_positive_qrels: int
    n_queries_total: int
    n_queries_evaluated: int
    n_orphan_query_ids: int
    n_orphan_doc_ids: int
    n_duplicate_pairs: int
    n_positive_qrels_to_empty_docs: int


class ValidationReport(BaseModel):
    """Check results. ``errors`` make a dataset unusable; ``warnings`` are upstream quirks."""

    dataset: str
    passed: bool
    errors: list[str]
    warnings: list[str]
    n_docs: int
    n_empty_docs: int
    n_duplicate_doc_ids: int
    n_queries: int
    n_duplicate_query_ids: int
    doc_tokens: LengthStats
    query_tokens: LengthStats
    splits: dict[str, SplitReport]
    query_id_overlap: dict[str, int]
    query_text_overlap: dict[str, int]

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise DataIntegrityError(f"{self.dataset}: " + "; ".join(self.errors))


def _length_stats(texts: Iterable[str]) -> LengthStats:
    lengths = [len(_WORD.findall(text)) for text in texts]
    if not lengths:
        return LengthStats(p50=0.0, p95=0.0)
    p50, p95 = np.percentile(lengths, [50, 95])
    return LengthStats(p50=float(p50), p95=float(p95))


def _check_split(
    frame: pd.DataFrame, doc_ids: set[str], query_ids: set[str], empty_docs: set[str]
) -> SplitReport:
    positive = frame[frame["score"] > 0]
    referenced_queries = set(frame["query_id"])
    return SplitReport(
        n_qrels=len(frame),
        n_positive_qrels=len(positive),
        n_queries_total=len(referenced_queries),
        n_queries_evaluated=positive["query_id"].nunique(),
        n_orphan_query_ids=len(referenced_queries - query_ids),
        n_orphan_doc_ids=len(set(frame["doc_id"]) - doc_ids),
        n_duplicate_pairs=int(frame.duplicated(["query_id", "doc_id"]).sum()),
        n_positive_qrels_to_empty_docs=int(positive["doc_id"].isin(empty_docs).sum()),
    )


def validate_dataset(dataset: RetrievalDataset) -> ValidationReport:
    """Run every check and return a report. Call ``raise_if_failed`` to enforce it."""
    corpus, queries = dataset.corpus, dataset.queries
    texts = dataset.doc_texts()
    empty_docs = {i for i, text in zip(corpus["doc_id"], texts, strict=True) if not text}
    n_duplicate_docs = int(corpus["doc_id"].duplicated().sum())
    n_duplicate_queries = int(queries["query_id"].duplicated().sum())
    errors: list[str] = []
    warnings: list[str] = []

    id_columns = [("corpus", corpus["doc_id"]), ("queries", queries["query_id"])]
    for split, frame in dataset.qrels.items():
        id_columns += [(f"{split} qrels", frame["query_id"]), (f"{split} qrels", frame["doc_id"])]
    for table, column in id_columns:
        if any(not isinstance(i, str) or i != i.strip() or not i for i in column):
            errors.append(f"{table}: {column.name} has values that are not stripped strings")

    if n_duplicate_docs:
        errors.append(f"{n_duplicate_docs} duplicate doc_ids in corpus")
    if n_duplicate_queries:
        errors.append(f"{n_duplicate_queries} duplicate query_ids in queries")
    if empty_docs:
        warnings.append(f"{len(empty_docs)} documents have no title or text")
    if not dataset.qrels:
        errors.append("no qrel splits")

    doc_ids, query_ids = set(corpus["doc_id"]), set(queries["query_id"])
    splits = {}
    for split, frame in dataset.qrels.items():
        report = _check_split(frame, doc_ids, query_ids, empty_docs)
        splits[split] = report
        if report.n_orphan_query_ids:
            errors.append(f"{split}: {report.n_orphan_query_ids} query_ids missing from queries")
        if report.n_orphan_doc_ids:
            errors.append(f"{split}: {report.n_orphan_doc_ids} doc_ids missing from corpus")
        if report.n_duplicate_pairs:
            errors.append(f"{split}: {report.n_duplicate_pairs} duplicate (query, doc) qrels")
        if not report.n_queries_evaluated:
            errors.append(f"{split}: no query has a positive qrel")
        if report.n_positive_qrels_to_empty_docs:
            warnings.append(
                f"{split}: {report.n_positive_qrels_to_empty_docs} positive qrels point to "
                "empty documents, which text retrieval cannot find"
            )
        logger.info(
            "%s/%s: %d queries, %d evaluated",
            dataset.name,
            split,
            report.n_queries_total,
            report.n_queries_evaluated,
        )

    # IDs can be disjoint while the same question appears in two splits, so check text as well.
    text_by_id = dict(
        zip(queries["query_id"], queries["text"].str.lower().str.split().str.join(" "), strict=True)
    )
    split_ids = {split: set(dataset.qrels[split]["query_id"]) for split in splits}
    split_texts = {
        split: {text_by_id[i] for i in ids if i in text_by_id} for split, ids in split_ids.items()
    }
    id_overlap, text_overlap = {}, {}
    for a, b in combinations(splits, 2):
        pair = f"{a}/{b}"
        id_overlap[pair] = len(split_ids[a] & split_ids[b])
        text_overlap[pair] = len(split_texts[a] & split_texts[b])
        if id_overlap[pair]:
            errors.append(f"{pair}: {id_overlap[pair]} query_ids appear in both splits")
        if text_overlap[pair]:
            warnings.append(
                f"{pair}: {text_overlap[pair]} query texts appear in both splits; "
                "exclude them from any training data"
            )

    for message in errors:
        logger.error("%s: %s", dataset.name, message)
    for message in warnings:
        logger.warning("%s: %s", dataset.name, message)

    return ValidationReport(
        dataset=dataset.name,
        passed=not errors,
        errors=errors,
        warnings=warnings,
        n_docs=len(corpus),
        n_empty_docs=len(empty_docs),
        n_duplicate_doc_ids=n_duplicate_docs,
        n_queries=len(queries),
        n_duplicate_query_ids=n_duplicate_queries,
        doc_tokens=_length_stats(texts),
        query_tokens=_length_stats(queries["text"]),
        splits=splits,
        query_id_overlap=id_overlap,
        query_text_overlap=text_overlap,
    )
