"""Query slices and case selection for error analysis. Everything here is deterministic.

The lexical-overlap slice looks at the relevant documents, so it explains results after the
fact. It cannot be computed for a live query and is not a routing signal.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from statistics import median

import bm25s
import Stemmer

from retrieval_bench.config import BM25Config
from retrieval_bench.eval.metrics import Qrels

_WORD = re.compile(r"\w+")
_NUMERIC = re.compile(r"[\d%]")


def content_tokens(texts: Sequence[str], config: BM25Config | None = None) -> list[set[str]]:
    """Distinct index terms of each text, using the tokenization of ``BM25Retriever``.

    With the default configuration these are lowercased words of two or more characters, without
    the 33 stopwords of the short Lucene list, reduced to their Snowball stem. Question words
    such as "how" are not on that list. BM25 scores them, so they count here too.
    """
    config = config or BM25Config()
    tokens = bm25s.tokenize(
        list(texts),
        stopwords=config.stopwords,
        stemmer=Stemmer.Stemmer(config.stemmer) if config.stemmer else None,
        return_ids=False,
        show_progress=False,
    )
    return [set(doc) for doc in tokens]


def lexical_overlap(query: AbstractSet[str], documents: Iterable[AbstractSet[str]]) -> float:
    """Largest share of the query's terms that a single document contains.

    0.0 for a query without content terms or without documents.
    """
    if not query:
        return 0.0
    return max((len(query & document) / len(query) for document in documents), default=0.0)


def relevant_overlaps(
    queries: Mapping[str, str],
    qrels: Qrels,
    doc_texts: Mapping[str, str],
    config: BM25Config | None = None,
) -> dict[str, float]:
    """``lexical_overlap`` of each query with its relevant documents (qrel score above 0)."""
    relevant = {q: [d for d, score in qrels[q].items() if score > 0] for q in queries}
    doc_ids = sorted({d for docs in relevant.values() for d in docs})
    doc_tokens = dict(
        zip(doc_ids, content_tokens([doc_texts[d] for d in doc_ids], config), strict=True)
    )
    query_tokens = content_tokens(list(queries.values()), config)
    return {
        q: lexical_overlap(tokens, [doc_tokens[d] for d in relevant[q]])
        for q, tokens in zip(queries, query_tokens, strict=True)
    }


def word_count(text: str) -> int:
    """Number of ``\\w+`` words, stopwords included, as in the dataset validation report."""
    return len(_WORD.findall(text))


def has_numeric_token(text: str) -> bool:
    """Whether the text contains a digit or a percent sign.

    This includes alphanumeric names such as ``IL-6`` or ``401k``. Spelled-out numbers do not
    count.
    """
    return _NUMERIC.search(text) is not None


@dataclass(frozen=True)
class MedianSplit:
    """``low`` holds values up to and including the threshold, ``high`` those above it.

    Tied values always stay together, so the halves can differ in size.
    """

    threshold: float
    low: tuple[str, ...]
    high: tuple[str, ...]


def median_split(values: Mapping[str, float]) -> MedianSplit:
    """Partition query_ids at the median value. The result does not depend on input order."""
    if not values:
        raise ValueError("no queries to split")
    threshold = float(median(values.values()))
    query_ids = sorted(values)
    return MedianSplit(
        threshold=threshold,
        low=tuple(q for q in query_ids if values[q] <= threshold),
        high=tuple(q for q in query_ids if values[q] > threshold),
    )


def relevant_ranks(ranked_doc_ids: Sequence[str], judged: Mapping[str, int]) -> dict[str, int]:
    """1-based rank of every relevant document in the ranking, best first."""
    return {d: rank for rank, d in enumerate(ranked_doc_ids, start=1) if judged.get(d, 0) > 0}


def select_wins(
    scores: Mapping[str, Mapping[str, float]],
    winner: str,
    losers: Sequence[str],
    tie_break: Mapping[str, float] | None = None,
) -> list[str]:
    """Queries on which ``winner`` scores strictly above every loser, clearest win first.

    ``scores`` is ``{system: {query_id: score}}``. Queries are ordered by the margin over the
    best loser, then by ascending ``tie_break``, then by query_id.
    """
    if not losers:
        raise ValueError("losers is empty")
    margins = {
        q: score - max(scores[loser][q] for loser in losers) for q, score in scores[winner].items()
    }
    tie_break = tie_break or {}
    # Rounding keeps floating-point noise from deciding the order of equal margins.
    return sorted(
        (q for q, margin in margins.items() if margin > 1e-12),
        key=lambda q: (-round(margins[q], 9), tie_break.get(q, 0.0), q),
    )


@dataclass(frozen=True)
class RankDrop:
    query_id: str
    doc_id: str
    ranks_before: tuple[int, ...]  # one per ranking in ``before``
    rank_after: int


def select_rank_drops(
    before: Sequence[Mapping[str, Sequence[str]]],
    after: Mapping[str, Sequence[str]],
    qrels: Qrels,
    max_rank_before: int = 1,
    min_rank_after: int = 11,
) -> list[RankDrop]:
    """Relevant documents that every ``before`` ranking has on top and ``after`` pushes down.

    Rankings are ``{query_id: doc_ids}``. A document counts if its rank is at most
    ``max_rank_before`` in all of ``before`` and at least ``min_rank_after`` in ``after``.
    Documents missing from ``after`` are skipped, because they were never rescored. The largest
    drop comes first, with ties ordered by query_id and doc_id.
    """
    if not before:
        raise ValueError("before is empty")
    drops = []
    for query_id, ranking in after.items():
        judged = qrels[query_id]
        ranks_after = relevant_ranks(ranking, judged)
        ranks_before = [relevant_ranks(run[query_id][:max_rank_before], judged) for run in before]
        for doc_id, rank_after in ranks_after.items():
            if rank_after >= min_rank_after and all(doc_id in ranks for ranks in ranks_before):
                earlier = tuple(ranks[doc_id] for ranks in ranks_before)
                drops.append(RankDrop(query_id, doc_id, earlier, rank_after))
    return sorted(drops, key=lambda d: (-d.rank_after, d.query_id, d.doc_id))
