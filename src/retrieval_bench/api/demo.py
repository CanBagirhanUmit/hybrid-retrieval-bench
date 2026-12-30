"""Built-in corpus and stand-in retriever of the demo mode, which needs no downloads.

Nothing here is part of the benchmark. The passages were written for this demo and are not taken
from SciFact or FiQA.
"""

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from retrieval_bench.retrievers.base import (
    Ranking,
    Searcher,
    check_corpus,
    doc_id_ranks,
    doc_ids_bytes,
    top_k_positions,
)

# (doc_id, title, text)
DEMO_CORPUS: tuple[tuple[str, str, str], ...] = (
    (
        "sci-01",
        "Low-dose aspirin and cardiovascular events",
        "Aspirin inhibits platelet aggregation. After a heart attack or ischemic stroke, a low "
        "daily dose lowers the risk of a second event, at the cost of more bleeding.",
    ),
    (
        "sci-02",
        "Lowering high blood pressure protects the brain",
        "Antihypertensive treatment reduces the incidence of stroke. The benefit grows with the "
        "size of the blood pressure reduction and is seen in older patients as well.",
    ),
    (
        "sci-03",
        "Statins and LDL cholesterol",
        "Statins block HMG-CoA reductase in the liver. Lower LDL cholesterol slows the growth of "
        "arterial plaques and prevents heart attacks.",
    ),
    (
        "sci-04",
        "Vitamin D and bone health",
        "Vitamin D supports calcium absorption in the gut. Severe deficiency causes rickets in "
        "children and softening of the bones in adults.",
    ),
    (
        "sci-05",
        "How mRNA vaccines train the immune system",
        "Lipid nanoparticles deliver messenger RNA into cells, which then produce a viral protein. "
        "The immune system learns to recognise it and forms antibodies and memory cells.",
    ),
    (
        "sci-06",
        "Antibiotic resistance in bacteria",
        "Overuse of antibiotics selects for resistant strains. Resistance genes spread between "
        "bacteria on plasmids, which makes common infections harder to treat.",
    ),
    (
        "sci-07",
        "The p53 tumour suppressor",
        "The TP53 gene encodes p53, a protein that halts the cell cycle after DNA damage. Its loss "
        "through mutation is one of the most frequent events in human cancer.",
    ),
    (
        "sci-08",
        "CRISPR-Cas9 genome editing",
        "A guide RNA directs the Cas9 enzyme to a matching DNA sequence, where it cuts both "
        "strands. Repair of the cut can disable a gene or insert a new sequence.",
    ),
    (
        "sci-09",
        "Sleep and memory consolidation",
        "During deep sleep the hippocampus replays recent experiences. People who sleep after "
        "studying remember more than people who stay awake.",
    ),
    (
        "fin-01",
        "Index funds versus actively managed funds",
        "An index fund tracks a market at very low cost. After fees, most actively managed funds "
        "trail their benchmark over long periods.",
    ),
    (
        "fin-02",
        "Paying off debt or investing first",
        "Paying down a credit card that charges 20 percent interest is a guaranteed 20 percent "
        "return. Few investments can match that, so expensive debt usually comes first.",
    ),
    (
        "fin-03",
        "What an emergency fund is for",
        "Cash that covers three to six months of expenses protects a household against job loss or "
        "a sudden repair bill. It belongs in a savings account, not in shares.",
    ),
    (
        "fin-04",
        "Fixed and adjustable rate mortgages",
        "A fixed rate mortgage keeps the same payment for the whole term. An adjustable rate often "
        "starts lower but can rise when central banks tighten policy.",
    ),
    (
        "fin-05",
        "Why bond prices fall when rates rise",
        "New bonds pay more after interest rates go up, so existing bonds with lower coupons "
        "become less attractive and trade at a discount.",
    ),
    (
        "fin-06",
        "Stock dividends and total return",
        "A dividend is a share of the profit that a company pays to its owners. The share price "
        "drops by about the same amount on the ex-dividend date.",
    ),
    (
        "fin-07",
        "Diversification lowers risk",
        "Holding many companies across sectors and countries reduces the damage that a single "
        "bankruptcy can do. It does not remove the risk of a market crash.",
    ),
    (
        "fin-08",
        "Deducting home office costs",
        "Self-employed people can often deduct part of their rent and utilities when a room is "
        "used only for work. Keep receipts and check the rules of your tax authority.",
    ),
    (
        "fin-09",
        "Inflation and the value of cash",
        "When prices rise by three percent a year, money without interest loses about a quarter "
        "of its purchasing power within ten years.",
    ),
)


class CharTfidfRetriever(Searcher):
    """Cosine similarity of TF-IDF weighted character n-grams.

    A deterministic, CPU-only stand-in for a second retriever. It matches word fragments, not
    meaning, and is not a substitute for a neural encoder. The matrix is dense, so it suits only
    very small corpora.
    """

    def __init__(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        check_corpus(doc_ids, texts)
        self._doc_ids = list(doc_ids)
        self._tie_rank = doc_id_ranks(self._doc_ids)
        counts = [self._ngrams(text) for text in texts]
        self._vocabulary = {gram: i for i, gram in enumerate(sorted(set().union(*counts)))}
        frequency = np.zeros((len(counts), len(self._vocabulary)))
        for row, grams in enumerate(counts):
            for gram, count in grams.items():
                frequency[row, self._vocabulary[gram]] = count
        n_containing = (frequency > 0).sum(axis=0)
        self._idf = np.log((1 + len(counts)) / (1 + n_containing)) + 1
        self._matrix = self._weight(frequency)

    @staticmethod
    def _ngrams(text: str) -> Counter[str]:
        """Character 3- to 5-grams within words, with a space marking each word boundary."""
        words = [f" {word} " for word in re.findall(r"\w+", text.lower())]
        return Counter(
            word[i : i + n] for word in words for n in (3, 4, 5) for i in range(len(word) - n + 1)
        )

    def _weight(self, frequency: np.ndarray) -> np.ndarray:
        weighted = np.log1p(frequency) * self._idf
        norm = np.linalg.norm(weighted, axis=-1, keepdims=True)
        return weighted / np.where(norm == 0, 1, norm)

    def retrieve(self, query: str, k: int) -> Ranking:
        frequency = np.zeros(len(self._vocabulary))
        for gram, count in self._ngrams(query).items():
            if gram in self._vocabulary:
                frequency[self._vocabulary[gram]] = count
        # Rounded, because identical rows can differ in the last bits and then break ties at random.
        scores = np.round(self._matrix @ self._weight(frequency), 12)
        best = top_k_positions(scores, k, self._tie_rank)
        return [(self._doc_ids[i], float(scores[i])) for i in best if scores[i] > 0]

    def memory_footprint_bytes(self) -> int:
        """Matrix, weights and doc_ids. Excludes the small n-gram vocabulary."""
        arrays = self._matrix.nbytes + self._idf.nbytes + self._tie_rank.nbytes
        return arrays + doc_ids_bytes(self._doc_ids)
