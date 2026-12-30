"""Loads searchers for the API and runs queries against them, independent of HTTP."""

import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal, Self

from retrieval_bench.api.demo import DEMO_CORPUS, CharTfidfRetriever
from retrieval_bench.api.schemas import (
    BenchmarkSummaryResponse,
    CompareResponse,
    DocumentDelta,
    HealthResponse,
    Mode,
    PairwiseComparison,
    RankChange,
    SearchResponse,
    SearchResult,
    SkippedSystem,
    SystemInfo,
    SystemResults,
    SystemsResponse,
)
from retrieval_bench.config import ExperimentConfig, SystemConfig, load_config
from retrieval_bench.retrievers.base import Ranking, Searcher, corpus_fingerprint
from retrieval_bench.retrievers.bm25 import BM25Retriever
from retrieval_bench.retrievers.hybrid import HybridRetriever, linear_fusion, rrf_fusion

logger = logging.getLogger("uvicorn.error")

DEFAULT_SYSTEMS = (
    "bm25",
    "dense_bge_small",
    "dense_bge_base",
    "hybrid_linear_bge_base",
    "hybrid_rrf_bge_base",
)
SNIPPET_CHARS = 280
MIB = 2**20
_BENCHMARK_FILE = "benchmark_summary.json"
_SIGNIFICANCE_FILE = "significance_tests.json"
_WARMUP_QUERIES = ("does aspirin prevent stroke", "how do interest rates affect bonds", "p53")


class UnknownSystemError(LookupError):
    """The requested system is not loaded."""


class UnknownDatasetError(LookupError):
    """The benchmark has no results for the requested dataset."""


@dataclass(frozen=True)
class Settings:
    """Startup options, read from environment variables."""

    root: Path = Path(__file__).resolve().parents[3]
    mode: Literal["auto", "artifacts", "demo"] = "auto"
    dataset: str = "scifact"
    systems: tuple[str, ...] = ()  # empty: every default system

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Self:
        """Read ``RETRIEVAL_ROOT``, ``_MODE``, ``_DATASET`` and ``_SYSTEMS`` (comma-separated).

        The root is the directory with ``configs/``, ``reports/``, ``data/`` and ``artifacts/``.
        It defaults to the repository of an editable install.
        """
        mode = env.get("RETRIEVAL_MODE", "").strip().lower() or cls.mode
        if mode not in ("auto", "artifacts", "demo"):
            raise ValueError(f"RETRIEVAL_MODE must be auto, artifacts or demo, got {mode!r}")
        names = (name.strip() for name in env.get("RETRIEVAL_SYSTEMS", "").split(","))
        return cls(
            root=Path(env.get("RETRIEVAL_ROOT", "").strip() or cls.root),
            mode=mode,
            dataset=env.get("RETRIEVAL_DATASET", "").strip() or cls.dataset,
            systems=tuple(dict.fromkeys(name for name in names if name)),
        )

    def resolve_mode(self) -> Mode:
        """``auto`` means demo only if no processed dataset exists at all."""
        if self.mode != "auto":
            return self.mode
        processed = self.root / "data" / "processed"
        return "artifacts" if any(processed.glob("*/manifest.json")) else "demo"


@dataclass(frozen=True)
class LoadedSystem:
    name: str
    type: str
    description: str
    searcher: Searcher
    device: str = "cpu"
    demo_only: bool = False
    # Blocks until pending GPU work is done. Runs before each clock reading.
    synchronize: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class OfflineResults:
    """The benchmark results tracked in ``reports/data``."""

    benchmark: dict[str, Any]
    significance: dict[str, Any]

    @classmethod
    def load(cls, root: Path) -> Self:
        def read(name: str) -> dict[str, Any]:
            return json.loads((root / "reports" / "data" / name).read_text(encoding="utf-8"))

        return cls(read(_BENCHMARK_FILE), read(_SIGNIFICANCE_FILE))

    @property
    def alpha(self) -> float:
        """The linear fusion weight, frozen after tuning on the validation split."""
        return self.benchmark["configuration"]["fusion"]["alpha"]

    def summary(self, dataset: str | None) -> BenchmarkSummaryResponse:
        """Both files, optionally without the entries of other datasets."""
        available = list(self.benchmark["datasets"])
        if dataset is not None and dataset not in available:
            raise UnknownDatasetError(f"no results for dataset {dataset!r}; available: {available}")
        selected = available if dataset is None else [dataset]
        others = set(available) - set(selected)

        def keep(value: Any) -> Any:
            """Drop keys such as ``fiqa`` and ``fiqa/test`` at any depth."""
            if not isinstance(value, dict):
                return value
            return {k: keep(v) for k, v in value.items() if k.split("/")[0] not in others}

        benchmark = keep(self.benchmark)
        if dataset is not None:
            # Ranges over the splits of every dataset, which would be mistaken for this one's.
            benchmark.pop("latency_regimes_all_splits", None)
        return BenchmarkSummaryResponse(
            note="Offline benchmark results on SciFact and FiQA. They do not describe the corpus "
            "or the latency of this running service.",
            sources=[f"reports/data/{_BENCHMARK_FILE}", f"reports/data/{_SIGNIFICANCE_FILE}"],
            datasets=selected,
            benchmark=benchmark,
            significance=keep(self.significance),
        )


def make_snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """At most ``limit`` characters on one line, cut between words and marked with an ellipsis."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = text[:limit]
    # Dropping the last word, or one character of a single long word, makes room for the ellipsis.
    head = head.rsplit(" ", 1)[0] if " " in head else head[:-1]
    return head.rstrip(" ,;:.") + "…"


def jaccard(first: Sequence[str], second: Sequence[str]) -> float:
    """Shared share of all distinct documents. Two empty lists agree completely."""
    union = set(first) | set(second)
    return len(set(first) & set(second)) / len(union) if union else 1.0


def compare_rankings(
    baseline: str, baseline_ids: Sequence[str], system: str, system_ids: Sequence[str]
) -> PairwiseComparison:
    baseline_ranks = {doc_id: rank for rank, doc_id in enumerate(baseline_ids, start=1)}
    system_ranks = {doc_id: rank for rank, doc_id in enumerate(system_ids, start=1)}
    documents = []
    for doc_id in dict.fromkeys([*system_ids, *baseline_ids]):
        before, after = baseline_ranks.get(doc_id), system_ranks.get(doc_id)
        delta = None if before is None or after is None else before - after
        change: RankChange
        if before is None:
            change = "only_in_system"
        elif after is None:
            change = "only_in_baseline"
        elif delta == 0:
            change = "unchanged"
        else:
            change = "moved_up" if delta > 0 else "moved_down"
        documents.append(
            DocumentDelta(
                doc_id=doc_id,
                baseline_rank=before,
                system_rank=after,
                rank_delta=delta,
                change=change,
            )
        )
    return PairwiseComparison(
        baseline=baseline,
        system=system,
        jaccard_at_k=jaccard(baseline_ids, system_ids),
        n_shared=len(baseline_ranks.keys() & system_ranks.keys()),
        documents=documents,
    )


@dataclass
class SearchService:
    """A corpus and the systems that search it."""

    mode: Mode
    dataset: str
    documents: dict[str, tuple[str, str]]  # doc_id -> (title, text)
    systems: dict[str, LoadedSystem]
    offline: OfflineResults
    skipped: list[SkippedSystem] = field(default_factory=list)
    # Queries run one at a time: the stemmer and the tokenizers are not safe to share between
    # threads, and concurrent queries would distort each other's latency.
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if not self.systems:
            reasons = "; ".join(f"{s.name}: {s.reason}" for s in self.skipped)
            raise RuntimeError(f"no requested system could be loaded ({reasons})")

    def warm_up(self) -> None:
        """Run a few queries, so that the first request does not pay for lazy initialization."""
        for system in self.systems.values():
            for query in _WARMUP_QUERIES:
                self._run(system, query, 10)

    def _system(self, name: str) -> LoadedSystem:
        if name in self.systems:
            return self.systems[name]
        message = f"system {name!r} is not loaded; available: {list(self.systems)}"
        reasons = [s.reason for s in self.skipped if s.name == name]
        raise UnknownSystemError(f"{message}; skipped: {reasons[0]}" if reasons else message)

    def _run(self, system: LoadedSystem, query: str, k: int) -> tuple[Ranking, float]:
        with self._lock:
            system.synchronize()
            start = time.perf_counter()
            ranking = system.searcher.retrieve(query, k)
            system.synchronize()
            return ranking, (time.perf_counter() - start) * 1000

    def _results(self, ranking: Ranking) -> list[SearchResult]:
        return [
            SearchResult(
                rank=rank,
                doc_id=doc_id,
                title=self.documents[doc_id][0],
                snippet=make_snippet(self.documents[doc_id][1]),
                score=score,
            )
            for rank, (doc_id, score) in enumerate(ranking, start=1)
        ]

    def health(self) -> HealthResponse:
        devices = {system.device for system in self.systems.values()}
        return HealthResponse(
            mode=self.mode,
            dataset=self.dataset,
            corpus_size=len(self.documents),
            loaded_systems=list(self.systems),
            skipped_systems=self.skipped,
            device="cuda" if "cuda" in devices else "cpu",
        )

    def describe_systems(self) -> SystemsResponse:
        return SystemsResponse(
            mode=self.mode,
            dataset=self.dataset,
            systems=[
                SystemInfo(
                    name=system.name,
                    type=system.type,
                    description=system.description,
                    demo_only=system.demo_only,
                    device=system.device,
                    index_memory_mib=round(system.searcher.memory_footprint_bytes() / MIB, 3),
                )
                for system in self.systems.values()
            ],
            skipped_systems=self.skipped,
        )

    def search(self, query: str, system: str, top_k: int) -> SearchResponse:
        ranking, latency_ms = self._run(self._system(system), query, top_k)
        return SearchResponse(
            query=query,
            system=system,
            top_k=top_k,
            mode=self.mode,
            dataset=self.dataset,
            latency_ms=latency_ms,
            results=self._results(ranking),
        )

    def compare(self, query: str, systems: Sequence[str], top_k: int) -> CompareResponse:
        """Run every system and compare each with the first one."""
        selected = [self._system(name) for name in systems]
        runs = {system.name: self._run(system, query, top_k) for system in selected}
        ids = {name: [doc_id for doc_id, _ in ranking] for name, (ranking, _) in runs.items()}
        baseline, *others = systems
        return CompareResponse(
            query=query,
            top_k=top_k,
            mode=self.mode,
            dataset=self.dataset,
            baseline=baseline,
            results=[
                SystemResults(system=name, latency_ms=ms, results=self._results(ranking))
                for name, (ranking, ms) in runs.items()
            ],
            comparisons=[
                compare_rankings(baseline, ids[baseline], name, ids[name]) for name in others
            ],
        )


def load_demo(
    settings: Settings, config: ExperimentConfig, offline: OfflineResults
) -> SearchService:
    """The built-in corpus with a real BM25 index and a non-neural second retriever."""
    documents = {doc_id: (title, text) for doc_id, title, text in DEMO_CORPUS}
    texts = [f"{title} {text}" for title, text in documents.values()]
    bm25 = BM25Retriever(config.bm25)
    bm25.index(list(documents), texts)
    char_tfidf = CharTfidfRetriever(list(documents), texts)
    rrf = HybridRetriever(
        bm25, char_tfidf, partial(rrf_fusion, rrf_k=config.fusion.rrf_k), config.fusion.candidates
    )
    loaded = [
        LoadedSystem("bm25", "lexical", "BM25 with the benchmark's settings", bm25),
        LoadedSystem(
            "demo_char_tfidf",
            "demo_character_ngram",
            "Demo only: TF-IDF over character n-grams. Not a neural or semantic retriever.",
            char_tfidf,
            demo_only=True,
        ),
        LoadedSystem(
            "demo_hybrid_rrf",
            "demo_hybrid_rrf",
            "Demo only: reciprocal rank fusion of bm25 and demo_char_tfidf.",
            rrf,
            demo_only=True,
        ),
    ]
    systems = {system.name: system for system in loaded}
    skipped = [
        SkippedSystem(name=name, reason="not available in demo mode")
        for name in settings.systems
        if name not in systems
    ]
    return SearchService("demo", "demo", documents, systems, offline, skipped)


class _ArtifactLoader:
    """Loads the parts of each configured system once and shares them between systems."""

    def __init__(
        self,
        config: ExperimentConfig,
        directory: Path,
        doc_ids: list[str],
        texts: list[str],
        alpha: float,
    ) -> None:
        self.config = config
        self.directory = directory
        self.doc_ids = doc_ids
        self.texts = texts
        self.alpha = alpha
        self.fingerprint = corpus_fingerprint(doc_ids, texts)
        # A part that failed is remembered as its error, so that it is not tried again.
        self._parts: dict[str, Any] = {}

    def _part(self, key: str, load: Callable[[], Any]) -> Any:
        if key not in self._parts:
            try:
                self._parts[key] = load()
            except (ImportError, OSError) as error:
                self._parts[key] = error
        if isinstance(self._parts[key], Exception):
            raise self._parts[key]
        return self._parts[key]

    def _bm25(self) -> BM25Retriever:
        directory = self.directory / "bm25"
        if BM25Retriever.is_current(directory, self.config.bm25, self.fingerprint):
            return BM25Retriever.load(directory)
        # Takes seconds on the CPU and gives the same index, unlike encoding a corpus.
        logger.warning("no current BM25 index in %s; building it in memory", directory)
        retriever = BM25Retriever(self.config.bm25)
        retriever.index(self.doc_ids, self.texts)
        return retriever

    def _dense(self, key: str):
        # Imported here, so that BM25 can be served without PyTorch.
        from retrieval_bench.retrievers.dense import DenseRetriever

        directory = self.directory / key
        if not DenseRetriever.is_current(directory, self.config.dense[key], self.fingerprint):
            raise FileNotFoundError(
                # Reported by the API, so without the absolute path.
                f"no current index in artifacts/indexes/{directory.parent.name}/{key}; "
                "run scripts/run_benchmark.py"
            )
        return DenseRetriever.load(directory)

    def _cross_encoder(self):
        from retrieval_bench.retrievers.reranker import CrossEncoder

        return CrossEncoder.from_config(self.config.reranker)

    def load(self, name: str) -> LoadedSystem:
        """Assemble a system. Raises ImportError or OSError if a part is unavailable."""
        system: SystemConfig = self.config.systems[name]
        kinds, details, parts = [], [], []
        device, synchronize = "cpu", lambda: None
        if system.lexical:
            parts.append(self._part("bm25", self._bm25))
            kinds.append("lexical")
            details.append(f"BM25 (k1={self.config.bm25.k1}, b={self.config.bm25.b})")
        if system.dense is not None:
            dense = self._part(system.dense, partial(self._dense, system.dense))
            parts.append(dense)
            kinds.append("dense")
            details.append(self.config.dense[system.dense].model)
            device, synchronize = _gpu_timing(dense.encoder.device)

        searcher: Searcher = parts[0]
        kind, description = kinds[0], details[0]
        if system.fusion is not None:
            if system.fusion == "linear":
                fusion = partial(linear_fusion, alpha=self.alpha)
                rule = f"linear fusion, alpha={self.alpha:.2f} on the dense score"
            else:
                fusion = partial(rrf_fusion, rrf_k=self.config.fusion.rrf_k)
                rule = f"reciprocal rank fusion, k={self.config.fusion.rrf_k}"
            searcher = HybridRetriever(*parts, fusion, self.config.fusion.candidates)
            kind, description = f"hybrid_{system.fusion}", f"{' + '.join(details)}, {rule}"
        if system.rerank:
            cross_encoder = self._part("reranker", self._cross_encoder)
            from retrieval_bench.retrievers.reranker import RerankingRetriever

            texts = dict(zip(self.doc_ids, self.texts, strict=True))
            searcher = RerankingRetriever(searcher, cross_encoder, texts)
            # The benchmark reads these timings. A long-running server must not collect them.
            searcher.stage_seconds = deque(maxlen=1)
            kind += "_reranked"
            description += (
                f", top {self.config.reranker.top_k} reranked by {self.config.reranker.model}"
            )
            device, synchronize = _gpu_timing(cross_encoder.device)
        return LoadedSystem(name, kind, description, searcher, device, synchronize=synchronize)


def _gpu_timing(device: Any) -> tuple[str, Callable[[], None]]:
    from retrieval_bench.retrievers.torch_utils import synchronize

    return device.type, partial(synchronize, device)


def load_artifacts(
    settings: Settings, config: ExperimentConfig, offline: OfflineResults
) -> SearchService:
    """A processed dataset with its saved indexes. Systems with missing parts are skipped."""
    # Slow to import and not needed by the demo mode.
    from retrieval_bench.data.loader import load_processed

    if settings.dataset not in config.datasets:
        raise ValueError(f"unknown dataset {settings.dataset!r}; use {sorted(config.datasets)}")
    names = settings.systems or DEFAULT_SYSTEMS
    if unknown := set(names) - set(config.systems):
        raise ValueError(f"unknown systems {sorted(unknown)}; use {sorted(config.systems)}")

    dataset = load_processed(
        config.datasets[settings.dataset], settings.root / "data" / "processed" / settings.dataset
    )
    doc_ids = dataset.doc_ids()
    loader = _ArtifactLoader(
        config,
        settings.root / "artifacts" / "indexes" / settings.dataset,
        doc_ids,
        dataset.doc_texts(),
        offline.alpha,
    )
    systems, skipped = {}, []
    for name in names:
        try:
            systems[name] = loader.load(name)
        except (ImportError, OSError) as error:
            logger.warning("skipping %s: %s", name, error)
            skipped.append(SkippedSystem(name=name, reason=str(error).splitlines()[0]))
    documents = dict(
        zip(doc_ids, zip(dataset.corpus["title"], dataset.corpus["text"], strict=True), strict=True)
    )
    return SearchService("artifacts", settings.dataset, documents, systems, offline, skipped)


def load_service(settings: Settings) -> SearchService:
    config = load_config(settings.root / "configs" / "experiments.yaml")
    offline = OfflineResults.load(settings.root)
    load = load_demo if settings.resolve_mode() == "demo" else load_artifacts
    service = load(settings, config, offline)
    service.warm_up()
    logger.info(
        "serving %s (mode: %s) with %s", service.dataset, service.mode, ", ".join(service.systems)
    )
    return service
