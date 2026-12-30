"""Request and response models of the HTTP API."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Mode = Literal["artifacts", "demo"]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
TopK = Annotated[int, Field(ge=1, le=50, description="Number of documents to return.")]
RankChange = Literal["moved_up", "moved_down", "unchanged", "only_in_system", "only_in_baseline"]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRequest(_Request):
    query: Query
    system: str = Field(description="A name listed by GET /systems.")
    top_k: TopK = 10

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"query": "does aspirin prevent stroke", "system": "bm25", "top_k": 5}]
        }
    )


class CompareRequest(_Request):
    query: Query
    systems: list[str] = Field(
        min_length=2, max_length=4, description="Distinct system names. The first is the baseline."
    )
    top_k: TopK = 10

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "does aspirin prevent stroke",
                    "systems": ["bm25", "demo_char_tfidf"],
                    "top_k": 5,
                }
            ]
        }
    )

    @field_validator("systems")
    @classmethod
    def _distinct(cls, systems: list[str]) -> list[str]:
        if len(set(systems)) != len(systems):
            raise ValueError("systems must be distinct")
        return systems


class ErrorResponse(BaseModel):
    detail: str


class SkippedSystem(BaseModel):
    name: str
    reason: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    mode: Mode = Field(description="'demo' serves a small built-in corpus, not benchmark data.")
    dataset: str
    corpus_size: int
    loaded_systems: list[str]
    skipped_systems: list[SkippedSystem]
    device: str


class SystemInfo(BaseModel):
    name: str
    type: str
    description: str
    demo_only: bool = Field(description="True for stand-ins that are not part of the benchmark.")
    device: str
    index_memory_mib: float = Field(description="Index size in memory, excluding model weights.")


class SystemsResponse(BaseModel):
    mode: Mode
    dataset: str
    systems: list[SystemInfo]
    skipped_systems: list[SkippedSystem]


class SearchResult(BaseModel):
    rank: int
    doc_id: str
    title: str = Field(description="Empty where the corpus has no titles, as in FiQA.")
    snippet: str
    score: float = Field(description="Comparable within one system only.")


class SearchResponse(BaseModel):
    query: str
    system: str
    top_k: int
    mode: Mode
    dataset: str
    latency_ms: float
    results: list[SearchResult]


class SystemResults(BaseModel):
    system: str
    latency_ms: float
    results: list[SearchResult]


class DocumentDelta(BaseModel):
    doc_id: str
    baseline_rank: int | None
    system_rank: int | None
    rank_delta: int | None = Field(
        description="baseline_rank - system_rank, so positive means the document moved up. "
        "Null when only one of the two systems returned it."
    )
    change: RankChange


class PairwiseComparison(BaseModel):
    baseline: str
    system: str
    jaccard_at_k: float = Field(
        description="Shared documents divided by all distinct documents in the two top-k lists. "
        "1.0 when both lists are empty."
    )
    n_shared: int
    documents: list[DocumentDelta] = Field(
        description="Ordered by rank in the system, then baseline-only documents by baseline rank."
    )


class CompareResponse(BaseModel):
    query: str
    top_k: int
    mode: Mode
    dataset: str
    baseline: str
    results: list[SystemResults]
    comparisons: list[PairwiseComparison]


class BenchmarkSummaryResponse(BaseModel):
    """Offline results, in the structure of the files in ``reports/data``."""

    note: str
    sources: list[str]
    datasets: list[str]
    benchmark: dict[str, Any] = Field(description="Content of benchmark_summary.json.")
    significance: dict[str, Any] = Field(description="Content of significance_tests.json.")
