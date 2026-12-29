"""Typed loading of ``configs/experiments.yaml``. Unknown keys are rejected."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Strict):
    corpus_repo: str
    corpus_revision: str
    qrels_repo: str
    qrels_revision: str


class EvaluationConfig(_Strict):
    k_values: tuple[PositiveInt, ...] = Field(default=(10, 50, 100), min_length=1)
    run_depth: PositiveInt = 100

    @model_validator(mode="after")
    def _depth_covers_cutoffs(self) -> "EvaluationConfig":
        if self.run_depth < max(self.k_values):
            raise ValueError("run_depth must be at least max(k_values), or metrics are truncated")
        return self


class BootstrapConfig(_Strict):
    n_resamples: PositiveInt = 5000
    seed: int = 42


class LatencyConfig(_Strict):
    warmup_queries: int = Field(default=50, ge=0)


class BM25Config(_Strict):
    # bm25l and bm25+ give non-matching documents a positive score, which breaks the
    # "score > 0 means at least one matching term" rule that BM25Retriever relies on.
    method: Literal["lucene", "robertson", "atire"] = "lucene"
    k1: float = Field(default=1.5, ge=0)
    b: float = Field(default=0.75, ge=0, le=1)
    stopwords: Literal["english"] | None = "english"
    stemmer: str | None = "english"


class DenseConfig(_Strict):
    model: str
    revision: str
    pooling: Literal["cls", "mean"]
    query_prefix: str = ""
    max_length: PositiveInt = 512
    batch_size: PositiveInt = 64
    fp16: bool = True


class LinearFusionConfig(_Strict):
    alpha_grid: tuple[Annotated[float, Field(ge=0, le=1)], ...] = Field(
        default=tuple(i / 20 for i in range(21)), min_length=1
    )
    metric: str = "ndcg@10"
    tune_dataset: str = "fiqa"
    # A literal, so that no configuration can select alpha on a test split.
    tune_split: Literal["validation"] = "validation"


class FusionConfig(_Strict):
    candidates: PositiveInt = 100
    rrf_k: PositiveInt = 60
    linear: LinearFusionConfig = LinearFusionConfig()


class RerankerConfig(_Strict):
    model: str
    revision: str
    top_k: PositiveInt = 50
    max_length: PositiveInt = 512
    batch_size: PositiveInt = 50
    fp16: bool = True


class SystemConfig(_Strict):
    """A first stage (BM25, a dense model, or a fusion of both) and an optional reranker."""

    lexical: bool = False
    dense: str | None = None  # key into ExperimentConfig.dense
    fusion: Literal["rrf", "linear"] | None = None
    rerank: bool = False

    @model_validator(mode="after")
    def _is_consistent(self) -> "SystemConfig":
        if not self.lexical and self.dense is None:
            raise ValueError("a system needs a lexical or a dense retriever")
        if (self.fusion is not None) != (self.lexical and self.dense is not None):
            raise ValueError("fusion must be set exactly when lexical and dense are combined")
        return self


class ExperimentConfig(_Strict):
    datasets: dict[str, DatasetConfig]
    evaluation: EvaluationConfig = EvaluationConfig()
    bootstrap: BootstrapConfig = BootstrapConfig()
    latency: LatencyConfig = LatencyConfig()
    bm25: BM25Config = BM25Config()
    dense: dict[str, DenseConfig] = {}
    fusion: FusionConfig = FusionConfig()
    reranker: RerankerConfig | None = None
    systems: dict[str, SystemConfig] = {}

    @model_validator(mode="after")
    def _references_resolve(self) -> "ExperimentConfig":
        for name, system in self.systems.items():
            if system.dense is not None and system.dense not in self.dense:
                raise ValueError(f"system {name!r} uses unknown dense model {system.dense!r}")
            if system.rerank and self.reranker is None:
                raise ValueError(f"system {name!r} needs a reranker section")
        return self


def load_config(path: Path) -> ExperimentConfig:
    with path.open(encoding="utf-8") as f:
        return ExperimentConfig.model_validate(yaml.safe_load(f))
