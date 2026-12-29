"""Typed loading of ``configs/experiments.yaml``. Unknown keys are rejected."""

from pathlib import Path
from typing import Literal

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


class ExperimentConfig(_Strict):
    datasets: dict[str, DatasetConfig]
    evaluation: EvaluationConfig = EvaluationConfig()
    bootstrap: BootstrapConfig = BootstrapConfig()
    latency: LatencyConfig = LatencyConfig()
    bm25: BM25Config = BM25Config()


def load_config(path: Path) -> ExperimentConfig:
    with path.open(encoding="utf-8") as f:
        return ExperimentConfig.model_validate(yaml.safe_load(f))
