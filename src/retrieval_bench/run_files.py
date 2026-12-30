"""Schema of the run files in ``artifacts/runs/``, as written and read by the scripts."""

import platform
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from retrieval_bench.config import BM25Config, DatasetConfig, DenseConfig, RerankerConfig

PACKAGES = ("bm25s", "numpy", "PyStemmer", "torch", "transformers", "tokenizers")
MIB = 2**20


def package_versions() -> dict[str, str | None]:
    """Installed versions. The neural packages are optional, and null when they are missing."""
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def run_provenance(
    *,
    source: DatasetConfig,
    corpus_sha256: str,
    bm25: BM25Config | None = None,
    dense: DenseConfig | None = None,
    fusion: Mapping[str, Any] | None = None,
    reranker: RerankerConfig | None = None,
    cuda: str | None = None,
) -> dict[str, Any]:
    """What produced a run. Every key is always present, and null for an unused component."""
    return {
        "bm25": bm25.model_dump() if bm25 else None,
        "dense": dense.model_dump() if dense else None,
        "fusion": dict(fusion) if fusion else None,
        "reranker": reranker.model_dump() if reranker else None,
        "source": source.model_dump(),
        "corpus_sha256": corpus_sha256,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": package_versions(),
        "cuda": cuda,
    }


def run_hardware(
    *,
    index_time_sec: float | None,
    gpu: str | None = None,
    device: str = "cpu",
    index_peak_bytes: int = 0,
    query_peak_bytes: int = 0,
) -> dict[str, Any]:
    """Device and peak GPU memory of a run. The defaults describe a run on the CPU."""
    return {
        "device": device,
        "gpu": gpu,
        "peak_vram_mb": max(index_peak_bytes, query_peak_bytes) / MIB,
        "index_peak_vram_mb": index_peak_bytes / MIB,
        "query_peak_vram_mb": query_peak_bytes / MIB,
        # Measured when each index was built, which may have been in an earlier run.
        "index_time_sec": index_time_sec,
    }


def provenance_mismatches(provenance: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    """Keys whose recorded value differs from the expected one.

    An absent key counts as null. Older BM25 runs lack the keys of components they do not use,
    which is harmless, while a missing value that should be there is still reported.
    """
    return [key for key, value in expected.items() if provenance.get(key) != value]
