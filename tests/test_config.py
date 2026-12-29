from pathlib import Path

import pytest
from pydantic import ValidationError

from retrieval_bench.config import (
    EvaluationConfig,
    ExperimentConfig,
    LinearFusionConfig,
    SystemConfig,
    load_config,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiments.yaml"


def test_repository_config():
    config = load_config(CONFIG)
    assert set(config.datasets) == {"scifact", "fiqa"}
    assert config.evaluation.k_values == (10, 50, 100)
    assert (config.bootstrap.n_resamples, config.bootstrap.seed) == (5000, 42)
    assert (config.bm25.method, config.bm25.stemmer) == ("lucene", "english")


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG.read_text(encoding="utf-8") + "\ntypo: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="typo"):
        load_config(path)


def test_run_depth_must_cover_the_largest_cutoff():
    with pytest.raises(ValidationError, match="run_depth"):
        EvaluationConfig(k_values=(10, 200), run_depth=100)


def test_repository_neural_settings():
    config = load_config(CONFIG)
    assert set(config.dense) == {"dense_bge_small", "dense_bge_base"}
    for model in config.dense.values():
        assert model.pooling == "cls"
        assert model.query_prefix == "Represent this sentence for searching relevant passages: "
    assert (config.fusion.rrf_k, config.fusion.candidates) == (60, 100)
    linear = config.fusion.linear
    assert linear.alpha_grid == tuple(i / 20 for i in range(21))
    assert (linear.tune_dataset, linear.tune_split) == ("fiqa", "validation")
    assert config.reranker.top_k == 50
    assert len(config.systems) == 8


def test_alpha_cannot_be_tuned_on_test():
    with pytest.raises(ValidationError, match="tune_split"):
        LinearFusionConfig(tune_split="test")


@pytest.mark.parametrize(
    "system",
    [{}, {"lexical": True, "fusion": "rrf"}, {"lexical": True, "dense": "m"}],
)
def test_inconsistent_systems_are_rejected(system):
    with pytest.raises(ValidationError):
        SystemConfig(**system)


def test_system_references_must_resolve():
    with pytest.raises(ValidationError, match="unknown dense model"):
        ExperimentConfig(datasets={}, systems={"s": {"dense": "missing"}})
    with pytest.raises(ValidationError, match="reranker section"):
        ExperimentConfig(datasets={}, systems={"s": {"lexical": True, "rerank": True}})
