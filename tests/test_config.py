from pathlib import Path

import pytest
from pydantic import ValidationError

from retrieval_bench.config import EvaluationConfig, load_config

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
