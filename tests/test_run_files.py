import json

import pandas as pd
import pytest

import run_bm25_baseline
from retrieval_bench.config import load_config
from retrieval_bench.data.loader import (
    RetrievalDataset,
    normalize_corpus,
    normalize_qrels,
    normalize_queries,
    save_processed,
)
from retrieval_bench.retrievers.base import corpus_fingerprint
from retrieval_bench.run_files import provenance_mismatches, run_provenance

CONFIG = load_config(run_bm25_baseline.ROOT / "configs" / "experiments.yaml")
SOURCE = CONFIG.datasets["scifact"]


def toy_dataset():
    corpus = {
        "_id": ["10", "11", "12"],
        "title": ["Cats", "Dogs", "Markets"],
        "text": ["Cats purr.", "Dogs bark loudly.", "Stock markets crashed."],
    }
    queries = {"_id": ["1", "2"], "text": ["barking dogs", "market crash"]}
    qrels = pd.DataFrame([(1, 11, 1), (2, 12, 1)], columns=["query-id", "corpus-id", "score"])
    return RetrievalDataset(
        name="scifact",
        corpus=normalize_corpus(pd.DataFrame(corpus)),
        queries=normalize_queries(pd.DataFrame(queries)),
        qrels={"test": normalize_qrels(qrels)},
    )


@pytest.fixture
def baseline_run(tmp_path, monkeypatch):
    """The run file that run_bm25_baseline.py writes for a small synthetic dataset."""
    save_processed(toy_dataset(), SOURCE, tmp_path / "data" / "processed" / "scifact")
    config = run_bm25_baseline.ROOT / "configs" / "experiments.yaml"
    monkeypatch.setattr(run_bm25_baseline, "ROOT", tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["run_bm25_baseline.py", "--dataset", "scifact", "--config", str(config)]
    )
    assert run_bm25_baseline.main() == 0
    return tmp_path / "artifacts" / "runs" / "scifact" / "test" / "bm25.json"


def analysis_record(path, monkeypatch):
    """Load the BM25 run the way analyze_results.py does and build its summary record."""
    pytest.importorskip("matplotlib", reason="needs the analysis extra")
    import analyze_results

    monkeypatch.setattr(analyze_results, "RUNS", path.parents[2])
    monkeypatch.setattr(analyze_results, "SYSTEMS", ("bm25",))
    dataset = toy_dataset()
    fingerprint = corpus_fingerprint(dataset.doc_ids(), dataset.doc_texts())
    data = analyze_results.load_split(CONFIG, dataset, "test", fingerprint)
    return analyze_results.system_record(data, "bm25")


def test_baseline_run_has_the_shared_schema(baseline_run):
    content = json.loads(baseline_run.read_text(encoding="utf-8"))
    provenance, hardware = content["provenance"], content["summary"]["hardware"]
    assert provenance.keys() == run_provenance(source=SOURCE, corpus_sha256="").keys()
    assert provenance["bm25"] == CONFIG.bm25.model_dump()
    unused = ("dense", "fusion", "reranker", "cuda")
    assert [provenance[key] for key in unused] == [None] * len(unused)
    assert (hardware["device"], hardware["peak_vram_mb"]) == ("cpu", 0)
    assert hardware["index_time_sec"] > 0


def test_analysis_reads_a_baseline_run(baseline_run, monkeypatch):
    record = analysis_record(baseline_run, monkeypatch)
    assert record["metrics"]["ndcg@10"] == 1.0
    assert (record["device"], record["query_peak_vram_mib"]) == ("cpu", 0)


def test_analysis_reads_a_baseline_run_without_the_optional_keys(baseline_run, monkeypatch):
    content = json.loads(baseline_run.read_text(encoding="utf-8"))
    for key in ("dense", "fusion", "reranker", "cuda"):
        del content["provenance"][key]
    del content["summary"]["hardware"]
    baseline_run.write_text(json.dumps(content), encoding="utf-8")
    assert analysis_record(baseline_run, monkeypatch)["device"] == "cpu"


def test_absent_provenance_matches_only_an_unused_component():
    provenance = {"bm25": {"k1": 1.5}}
    assert provenance_mismatches(provenance, {"bm25": {"k1": 1.5}, "dense": None}) == []
    assert provenance_mismatches(provenance, {"bm25": {"k1": 0.9}, "dense": {"model": "m"}}) == [
        "bm25",
        "dense",
    ]
