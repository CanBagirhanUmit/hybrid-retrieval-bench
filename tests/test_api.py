import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retrieval_bench.api.demo import DEMO_CORPUS, CharTfidfRetriever
from retrieval_bench.api.main import create_app
from retrieval_bench.api.service import (
    LoadedSystem,
    OfflineResults,
    SearchService,
    Settings,
    compare_rankings,
    load_service,
    make_snippet,
)
from retrieval_bench.config import load_config
from retrieval_bench.data.loader import RetrievalDataset, save_processed
from retrieval_bench.retrievers.base import Searcher
from retrieval_bench.retrievers.bm25 import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
DEMO_SYSTEMS = ["bm25", "demo_char_tfidf", "demo_hybrid_rrf"]
QUERY = "does aspirin prevent stroke"


class FixedSearcher(Searcher):
    """Returns the same ranking for every query."""

    def __init__(self, doc_ids):
        self.doc_ids = doc_ids

    def retrieve(self, query, k):
        return [(doc_id, 1.0 / rank) for rank, doc_id in enumerate(self.doc_ids, start=1)][:k]

    def memory_footprint_bytes(self):
        return 2**20


@pytest.fixture(scope="module")
def client():
    """The demo mode as a fresh clone would serve it."""
    with TestClient(create_app(lambda: load_service(Settings(mode="demo")))) as client:
        yield client


@pytest.fixture
def fixed_client():
    """Three systems with known rankings."""
    rankings = {"one": "abcd", "two": "bcae", "three": "wxyz", "empty": ""}
    service = SearchService(
        mode="demo",
        dataset="fixed",
        documents={doc_id: (f"Title {doc_id}", "text") for doc_id in "abcdewxyz"},
        systems={
            name: LoadedSystem(name, "fixed", "", FixedSearcher(list(ids)))
            for name, ids in rankings.items()
        },
        offline=OfflineResults.load(ROOT),
    )
    with TestClient(create_app(lambda: service)) as client:
        yield client


@pytest.fixture
def artifact_root(tmp_path):
    """A repository root with a tiny processed dataset and a saved BM25 index, but no dense one."""
    config = load_config(ROOT / "configs" / "experiments.yaml")
    for part in ("configs", "reports/data"):
        shutil.copytree(ROOT / part, tmp_path / part)
    dataset = RetrievalDataset(
        name="scifact",
        corpus=pd.DataFrame(
            {"doc_id": ["1", "2"], "title": ["Cats", ""], "text": ["cats purr", "dogs bark"]}
        ),
        queries=pd.DataFrame({"query_id": ["q"], "text": ["cats"]}),
        qrels={"test": pd.DataFrame({"query_id": ["q"], "doc_id": ["1"], "score": [1]})},
    )
    save_processed(dataset, config.datasets["scifact"], tmp_path / "data" / "processed" / "scifact")
    bm25 = BM25Retriever(config.bm25)
    bm25.index(dataset.doc_ids(), dataset.doc_texts())
    bm25.save(tmp_path / "artifacts" / "indexes" / "scifact" / "bm25")
    return tmp_path


def test_health_reports_the_demo_mode(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "mode": "demo",
        "dataset": "demo",
        "corpus_size": len(DEMO_CORPUS),
        "loaded_systems": DEMO_SYSTEMS,
        "skipped_systems": [],
        "device": "cpu",
    }


def test_systems_label_demo_stand_ins(client):
    systems = {s["name"]: s for s in client.get("/systems").json()["systems"]}
    assert list(systems) == DEMO_SYSTEMS
    assert [s["demo_only"] for s in systems.values()] == [False, True, True]
    assert all(s["index_memory_mib"] > 0 for s in systems.values())
    assert "Not a neural" in systems["demo_char_tfidf"]["description"]


@pytest.mark.parametrize("system", DEMO_SYSTEMS)
def test_search(client, system):
    response = client.post("/search", json={"query": f"  {QUERY} ", "system": system, "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert (body["query"], body["system"], body["top_k"]) == (QUERY, system, 3)
    assert (body["mode"], body["dataset"]) == ("demo", "demo")
    assert body["latency_ms"] > 0
    results = body["results"]
    assert [r["rank"] for r in results] == [1, 2, 3]
    assert results[0]["doc_id"] == "sci-01"
    assert results[0]["title"] == "Low-dose aspirin and cardiovascular events"
    assert results[0]["snippet"].startswith("Aspirin inhibits")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_defaults_to_ten_results(client):
    body = client.post(
        "/search",
        json={"query": "stock market risk and interest rates", "system": "demo_char_tfidf"},
    ).json()
    assert body["top_k"] == 10
    assert len(body["results"]) == 10


def test_search_without_a_match_is_empty(client):
    response = client.post("/search", json={"query": "zzzzz", "system": "bm25"})
    assert response.status_code == 200
    assert response.json()["results"] == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t", "x" * 2001, None])
def test_invalid_queries_are_rejected(client, query):
    assert client.post("/search", json={"query": query, "system": "bm25"}).status_code == 422
    body = {"query": query, "systems": DEMO_SYSTEMS}
    assert client.post("/compare", json=body).status_code == 422


@pytest.mark.parametrize(("top_k", "status"), [(0, 422), (1, 200), (50, 200), (51, 422)])
def test_top_k_bounds(client, top_k, status):
    search = {"query": QUERY, "system": "bm25", "top_k": top_k}
    compare = {"query": QUERY, "systems": DEMO_SYSTEMS, "top_k": top_k}
    assert client.post("/search", json=search).status_code == status
    assert client.post("/compare", json=compare).status_code == status


def test_unknown_fields_are_rejected(client):
    body = {"query": QUERY, "system": "bm25", "topk": 5}
    assert client.post("/search", json=body).status_code == 422


def test_unknown_system(client):
    for path, body in (
        ("/search", {"query": QUERY, "system": "dense_bge_base"}),
        ("/compare", {"query": QUERY, "systems": ["bm25", "dense_bge_base"]}),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 404
        assert "'dense_bge_base' is not loaded" in response.json()["detail"]
        assert "demo_char_tfidf" in response.json()["detail"]


def test_compare_overlap_and_rank_changes(fixed_client):
    body = {"query": "q", "systems": ["one", "two", "three"], "top_k": 4}
    response = fixed_client.post("/compare", json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["baseline"] == "one"
    assert [r["system"] for r in result["results"]] == ["one", "two", "three"]
    assert [r["doc_id"] for r in result["results"][1]["results"]] == list("bcae")
    assert all(r["latency_ms"] >= 0 for r in result["results"])

    two, three = result["comparisons"]
    assert (two["baseline"], two["system"], two["n_shared"]) == ("one", "two", 3)
    assert two["jaccard_at_k"] == pytest.approx(3 / 5)  # {a, b, c} of {a, b, c, d, e}
    fields = ("doc_id", "baseline_rank", "system_rank", "rank_delta", "change")
    assert [tuple(d[f] for f in fields) for d in two["documents"]] == [
        ("b", 2, 1, 1, "moved_up"),
        ("c", 3, 2, 1, "moved_up"),
        ("a", 1, 3, -2, "moved_down"),
        ("e", None, 4, None, "only_in_system"),
        ("d", 4, None, None, "only_in_baseline"),
    ]
    assert (three["jaccard_at_k"], three["n_shared"], len(three["documents"])) == (0.0, 0, 8)


def test_compare_respects_the_cutoff(fixed_client):
    body = {"query": "q", "systems": ["one", "two"], "top_k": 2}
    comparison = fixed_client.post("/compare", json=body).json()["comparisons"][0]
    assert comparison["jaccard_at_k"] == pytest.approx(1 / 3)  # {b} of {a, b, c}


def test_compare_empty_rankings():
    assert compare_rankings("x", [], "y", []).jaccard_at_k == 1.0
    assert compare_rankings("x", ["a"], "y", []).jaccard_at_k == 0.0
    same = compare_rankings("x", ["a"], "y", ["a"])
    assert (same.jaccard_at_k, same.documents[0].change) == (1.0, "unchanged")


def test_compare_matches_search(client):
    compared = client.post("/compare", json={"query": QUERY, "systems": DEMO_SYSTEMS}).json()
    for result in compared["results"]:
        single = client.post("/search", json={"query": QUERY, "system": result["system"]}).json()
        assert result["results"] == single["results"]


@pytest.mark.parametrize(
    "systems", [[], ["bm25"], ["bm25", "bm25"], [*DEMO_SYSTEMS, "a", "b"], "bm25"]
)
def test_compare_needs_two_to_four_distinct_systems(client, systems):
    assert client.post("/compare", json={"query": QUERY, "systems": systems}).status_code == 422


def test_benchmark_summary_is_the_tracked_files(client):
    body = client.get("/benchmark/summary").json()
    assert body["datasets"] == ["scifact", "fiqa"]
    for key, name in (
        ("benchmark", "benchmark_summary.json"),
        ("significance", "significance_tests.json"),
    ):
        tracked = json.loads((ROOT / "reports" / "data" / name).read_text(encoding="utf-8"))
        assert body[key] == tracked


@pytest.mark.parametrize(("dataset", "other"), [("scifact", "fiqa"), ("fiqa", "scifact")])
def test_benchmark_summary_by_dataset(client, dataset, other):
    body = client.get("/benchmark/summary", params={"dataset": dataset}).json()
    tracked = json.loads((ROOT / "reports" / "data" / "benchmark_summary.json").read_bytes())
    assert body["datasets"] == [dataset]
    assert list(body["benchmark"]["datasets"]) == [dataset]
    assert set(body["benchmark"]["runs"]) == {
        run for run in tracked["runs"] if run.startswith(dataset)
    }
    test_split = f"{dataset}/test"
    assert body["benchmark"]["runs"][test_split] == tracked["runs"][test_split]
    assert body["significance"]["ndcg@10"][test_split]["family_size"] == 13
    assert f'"{other}/' not in json.dumps(body)


def test_benchmark_summary_unknown_dataset(client):
    response = client.get("/benchmark/summary", params={"dataset": "nq"})
    assert response.status_code == 404
    assert "'nq'" in response.json()["detail"]


def test_openapi_documents_every_endpoint(client):
    assert client.get("/docs").status_code == 200
    assert set(client.get("/openapi.json").json()["paths"]) == {
        "/health",
        "/systems",
        "/search",
        "/compare",
        "/benchmark/summary",
    }


def test_settings_from_env():
    assert Settings.from_env({}) == Settings()
    settings = Settings.from_env(
        {
            "RETRIEVAL_ROOT": "somewhere",
            "RETRIEVAL_MODE": " Artifacts ",
            "RETRIEVAL_DATASET": "fiqa",
            "RETRIEVAL_SYSTEMS": "bm25, dense_bge_base,,bm25",
        }
    )
    assert settings == Settings(Path("somewhere"), "artifacts", "fiqa", ("bm25", "dense_bge_base"))
    with pytest.raises(ValueError, match="RETRIEVAL_MODE"):
        Settings.from_env({"RETRIEVAL_MODE": "production"})


def test_auto_mode_depends_on_processed_data(tmp_path, artifact_root):
    empty = tmp_path / "empty"
    # Docker creates an empty directory for a volume whose source does not exist.
    (empty / "data" / "processed").mkdir(parents=True)
    assert Settings(root=empty).resolve_mode() == "demo"
    assert Settings(root=empty, mode="artifacts").resolve_mode() == "artifacts"
    assert Settings(root=artifact_root).resolve_mode() == "artifacts"
    assert Settings(root=artifact_root, mode="demo").resolve_mode() == "demo"


def test_artifacts_mode_skips_unavailable_systems(artifact_root):
    settings = Settings(root=artifact_root, systems=("bm25", "dense_bge_base"))
    with TestClient(create_app(lambda: load_service(settings))) as client:
        health = client.get("/health").json()
        assert (health["mode"], health["dataset"]) == ("artifacts", "scifact")
        assert (health["corpus_size"], health["device"]) == (2, "cpu")
        assert health["loaded_systems"] == ["bm25"]
        (skipped,) = health["skipped_systems"]
        assert skipped["name"] == "dense_bge_base"
        assert "no current index" in skipped["reason"]
        assert str(artifact_root) not in skipped["reason"]

        body = client.post("/search", json={"query": "cat", "system": "bm25"}).json()
        assert (body["mode"], body["dataset"]) == ("artifacts", "scifact")
        assert [(r["doc_id"], r["title"]) for r in body["results"]] == [("1", "Cats")]
        response = client.post("/search", json={"query": "cat", "system": "dense_bge_base"})
        assert response.status_code == 404
        assert "no current index" in response.json()["detail"]


def test_bm25_is_served_without_pytorch(artifact_root, monkeypatch):
    for name in [m for m in sys.modules if m.startswith("retrieval_bench.retrievers.dense")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "torch", None)  # makes "import torch" fail
    service = load_service(Settings(root=artifact_root))
    assert list(service.systems) == ["bm25"]
    assert len(service.skipped) == 4
    assert all("torch" in system.reason for system in service.skipped)


def test_missing_bm25_index_is_built_in_memory(artifact_root):
    index = artifact_root / "artifacts" / "indexes" / "scifact" / "bm25"
    saved = load_service(Settings(root=artifact_root, systems=("bm25",)))
    (index / "retriever.json").unlink()
    rebuilt = load_service(Settings(root=artifact_root, systems=("bm25",)))
    assert rebuilt.search("cats", "bm25", 5).results == saved.search("cats", "bm25", 5).results
    assert not (index / "retriever.json").exists()


def test_startup_errors(artifact_root):
    with pytest.raises(RuntimeError, match="no requested system"):
        load_service(Settings(root=artifact_root, systems=("dense_bge_base",)))
    with pytest.raises(ValueError, match="unknown systems"):
        load_service(Settings(root=artifact_root, systems=("bm52",)))
    with pytest.raises(ValueError, match="unknown dataset"):
        load_service(Settings(root=artifact_root, mode="artifacts", dataset="nq"))
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        load_service(Settings(root=artifact_root, dataset="fiqa"))


def test_frozen_alpha_matches_the_sweep():
    sweep = json.loads((ROOT / "reports" / "data" / "alpha_sweep.json").read_bytes())
    assert OfflineResults.load(ROOT).alpha == sweep["best_alpha"] == 0.8


def test_snippets_end_between_words():
    assert make_snippet("short  text\n") == "short text"
    snippet = make_snippet("alpha beta, gamma delta", limit=15)
    assert snippet == "alpha beta…"
    assert make_snippet("x" * 20, limit=10) == "x" * 9 + "…"


def test_char_tfidf_is_deterministic_and_matches_word_parts():
    retriever = CharTfidfRetriever(["a", "b", "c"], ["antibiotics", "mortgages", "antibiotics"])
    ranking = retriever.retrieve("antibiotic", 10)
    assert [doc_id for doc_id, _ in ranking] == ["a", "c"]
    assert ranking == retriever.retrieve("antibiotic", 10)
    assert 0 < ranking[0][1] <= 1
    assert retriever.retrieve("???", 10) == []
