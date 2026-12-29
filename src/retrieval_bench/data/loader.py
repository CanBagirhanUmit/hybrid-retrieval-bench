"""Download BEIR datasets, normalize them, and cache them as Parquet."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from retrieval_bench.config import DatasetConfig

SPLITS = ("train", "validation", "test")
# BEIR names the validation split "dev" upstream.
_QREL_FILES = {"train.tsv": "train", "dev.tsv": "validation", "test.tsv": "test"}
_MANIFEST = "manifest.json"


def normalize_ids(ids: pd.Series) -> pd.Series:
    """Convert IDs to stripped ``str``.

    BEIR corpora use string IDs, but type inference on the numeric-looking qrels yields
    ``int64``, which never compares equal. Floats are rejected instead of converted, because
    ``12.0`` would become ``"12.0"`` and silently match nothing.
    """
    if ids.isna().any():
        raise ValueError(f"column {ids.name!r} contains {int(ids.isna().sum())} null IDs")
    if pd.api.types.is_float_dtype(ids) or any(isinstance(i, float) for i in ids):
        raise ValueError(f"column {ids.name!r} contains float IDs")
    normalized = ids.astype(str).str.strip()
    if (normalized == "").any():
        raise ValueError(f"column {ids.name!r} contains blank IDs")
    return normalized


def _clean_text(text: pd.Series) -> pd.Series:
    return text.fillna("").astype(str).str.strip()


def combine_title_text(title: str, text: str) -> str:
    """Join title and text with one space, adding no separator when either is empty."""
    return " ".join(part for part in (title.strip(), text.strip()) if part)


def normalize_corpus(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": normalize_ids(raw["_id"]),
            "title": _clean_text(raw["title"]),
            "text": _clean_text(raw["text"]),
        }
    ).reset_index(drop=True)


def normalize_queries(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"query_id": normalize_ids(raw["_id"]), "text": _clean_text(raw["text"])}
    ).reset_index(drop=True)


def normalize_qrels(raw: pd.DataFrame) -> pd.DataFrame:
    scores = pd.to_numeric(raw["score"])
    if scores.isna().any() or (scores % 1 != 0).any():
        raise ValueError("qrel scores must be integers")
    return pd.DataFrame(
        {
            "query_id": normalize_ids(raw["query-id"]),
            "doc_id": normalize_ids(raw["corpus-id"]),
            "score": scores.astype("int64"),
        }
    ).reset_index(drop=True)


@dataclass(frozen=True)
class RetrievalDataset:
    """Normalized corpus, queries and per-split qrels."""

    name: str
    corpus: pd.DataFrame  # doc_id, title, text
    queries: pd.DataFrame  # query_id, text
    qrels: dict[str, pd.DataFrame]  # split -> query_id, doc_id, score

    def doc_ids(self) -> list[str]:
        return self.corpus["doc_id"].tolist()

    def doc_texts(self) -> list[str]:
        """Title and text combined, aligned with ``doc_ids()``."""
        return [
            combine_title_text(title, text)
            for title, text in zip(self.corpus["title"], self.corpus["text"], strict=True)
        ]

    def _split(self, split: str) -> pd.DataFrame:
        if split not in self.qrels:
            raise KeyError(f"{self.name} has no {split!r} split; available: {sorted(self.qrels)}")
        return self.qrels[split]

    def qrels_dict(self, split: str) -> dict[str, dict[str, int]]:
        """Qrels as ``{query_id: {doc_id: score}}``, including non-positive judgments."""
        result: dict[str, dict[str, int]] = {}
        frame = self._split(split)
        for query_id, doc_id, score in zip(
            frame["query_id"], frame["doc_id"], frame["score"], strict=True
        ):
            result.setdefault(query_id, {})[doc_id] = int(score)
        return result

    def evaluation_queries(self, split: str) -> tuple[list[str], list[str]]:
        """IDs and texts of the split's queries that have at least one ``score > 0`` qrel."""
        frame = self._split(split)
        evaluated = set(frame.loc[frame["score"] > 0, "query_id"])
        selected = self.queries[self.queries["query_id"].isin(evaluated)]
        return selected["query_id"].tolist(), selected["text"].tolist()


def download_dataset(name: str, config: DatasetConfig) -> RetrievalDataset:
    """Fetch a BEIR dataset at its pinned revisions and normalize it."""

    def fetch(part: str) -> pd.DataFrame:
        return load_dataset(
            config.corpus_repo, part, split=part, revision=config.corpus_revision
        ).to_pandas()

    repo_files: Sequence[str] = HfApi().list_repo_files(
        config.qrels_repo, repo_type="dataset", revision=config.qrels_revision
    )
    qrels = {}
    for filename, split in _QREL_FILES.items():
        if filename in repo_files:
            path = hf_hub_download(
                config.qrels_repo, filename, repo_type="dataset", revision=config.qrels_revision
            )
            # Read IDs as text so that type inference cannot alter them.
            raw = pd.read_csv(path, sep="\t", dtype={"query-id": str, "corpus-id": str})
            qrels[split] = normalize_qrels(raw)

    return RetrievalDataset(
        name=name,
        corpus=normalize_corpus(fetch("corpus")),
        queries=normalize_queries(fetch("queries")),
        qrels=qrels,
    )


def save_processed(dataset: RetrievalDataset, config: DatasetConfig, directory: Path) -> None:
    """Write the dataset as Parquet. The manifest is written last and marks completion."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / _MANIFEST
    manifest.unlink(missing_ok=True)
    dataset.corpus.to_parquet(directory / "corpus.parquet", index=False)
    dataset.queries.to_parquet(directory / "queries.parquet", index=False)
    for split, frame in dataset.qrels.items():
        frame.to_parquet(directory / f"qrels_{split}.parquet", index=False)
    content = {
        "name": dataset.name,
        "source": config.model_dump(),
        "splits": [split for split in SPLITS if split in dataset.qrels],
    }
    manifest.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def is_processed(config: DatasetConfig, directory: Path) -> bool:
    """Whether ``directory`` holds a complete dataset built from the configured revisions."""
    manifest = directory / _MANIFEST
    if not manifest.exists():
        return False
    return json.loads(manifest.read_text(encoding="utf-8"))["source"] == config.model_dump()


def load_processed(config: DatasetConfig, directory: Path) -> RetrievalDataset:
    if not is_processed(config, directory):
        raise FileNotFoundError(
            f"{directory} has no dataset for the configured revisions; "
            "run scripts/prepare_data.py first"
        )
    manifest = json.loads((directory / _MANIFEST).read_text(encoding="utf-8"))
    return RetrievalDataset(
        name=manifest["name"],
        corpus=pd.read_parquet(directory / "corpus.parquet"),
        queries=pd.read_parquet(directory / "queries.parquet"),
        qrels={
            split: pd.read_parquet(directory / f"qrels_{split}.parquet")
            for split in manifest["splits"]
        },
    )
