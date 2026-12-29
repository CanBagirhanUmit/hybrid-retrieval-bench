import json

import pandas as pd
import pytest

from retrieval_bench.config import DatasetConfig
from retrieval_bench.data.loader import (
    RetrievalDataset,
    combine_title_text,
    is_processed,
    load_processed,
    normalize_corpus,
    normalize_ids,
    normalize_qrels,
    normalize_queries,
    save_processed,
)
from retrieval_bench.data.validation import DataIntegrityError, validate_dataset

SOURCE = DatasetConfig(
    corpus_repo="org/c", corpus_revision="1", qrels_repo="org/q", qrels_revision="2"
)


def qrels(*rows):
    return normalize_qrels(pd.DataFrame(rows, columns=["query-id", "corpus-id", "score"]))


def make_dataset(**changes):
    parts = {
        "corpus": normalize_corpus(
            pd.DataFrame(
                {
                    "_id": ["10", "11", "12"],
                    "title": ["Cats", "", None],
                    "text": ["Cats purr.", "Dogs bark loudly.", "Fish swim."],
                }
            )
        ),
        "queries": normalize_queries(
            pd.DataFrame({"_id": ["1", "2", "3"], "text": ["what purrs", "what barks", "swimmers"]})
        ),
        # Integer IDs, as pandas infers them from the upstream TSV files.
        "qrels": {"train": qrels((1, 10, 1)), "test": qrels((2, 11, 1), (3, 12, 0))},
    }
    return RetrievalDataset(name="toy", **(parts | changes))


def test_int_ids_become_strings_that_match_the_corpus():
    ids = normalize_ids(pd.Series([10, 11], dtype="int64"))
    assert ids.tolist() == ["10", "11"]
    assert all(type(i) is str for i in ids)
    assert normalize_ids(pd.Series([" 10 ", "11\n"])).tolist() == ["10", "11"]


@pytest.mark.parametrize("bad", [[1.0, 2.0], ["1", None], ["1", "  "]])
def test_ids_that_cannot_be_normalized_safely_are_rejected(bad):
    with pytest.raises(ValueError):
        normalize_ids(pd.Series(bad, name="_id"))


def test_fractional_qrel_scores_are_rejected():
    with pytest.raises(ValueError, match="integers"):
        qrels((1, 10, 0.5))


@pytest.mark.parametrize(
    ("title", "text", "expected"),
    [("T", "x", "T x"), ("", "x", "x"), ("T", "", "T"), (" T ", " x ", "T x"), ("", "", "")],
)
def test_combine_title_text(title, text, expected):
    assert combine_title_text(title, text) == expected


def test_doc_texts_handle_missing_titles():
    assert make_dataset().doc_texts() == ["Cats Cats purr.", "Dogs bark loudly.", "Fish swim."]


def test_valid_dataset_passes():
    report = validate_dataset(make_dataset())
    report.raise_if_failed()
    assert report.passed
    assert report.errors == report.warnings == []
    assert (report.n_docs, report.n_queries) == (3, 3)
    assert report.doc_tokens.p50 == 3
    assert report.query_id_overlap == {"train/test": 0}
    assert json.loads(report.model_dump_json())["dataset"] == "toy"


def test_queries_without_positive_qrels_are_not_evaluated():
    dataset = make_dataset()
    split = validate_dataset(dataset).splits["test"]
    assert (split.n_queries_total, split.n_queries_evaluated) == (2, 1)
    assert dataset.evaluation_queries("test") == (["2"], ["what barks"])
    assert dataset.qrels_dict("test") == {"2": {"11": 1}, "3": {"12": 0}}


def test_query_id_leakage_between_splits_fails():
    splits = {
        "train": qrels((1, 10, 1)),
        "validation": qrels((2, 11, 1)),
        "test": qrels((2, 11, 1), (3, 12, 1)),
    }
    report = validate_dataset(make_dataset(qrels=splits))
    assert report.query_id_overlap == {
        "train/validation": 0,
        "train/test": 0,
        "validation/test": 1,
    }
    with pytest.raises(DataIntegrityError, match="validation/test"):
        report.raise_if_failed()


def test_same_query_text_under_different_ids_is_reported():
    queries = normalize_queries(
        pd.DataFrame({"_id": ["1", "2", "3"], "text": ["What  purrs", "what purrs", "swimmers"]})
    )
    report = validate_dataset(make_dataset(queries=queries))
    assert report.passed
    assert report.query_text_overlap == {"train/test": 1}
    assert any("query texts" in w for w in report.warnings)


def test_orphan_references_fail():
    splits = {"test": qrels((2, 11, 1), (2, 98, 1), (2, 99, 1), (77, 11, 1))}
    report = validate_dataset(make_dataset(qrels=splits))
    assert report.splits["test"].n_orphan_doc_ids == 2
    assert report.splits["test"].n_orphan_query_ids == 1
    with pytest.raises(DataIntegrityError, match="missing from corpus"):
        report.raise_if_failed()


def test_unnormalized_ids_fail():
    raw = pd.DataFrame({"query_id": [2], "doc_id": [11], "score": [1]})
    report = validate_dataset(make_dataset(qrels={"test": raw}))
    assert not report.passed
    assert any("not stripped strings" in e for e in report.errors)


def test_duplicates_fail():
    dataset = make_dataset()
    report = validate_dataset(
        make_dataset(
            corpus=pd.concat([dataset.corpus, dataset.corpus.head(1)]),
            queries=pd.concat([dataset.queries, dataset.queries.head(1)]),
            qrels={"test": qrels((2, 11, 1), (2, 11, 0))},
        )
    )
    assert (report.n_duplicate_doc_ids, report.n_duplicate_query_ids) == (1, 1)
    assert report.splits["test"].n_duplicate_pairs == 1
    assert len(report.errors) == 3


def test_positive_qrels_to_empty_documents_are_reported():
    corpus = normalize_corpus(pd.DataFrame({"_id": ["11"], "title": [""], "text": [" "]}))
    report = validate_dataset(make_dataset(corpus=corpus, qrels={"test": qrels((2, 11, 1))}))
    assert report.passed
    assert report.n_empty_docs == 1
    assert report.splits["test"].n_positive_qrels_to_empty_docs == 1


def test_processed_files_round_trip(tmp_path):
    dataset = make_dataset()
    save_processed(dataset, SOURCE, tmp_path)
    loaded = load_processed(SOURCE, tmp_path)
    assert loaded.name == dataset.name
    assert loaded.doc_ids() == dataset.doc_ids()
    assert loaded.doc_texts() == dataset.doc_texts()
    assert list(loaded.qrels) == ["train", "test"]
    assert loaded.qrels_dict("test") == dataset.qrels_dict("test")


def test_processed_files_from_another_revision_are_not_used(tmp_path):
    save_processed(make_dataset(), SOURCE, tmp_path)
    changed = SOURCE.model_copy(update={"corpus_revision": "other"})
    assert is_processed(SOURCE, tmp_path)
    assert not is_processed(changed, tmp_path)
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        load_processed(changed, tmp_path)
