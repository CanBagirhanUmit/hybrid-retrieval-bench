"""Download, normalize and validate BEIR datasets."""

import argparse
import logging
import sys
from pathlib import Path

from retrieval_bench.config import load_config
from retrieval_bench.data.loader import (
    download_dataset,
    is_processed,
    load_processed,
    save_processed,
)
from retrieval_bench.data.validation import ValidationReport, validate_dataset

ROOT = Path(__file__).resolve().parents[1]


def print_summary(reports: list[ValidationReport]) -> None:
    print(
        f"\n{'dataset':<9}{'docs':>7}{'empty':>7}{'doc p50/p95':>13}{'query p50/p95':>15}  status"
    )
    for r in reports:
        doc = f"{r.doc_tokens.p50:.0f}/{r.doc_tokens.p95:.0f}"
        query = f"{r.query_tokens.p50:.0f}/{r.query_tokens.p95:.0f}"
        status = "PASS" if r.passed else "FAIL"
        print(f"{r.dataset:<9}{r.n_docs:>7}{r.n_empty_docs:>7}{doc:>13}{query:>15}  {status}")

    print(f"\n{'split':<20}{'qrels':>7}{'queries':>9}{'evaluated':>11}{'orphans q/d':>13}")
    for r in reports:
        for name, s in r.splits.items():
            orphans = f"{s.n_orphan_query_ids}/{s.n_orphan_doc_ids}"
            print(
                f"{r.dataset + '/' + name:<20}{s.n_qrels:>7}{s.n_queries_total:>9}"
                f"{s.n_queries_evaluated:>11}{orphans:>13}"
            )
    for r in reports:
        for message in r.errors:
            print(f"ERROR   {r.dataset}: {message}")
        for message in r.warnings:
            print(f"WARNING {r.dataset}: {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--datasets", nargs="+", help="default: every dataset in the config")
    parser.add_argument("--force", action="store_true", help="rebuild existing processed files")
    args = parser.parse_args()
    # Problems are printed in the summary, so the library's own log lines would repeat them.
    logging.basicConfig(level=logging.CRITICAL)

    config = load_config(args.config)
    names = args.datasets or list(config.datasets)
    if unknown := set(names) - set(config.datasets):
        parser.error(f"unknown datasets {sorted(unknown)}; configured: {sorted(config.datasets)}")

    reports = []
    for name in names:
        source = config.datasets[name]
        directory = ROOT / "data" / "processed" / name
        cached = is_processed(source, directory) and not args.force
        print(f"{name}: {'using processed files' if cached else 'downloading'}")
        dataset = load_processed(source, directory) if cached else download_dataset(name, source)

        report = validate_dataset(dataset)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "validation_report.json").write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        if report.passed and not cached:
            save_processed(dataset, source, directory)
        reports.append(report)

    print_summary(reports)
    return 0 if all(report.passed for report in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
