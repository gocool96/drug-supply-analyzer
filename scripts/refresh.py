"""CLI entry point for refreshing the database. This is the scheduled job.

Run it by hand:

    python scripts/refresh.py                      # everything
    python scripts/refresh.py --dpd-only
    python scripts/refresh.py --recalls-only --max-rows 50
    python scripts/refresh.py --db data\\staging.db

Schedule it nightly:

    Windows Task Scheduler -- Action: Start a program
        Program:   C:\\Path\\To\\python.exe
        Arguments: scripts\\refresh.py
        Start in:  H:\\go\\drug-supply-analyzer

    cron:
        30 3 * * *  cd /opt/drug-supply-analyzer && python scripts/refresh.py

Exit code is 0 when every endpoint succeeded and 1 when any failed, so the
scheduler (or a CI job) can alert on it without parsing the log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ingest import pipeline  # noqa: E402

# Only these are worth showing in the summary; the rest are empty until the
# RAG build step runs.
SUMMARY_TABLES = (
    "dim_drug",
    "dim_company",
    "dim_active_ingredient",
    "dim_form",
    "dim_route",
    "dim_schedule",
    "dim_therapeutic_class",
    "dim_packaging",
    "fact_status",
    "doc_recall",
    "rag_chunk",
    "ingest_run",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refresh.py",
        description="Refresh the Canadian Drug Supply & Safety Analyzer database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--dpd-only",
        action="store_true",
        help="Load only the Drug Product Database endpoints.",
    )
    source.add_argument(
        "--recalls-only",
        action="store_true",
        help="Load only the health product recall documents.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Cap rows per DPD endpoint (0 = unlimited). Also caps recall "
            "documents unless --max-recalls is given. "
            "Default: config.MAX_ROWS_PER_ENDPOINT ({0}).".format(
                config.MAX_ROWS_PER_ENDPOINT
            )
        ),
    )
    parser.add_argument(
        "--max-recalls",
        type=int,
        default=None,
        metavar="N",
        help="Cap recall detail documents. Default: config.MAX_RECALL_DOCS ({0}).".format(
            config.MAX_RECALL_DOCS
        ),
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        metavar="PATH",
        help="SQLite file to write. Default: {0}".format(config.DB_PATH),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Log warnings and errors only; the summary still prints.",
    )
    return parser


def print_summary(summary: pipeline.IngestSummary) -> None:
    print("")
    print("=" * 68)
    print("INGEST SUMMARY  --  {0}".format(summary.db_path))
    print("=" * 68)

    print("{0:<18} {1:<22} {2:>9}  {3:>7}  {4}".format("SOURCE", "ENDPOINT", "ROWS", "SECS", "STATUS"))
    for result in summary.results:
        print(
            "{0:<18} {1:<22} {2:>9,}  {3:>7.1f}  {4}".format(
                result.source, result.endpoint, result.rows, result.seconds, result.status
            )
        )

    print("-" * 68)
    print("TABLE ROW COUNTS")
    for table in SUMMARY_TABLES:
        if table in summary.table_counts:
            print("  {0:<24} {1:>10,}".format(table, summary.table_counts[table]))

    print("-" * 68)
    print("Rows ingested this run: {0:,}".format(summary.total_rows))
    print("Elapsed: {0:.1f}s".format(summary.seconds))

    if summary.failures:
        print("")
        print("FAILED ENDPOINTS ({0}):".format(len(summary.failures)))
        for result in summary.failures:
            print("  {0}/{1}: {2}".format(result.source, result.endpoint, result.error))
    else:
        print("All endpoints succeeded.")
    print("=" * 68)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    import logging

    pipeline.configure_logging(logging.WARNING if args.quiet else logging.INFO)

    max_recalls = args.max_recalls
    if max_recalls is None and args.max_rows is not None:
        max_recalls = args.max_rows

    summary = pipeline.run_full_ingest(
        db_path=args.db,
        include_dpd=not args.recalls_only,
        include_recalls=not args.dpd_only,
        max_rows=args.max_rows,
        max_recalls=max_recalls,
    )
    print_summary(summary)
    return 0 if summary.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
