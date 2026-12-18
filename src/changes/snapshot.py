"""Save a small daily snapshot of every product's market status.

The status feed has one row per product. Only three of its columns are needed
to spot a change, so the snapshot keeps just those: drug_code, status and
history_date (the date the status was set). Two snapshots can then be compared
to find products that were added, removed or changed (next step).
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import config

from src.ingest import dpd_client
from src.ingest.http import HttpClient

log = logging.getLogger(__name__)

SNAPSHOT_DIR = config.DATA_DIR / "snapshots"
COLUMNS = ("drug_code", "status", "history_date")


def snapshot_rows(rows: Iterable[Dict[str, Any]]) -> List[List[Any]]:
    """Keep the three columns, in a fixed order, so equal data gives equal files."""
    kept = [
        [int(row["drug_code"]), row.get("status") or "", row.get("history_date") or ""]
        for row in rows
        if row.get("drug_code") is not None
    ]
    kept.sort()
    return kept


def write_snapshot(rows: List[List[Any]], path: Path) -> Path:
    """Write a gzipped CSV. mtime=0 keeps the bytes identical for identical data."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write(text.getvalue().encode("utf-8"))
    return path


def read_snapshot(path: Path) -> List[List[str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)  # header
        return [row for row in reader]


def take_snapshot(
    client: Optional[HttpClient] = None,
    out_dir: Path = SNAPSHOT_DIR,
    today: Optional[dt.date] = None,
) -> Path:
    """Download the status feed and save today's snapshot."""
    rows = snapshot_rows(dpd_client.fetch_endpoint("status", client=client, max_rows=0))
    if not rows:
        # An empty file would look like "every product was removed" tomorrow.
        raise RuntimeError("Status feed returned no rows; no snapshot written")

    today = today or dt.datetime.now(dt.timezone.utc).date()
    path = write_snapshot(rows, Path(out_dir) / "status-{0}.csv.gz".format(today.isoformat()))
    log.info("Saved %d products to %s", len(rows), path)
    return path
