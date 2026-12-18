"""The daily run: take a snapshot, compare it with the last one, record changes.

Snapshots stay on the machine that runs this (data/snapshots, not in git).
The list of changes is the small result that gets committed: changes/changes.csv.
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
from pathlib import Path
from typing import Dict, List, Optional

import config

from .compare import FIELDS, SnapshotError, compare_files
from .snapshot import SNAPSHOT_DIR, take_snapshot

log = logging.getLogger(__name__)

CHANGES_FILE = config.PROJECT_ROOT / "changes" / "changes.csv"
COLUMNS = ("detected_date",) + FIELDS
KEEP_SNAPSHOTS = 7


def previous_snapshot(snapshot_dir: Path, newest: Path) -> Optional[Path]:
    """The latest snapshot older than `newest` (file names sort by date)."""
    older = sorted(path for path in Path(snapshot_dir).glob("status-*.csv.gz") if path.name < newest.name)
    return older[-1] if older else None


def merge_changes(path: Path, detected_date: str, changes: List[Dict[str, str]]) -> None:
    """Add today's changes. A second run on the same day replaces that day's rows."""
    kept: List[Dict[str, str]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            kept = [row for row in csv.DictReader(handle) if row["detected_date"] != detected_date]
    todays = [dict(change, detected_date=detected_date) for change in changes]
    rows = kept + todays
    if not rows:
        return  # nothing recorded yet, so do not create an empty file

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prune(snapshot_dir: Path, keep: int = KEEP_SNAPSHOTS) -> None:
    for old in sorted(Path(snapshot_dir).glob("status-*.csv.gz"))[:-keep]:
        old.unlink()


def run(
    snapshot_dir: Path = SNAPSHOT_DIR,
    changes_file: Path = CHANGES_FILE,
    today: Optional[dt.date] = None,
    client=None,
) -> int:
    """Return how many changes were recorded (0 on the very first run)."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    newest = take_snapshot(client=client, out_dir=snapshot_dir, today=today)
    last = previous_snapshot(snapshot_dir, newest)
    if last is None:
        log.info("First snapshot saved; nothing to compare yet")
        return 0

    try:
        changes = compare_files(last, newest)
    except SnapshotError:
        # Do not keep a bad snapshot: tomorrow it would become the "previous" one.
        newest.unlink()
        raise
    merge_changes(changes_file, today.isoformat(), changes)
    prune(snapshot_dir)
    log.info("%d changes since %s", len(changes), last.name)
    return len(changes)
