"""Compare two status snapshots and list what changed between them."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

from .snapshot import read_snapshot

# If a new snapshot has this much fewer products than the old one, assume the
# download was cut short. Real products leave the list slowly, a few at a time.
MAX_DROP = 0.05


class SnapshotError(RuntimeError):
    """A snapshot is missing, unreadable or looks incomplete."""


FIELDS = ("drug_code", "change", "old_status", "new_status", "old_date", "new_date")


def _by_code(rows: Sequence[Sequence[str]]) -> Dict[str, Sequence[str]]:
    return {str(row[0]): row for row in rows}


def compare(old_rows: Sequence[Sequence[str]], new_rows: Sequence[Sequence[str]]) -> List[Dict[str, str]]:
    """Return one dict per product that was added, removed or changed status.

    Rows are [drug_code, status, history_date]. A product whose status is the
    same but whose date moved is not reported: the status is what the market
    cares about.
    """
    old, new = _by_code(old_rows), _by_code(new_rows)
    changes: List[Dict[str, str]] = []

    for code in old.keys() | new.keys():
        before, after = old.get(code), new.get(code)
        if before is None:
            kind = "added"
        elif after is None:
            kind = "removed"
        elif before[1] != after[1]:
            kind = "status_changed"
        else:
            continue
        changes.append({
            "drug_code": code,
            "change": kind,
            "old_status": before[1] if before else "",
            "new_status": after[1] if after else "",
            "old_date": before[2] if before else "",
            "new_date": after[2] if after else "",
        })

    changes.sort(key=lambda change: int(change["drug_code"]))
    return changes


def ensure_complete(old_rows: Sequence, new_rows: Sequence, max_drop: float = MAX_DROP) -> None:
    """Refuse to compare when the new snapshot looks cut short.

    Without this, a partial download would be reported as thousands of
    products removed in one day.
    """
    if not new_rows:
        raise SnapshotError("The new snapshot has no products")
    if old_rows and len(new_rows) < len(old_rows) * (1 - max_drop):
        raise SnapshotError(
            "The new snapshot has {0} products, down from {1}: probably incomplete".format(
                len(new_rows), len(old_rows)
            )
        )


def _read(path: Path) -> List[List[str]]:
    try:
        return read_snapshot(path)
    except FileNotFoundError as error:
        raise SnapshotError("Snapshot not found: {0}".format(path)) from error
    except (OSError, EOFError, StopIteration, UnicodeDecodeError, csv.Error) as error:
        raise SnapshotError("Snapshot is unreadable or cut short: {0}".format(path)) from error


def compare_files(old_path: Path, new_path: Path, max_drop: float = MAX_DROP) -> List[Dict[str, str]]:
    old_rows, new_rows = _read(old_path), _read(new_path)
    ensure_complete(old_rows, new_rows, max_drop)
    return compare(old_rows, new_rows)
