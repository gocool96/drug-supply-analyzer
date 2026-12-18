"""Compare two status snapshots and list what changed between them."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

from .snapshot import read_snapshot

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


def compare_files(old_path: Path, new_path: Path) -> List[Dict[str, str]]:
    return compare(read_snapshot(old_path), read_snapshot(new_path))
