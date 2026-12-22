"""Questions about the changes file, answered with SQL.

changes/changes.csv is small, so it is loaded into an in-memory SQLite table
and queried with plain SQL. Nothing is written to disk.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import List, Tuple

from .daily import CHANGES_FILE, COLUMNS

# One row per day, kind of change and status.
# "status" is where the product ended up. For a removed product there is no
# new status, so we report the status it had when it disappeared.
CHANGES_PER_DAY_BY_STATUS = """
SELECT detected_date,
       change,
       CASE WHEN new_status = '' THEN old_status ELSE new_status END AS status,
       COUNT(*) AS products
FROM changes
GROUP BY detected_date, change, status
ORDER BY detected_date, change, status
"""


def load(path: Path = CHANGES_FILE) -> sqlite3.Connection:
    """Load the changes file into an in-memory table. A missing file gives an empty table."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE changes (%s)" % ", ".join(COLUMNS))
    path = Path(path)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [tuple(row[column] for column in COLUMNS) for row in csv.DictReader(handle)]
        conn.executemany("INSERT INTO changes VALUES (%s)" % ", ".join("?" * len(COLUMNS)), rows)
    return conn


def changes_per_day_by_status(path: Path = CHANGES_FILE) -> List[Tuple[str, str, str, int]]:
    conn = load(path)
    try:
        return conn.execute(CHANGES_PER_DAY_BY_STATUS).fetchall()
    finally:
        conn.close()


def main() -> None:
    rows = changes_per_day_by_status()
    if not rows:
        print("No changes recorded yet.")
        return
    print("%-12s %-15s %-22s %s" % ("day", "change", "status", "products"))
    for day, kind, status, count in rows:
        print("%-12s %-15s %-22s %d" % (day, kind, status, count))


if __name__ == "__main__":
    main()
