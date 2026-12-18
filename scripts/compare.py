"""Show what changed between two snapshots: python scripts/compare.py OLD NEW"""

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.changes.compare import compare_files  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python scripts/compare.py OLD.csv.gz NEW.csv.gz")
    changes = compare_files(Path(sys.argv[1]), Path(sys.argv[2]))
    print(dict(collections.Counter(change["change"] for change in changes)))
    for change in changes[:20]:
        print(change)
