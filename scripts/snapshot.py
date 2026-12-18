"""Save today's status snapshot: python scripts/snapshot.py"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.changes.snapshot import take_snapshot  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(take_snapshot())
