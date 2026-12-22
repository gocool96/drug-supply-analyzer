"""Print changes per day by status: python scripts/changes_report.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.changes.report import main  # noqa: E402

if __name__ == "__main__":
    main()
