"""Makes the project root importable so tests can `import config` and `from src...`.

pytest prepends the directory holding the rootdir conftest to sys.path, so this
file existing is enough -- no packaging or PYTHONPATH juggling required.
"""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
