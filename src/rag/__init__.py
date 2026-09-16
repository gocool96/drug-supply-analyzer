"""Retrieval-augmented generation over Health Canada recall notices.

Pipeline: chunk the documents -> embed each chunk -> store the vectors in
SQLite -> embed the question with the SAME backend -> cosine-rank the chunks ->
hand the top passages to an LLM that is told to answer only from them.

The package lives under src/ but imports the project-level config module, so a
plain "python -m pytest" or "streamlit run app.py" from the repo root works
without installing the project. Bootstrapping sys.path here (rather than in
every module) keeps that hack in exactly one place.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

__all__ = ["chunking", "embeddings", "store", "index", "qa"]
