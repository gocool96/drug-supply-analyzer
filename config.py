"""Central configuration. Every module imports settings from here.

Kept as one small module on purpose: in an interview you want to be able to
say "all tunable behaviour lives in one file" and have that be true.
"""

from __future__ import annotations

import os
from pathlib import Path

try:  # optional, so the project runs without a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = Path(os.getenv("DSA_DB_PATH", DATA_DIR / "drug_supply.db"))
SCHEMA_PATH = PROJECT_ROOT / "src" / "db" / "schema.sql"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# --- Source APIs -----------------------------------------------------------
# Both are public Government of Canada endpoints. Neither needs a key, which
# is deliberate: anyone can clone this repo and run it.

DPD_BASE_URL = "https://health-products.canada.ca/api/drug"

# drug_code is the join key across all of these.
DPD_ENDPOINTS = (
    "drugproduct",
    "activeingredient",
    "company",
    "form",
    "packaging",
    "route",
    "schedule",
    "status",
    "therapeuticclass",
)

RECALLS_RECENT_URL = "https://healthycanadians.gc.ca/recall-alert-rappel-avis/api/recent/en"
RECALLS_DETAIL_URL = "https://healthycanadians.gc.ca/recall-alert-rappel-avis/api/{recall_id}/en"

# The recalls feed groups results by category. '3' / 'HEALTH' is health
# products (drugs, medical devices) -- the only bucket relevant here.
RECALLS_CATEGORY = "HEALTH"


# --- HTTP behaviour --------------------------------------------------------

HTTP_TIMEOUT_SECONDS = float(os.getenv("DSA_HTTP_TIMEOUT", "60"))
HTTP_MAX_RETRIES = int(os.getenv("DSA_HTTP_RETRIES", "3"))
HTTP_BACKOFF_SECONDS = float(os.getenv("DSA_HTTP_BACKOFF", "1.5"))
HTTP_USER_AGENT = os.getenv(
    "DSA_USER_AGENT",
    "drug-supply-analyzer/1.0 (open-data portfolio project)",
)

# Politeness delay between requests to the same host, in seconds. These are
# public government APIs with no published rate limit -- do not hammer them.
HTTP_COURTESY_DELAY = float(os.getenv("DSA_COURTESY_DELAY", "0.2"))


# --- Ingestion limits ------------------------------------------------------
# The full DPD bulk pull is tens of MB. A limit keeps a first run fast; set
# DSA_MAX_ROWS=0 for a complete load.

MAX_ROWS_PER_ENDPOINT = int(os.getenv("DSA_MAX_ROWS", "0"))
MAX_RECALL_DOCS = int(os.getenv("DSA_MAX_RECALLS", "60"))


# --- RAG -------------------------------------------------------------------

CHUNK_SIZE_CHARS = int(os.getenv("DSA_CHUNK_SIZE", "900"))
CHUNK_OVERLAP_CHARS = int(os.getenv("DSA_CHUNK_OVERLAP", "150"))
RETRIEVAL_TOP_K = int(os.getenv("DSA_TOP_K", "5"))

# 'auto' prefers sentence-transformers when installed and silently falls back
# to TF-IDF so the project always runs. Force one with DSA_EMBEDDINGS.
EMBEDDING_BACKEND = os.getenv("DSA_EMBEDDINGS", "auto")  # auto|sentence-transformers|tfidf
SENTENCE_TRANSFORMER_MODEL = os.getenv(
    "DSA_ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


# --- Answer generation (Anthropic) -----------------------------------------
# Optional. With no API key the RAG layer still retrieves and shows the source
# passages -- it just does not write a natural-language answer over them.

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5")
ANSWER_MAX_TOKENS = int(os.getenv("DSA_ANSWER_MAX_TOKENS", "1500"))


def has_anthropic_credentials() -> bool:
    """True when an Anthropic credential is present in the environment."""
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
