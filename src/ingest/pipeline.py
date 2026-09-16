"""Orchestrates a full refresh: DPD endpoints first, then the recall corpus.

Failure policy: one endpoint failing is recorded in ingest_run and the run moves
on. A refresh that loses the packaging table is still far more useful than no
refresh at all, and ingest_run makes the gap visible instead of silent.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

from ..db import loader
from .http import HttpClient
from . import dpd_client, recalls_client

log = logging.getLogger(__name__)

# drugproduct populates dim_drug, which every other DPD table has a foreign key
# to, so it has to be loaded before its children regardless of config order.
_PARENT_ENDPOINT = "drugproduct"


def configure_logging(level: int = logging.INFO) -> None:
    """Send progress to stdout. Called by the CLI; a library caller may skip it."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            stream=sys.stdout,
            format="%(asctime)s %(levelname)-7s %(message)s",
            datefmt="%H:%M:%S",
        )


@dataclass
class EndpointResult:
    source: str
    endpoint: str
    table: str
    rows: int = 0
    status: str = "success"
    error: Optional[str] = None
    seconds: float = 0.0


@dataclass
class IngestSummary:
    db_path: str
    results: List[EndpointResult] = field(default_factory=list)
    table_counts: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def failures(self) -> List[EndpointResult]:
        return [r for r in self.results if r.status == "failed"]

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def total_rows(self) -> int:
        return sum(r.rows for r in self.results)


def _ordered_dpd_endpoints() -> List[str]:
    rest = [e for e in config.DPD_ENDPOINTS if e != _PARENT_ENDPOINT]
    return [_PARENT_ENDPOINT] + rest


def _run_step(
    conn: sqlite3.Connection,
    source: str,
    endpoint: str,
    table: str,
    work,
) -> EndpointResult:
    """Run one fetch+load step under ingest_run bookkeeping."""
    result = EndpointResult(source=source, endpoint=endpoint, table=table)
    run_id = loader.start_run(conn, source, endpoint)
    started = time.monotonic()
    log.info("[%s/%s] starting", source, endpoint)
    try:
        result.rows = int(work())
    except Exception as exc:  # deliberately broad: keep the run going
        result.status = "failed"
        result.error = "{0}: {1}".format(type(exc).__name__, exc)
        result.seconds = time.monotonic() - started
        loader.finish_run(conn, run_id, 0, "failed", result.error)
        log.error("[%s/%s] FAILED after %.1fs -- %s", source, endpoint, result.seconds, result.error)
        return result

    result.seconds = time.monotonic() - started
    loader.finish_run(conn, run_id, result.rows, "success")
    log.info("[%s/%s] loaded %d row(s) into %s in %.1fs", source, endpoint, result.rows, table, result.seconds)
    return result


def ingest_dpd(
    conn: sqlite3.Connection,
    client: Optional[HttpClient] = None,
    max_rows: Optional[int] = None,
) -> List[EndpointResult]:
    """Fetch and load all nine DPD endpoints, one at a time."""
    client = client or HttpClient()
    results: List[EndpointResult] = []

    for endpoint in _ordered_dpd_endpoints():
        load_fn = loader.DPD_LOADERS[endpoint]
        table = loader.DPD_TARGET_TABLE[endpoint]

        def work(endpoint=endpoint, load_fn=load_fn):
            # Fetch and load inside the step so only one payload is resident at
            # a time -- the nine bulk pulls together are ~60 MB of JSON.
            rows = dpd_client.fetch_endpoint(endpoint, client=client, max_rows=max_rows)
            return load_fn(conn, rows)

        result = _run_step(conn, "dpd", endpoint, table, work)
        results.append(result)

        if endpoint == _PARENT_ENDPOINT and result.status == "failed":
            log.error("dim_drug could not be loaded; skipping the DPD child endpoints")
            break

    return results


def ingest_recalls(
    conn: sqlite3.Connection,
    client: Optional[HttpClient] = None,
    max_docs: Optional[int] = None,
) -> EndpointResult:
    """Fetch the HEALTH recall listing plus details and load doc_recall."""
    client = client or HttpClient()

    def work():
        records = recalls_client.fetch_recalls(client=client, max_docs=max_docs)
        return loader.load_recalls(conn, records)

    return _run_step(conn, "recalls", config.RECALLS_CATEGORY.lower(), "doc_recall", work)


def run_full_ingest(
    db_path: Optional[Path] = None,
    include_dpd: bool = True,
    include_recalls: bool = True,
    max_rows: Optional[int] = None,
    max_recalls: Optional[int] = None,
    client: Optional[HttpClient] = None,
) -> IngestSummary:
    """Run the whole refresh and return a summary the CLI can print."""
    path = Path(db_path) if db_path is not None else Path(config.DB_PATH)
    init_path = loader.init_db(path)
    client = client or HttpClient()

    started = time.monotonic()
    summary = IngestSummary(db_path=str(init_path))
    conn = loader.connect(init_path)
    try:
        if include_dpd:
            summary.results.extend(ingest_dpd(conn, client=client, max_rows=max_rows))
        if include_recalls:
            summary.results.append(ingest_recalls(conn, client=client, max_docs=max_recalls))
        summary.table_counts = loader.table_counts(conn)
    finally:
        conn.close()

    summary.seconds = time.monotonic() - started
    log.info(
        "ingest finished in %.1fs -- %d row(s), %d failed endpoint(s)",
        summary.seconds,
        summary.total_rows,
        len(summary.failures),
    )
    return summary
