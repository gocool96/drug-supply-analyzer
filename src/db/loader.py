"""SQLite schema bootstrap and idempotent loaders.

Design decisions worth being able to defend:

* Plain ``sqlite3``, no ORM. The schema is fixed and hand-tuned; an ORM would
  add a dependency and hide the SQL that is the point of the project.
* Every loader is idempotent. Refreshing is a full re-pull of a public API, so
  running it twice in a row must leave the database identical. Tables with a
  UNIQUE constraint use ``INSERT ... ON CONFLICT DO UPDATE``; dim_packaging has
  no natural key in the schema, so its rows are replaced per drug_code.
* Child rows are filtered against dim_drug before insert. With
  MAX_ROWS_PER_ENDPOINT set, the child endpoints reference drug_codes that were
  truncated out of the parent pull, and the foreign key would reject them.
* Writes go through executemany inside one transaction per table. Committing
  per row turns a 120k-row load into 120k fsyncs.
"""

from __future__ import annotations

import datetime as dt
import logging
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import config

log = logging.getLogger(__name__)

# Parameter batch size. SQLite's default host-parameter limit is 32766 and each
# row costs (number of columns) parameters, so 1000 rows stays well inside it
# for our widest table while keeping the Python-side list small.
BATCH_SIZE = 1000


# ---------------------------------------------------------------------------
# Connection / schema
# ---------------------------------------------------------------------------


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open a connection with row access by name and FK enforcement on.

    SQLite disables foreign keys by default and the pragma is per-connection,
    so it has to be set here rather than in schema.sql.
    """
    path = Path(db_path) if db_path is not None else Path(config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Optional[Path] = None) -> Path:
    """Create the database from schema.sql. Safe to call repeatedly."""
    path = Path(db_path) if db_path is not None else Path(config.DB_PATH)
    schema_sql = Path(config.SCHEMA_PATH).read_text(encoding="utf-8")
    conn = connect(path)
    try:
        with conn:  # every statement in schema.sql is CREATE ... IF NOT EXISTS
            conn.executescript(schema_sql)
    finally:
        conn.close()
    log.info("database ready at %s", path)
    return path


# ---------------------------------------------------------------------------
# Value coercion
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _key_text(value: Any) -> str:
    """Text for a column inside a UNIQUE constraint.

    SQLite treats NULLs as distinct, so a NULL in a unique key would silently
    let duplicates through on the second load. Key columns get "" instead.
    """
    return "" if value is None else str(value).strip()


def _int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# ingest_run bookkeeping
# ---------------------------------------------------------------------------


def start_run(conn: sqlite3.Connection, source: str, endpoint: str) -> int:
    """Open an ingest_run row and return its run_id."""
    with conn:
        cursor = conn.execute(
            "INSERT INTO ingest_run (source, endpoint, started_at, status) "
            "VALUES (?, ?, ?, 'running')",
            (source, endpoint, _utc_now()),
        )
    return int(cursor.lastrowid)


def finish_run(
    conn: sqlite3.Connection,
    run_id: int,
    rows: int = 0,
    status: str = "success",
    error: Optional[str] = None,
) -> None:
    """Close an ingest_run row. Error text is truncated -- tracebacks are noise here."""
    message = None if error is None else str(error)[:2000]
    with conn:
        conn.execute(
            "UPDATE ingest_run SET finished_at = ?, rows_ingested = ?, status = ?, "
            "error_message = ? WHERE run_id = ?",
            (_utc_now(), int(rows), status, message, int(run_id)),
        )


# ---------------------------------------------------------------------------
# Generic write helpers
# ---------------------------------------------------------------------------


def _executemany_batched(
    conn: sqlite3.Connection, sql: str, params: Sequence[Tuple[Any, ...]]
) -> int:
    if not params:
        return 0
    with conn:  # one transaction for the whole table
        for start in range(0, len(params), BATCH_SIZE):
            conn.executemany(sql, params[start : start + BATCH_SIZE])
    return len(params)


def known_drug_codes(conn: sqlite3.Connection) -> Set[int]:
    """drug_codes currently present in dim_drug (the FK target)."""
    return {row[0] for row in conn.execute("SELECT drug_code FROM dim_drug")}


def _child_params(
    conn: sqlite3.Connection,
    rows: Iterable[Dict[str, Any]],
    builder: Callable[[Dict[str, Any], int], Tuple[Any, ...]],
) -> Tuple[List[Tuple[Any, ...]], List[int]]:
    """Build parameter tuples for a drug_code-keyed child table, dropping orphans."""
    valid = known_drug_codes(conn)
    params: List[Tuple[Any, ...]] = []
    codes: List[int] = []
    skipped = 0
    for row in rows:
        drug_code = _int(row.get("drug_code"))
        if drug_code is None or drug_code not in valid:
            skipped += 1
            continue
        params.append(builder(row, drug_code))
        codes.append(drug_code)
    if skipped:
        log.info("skipped %d child row(s) with no matching dim_drug row", skipped)
    return params, codes


def table_counts(conn: sqlite3.Connection) -> Dict[str, int]:
    """Row count per table, for the run summary."""
    names = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    return {
        name: int(conn.execute("SELECT COUNT(*) FROM {0}".format(name)).fetchone()[0])
        for name in names
    }


# ---------------------------------------------------------------------------
# Loaders -- one per DPD endpoint, plus recalls
# ---------------------------------------------------------------------------


def load_drug_products(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    now = _utc_now()
    params = []
    for row in rows:
        drug_code = _int(row.get("drug_code"))
        if drug_code is None:
            continue
        params.append(
            (
                drug_code,
                _text(row.get("drug_identification_number")),
                _text(row.get("brand_name")),
                _text(row.get("class_name")),
                _text(row.get("company_name")),
                _text(row.get("descriptor")),
                _int(row.get("number_of_ais")),
                _text(row.get("ai_group_no")),
                _text(row.get("last_update_date")),
                now,
            )
        )
    sql = """
        INSERT INTO dim_drug (
            drug_code, drug_identification_number, brand_name, class_name,
            company_name, descriptor, number_of_ais, ai_group_no,
            last_update_date, ingested_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(drug_code) DO UPDATE SET
            drug_identification_number = excluded.drug_identification_number,
            brand_name                 = excluded.brand_name,
            class_name                 = excluded.class_name,
            company_name               = excluded.company_name,
            descriptor                 = excluded.descriptor,
            number_of_ais              = excluded.number_of_ais,
            ai_group_no                = excluded.ai_group_no,
            last_update_date           = excluded.last_update_date,
            ingested_at                = excluded.ingested_at
    """
    return _executemany_batched(conn, sql, params)


def load_companies(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    now = _utc_now()
    params = []
    for row in rows:
        company_code = _int(row.get("company_code"))
        if company_code is None:
            continue
        params.append(
            (
                company_code,
                _text(row.get("company_name")),
                _text(row.get("company_type")),
                _text(row.get("street_name")),
                _text(row.get("city_name")),
                _text(row.get("province_name")),
                _text(row.get("country_name")),
                _text(row.get("postal_code")),
                _text(row.get("post_office_box")),
                _text(row.get("suite_number")),
                now,
            )
        )
    sql = """
        INSERT INTO dim_company (
            company_code, company_name, company_type, street_name, city_name,
            province_name, country_name, postal_code, post_office_box,
            suite_number, ingested_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(company_code) DO UPDATE SET
            company_name    = excluded.company_name,
            company_type    = excluded.company_type,
            street_name     = excluded.street_name,
            city_name       = excluded.city_name,
            province_name   = excluded.province_name,
            country_name    = excluded.country_name,
            postal_code     = excluded.postal_code,
            post_office_box = excluded.post_office_box,
            suite_number    = excluded.suite_number,
            ingested_at     = excluded.ingested_at
    """
    return _executemany_batched(conn, sql, params)


def load_active_ingredients(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    params, _ = _child_params(
        conn,
        rows,
        lambda row, code: (
            code,
            _key_text(row.get("ingredient_name")),
            _key_text(row.get("strength")),
            _key_text(row.get("strength_unit")),
            _text(row.get("dosage_value")),
            _text(row.get("dosage_unit")),
        ),
    )
    sql = """
        INSERT INTO dim_active_ingredient (
            drug_code, ingredient_name, strength, strength_unit,
            dosage_value, dosage_unit
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(drug_code, ingredient_name, strength, strength_unit)
        DO UPDATE SET
            dosage_value = excluded.dosage_value,
            dosage_unit  = excluded.dosage_unit
    """
    return _executemany_batched(conn, sql, params)


def load_forms(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    params, _ = _child_params(
        conn,
        rows,
        lambda row, code: (
            code,
            _int(row.get("pharmaceutical_form_code")),
            _text(row.get("pharmaceutical_form_name")),
        ),
    )
    sql = """
        INSERT INTO dim_form (
            drug_code, pharmaceutical_form_code, pharmaceutical_form_name
        ) VALUES (?, ?, ?)
        ON CONFLICT(drug_code, pharmaceutical_form_code) DO UPDATE SET
            pharmaceutical_form_name = excluded.pharmaceutical_form_name
    """
    return _executemany_batched(conn, sql, params)


def load_routes(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    params, _ = _child_params(
        conn,
        rows,
        lambda row, code: (
            code,
            _int(row.get("route_of_administration_code")),
            _text(row.get("route_of_administration_name")),
        ),
    )
    sql = """
        INSERT INTO dim_route (
            drug_code, route_of_administration_code, route_of_administration_name
        ) VALUES (?, ?, ?)
        ON CONFLICT(drug_code, route_of_administration_code) DO UPDATE SET
            route_of_administration_name = excluded.route_of_administration_name
    """
    return _executemany_batched(conn, sql, params)


def load_schedules(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    params, _ = _child_params(
        conn, rows, lambda row, code: (code, _key_text(row.get("schedule_name")))
    )
    # The unique key covers every column, so a conflict has nothing to update.
    sql = """
        INSERT INTO dim_schedule (drug_code, schedule_name) VALUES (?, ?)
        ON CONFLICT(drug_code, schedule_name) DO NOTHING
    """
    return _executemany_batched(conn, sql, params)


def load_therapeutic_classes(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    params, _ = _child_params(
        conn,
        rows,
        lambda row, code: (
            code,
            _key_text(row.get("tc_atc_number")),
            _text(row.get("tc_atc")),
        ),
    )
    sql = """
        INSERT INTO dim_therapeutic_class (drug_code, tc_atc_number, tc_atc)
        VALUES (?, ?, ?)
        ON CONFLICT(drug_code, tc_atc_number) DO UPDATE SET
            tc_atc = excluded.tc_atc
    """
    return _executemany_batched(conn, sql, params)


def load_packaging(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    """Replace the packaging rows for every drug_code in this batch.

    dim_packaging has no UNIQUE constraint (a product legitimately has several
    near-identical package rows, and DPD gives no stable package id), so
    ON CONFLICT has nothing to key on. Delete-then-insert scoped to the affected
    drug_codes keeps the load idempotent and also drops packages that Health
    Canada has retired.
    """
    params, codes = _child_params(
        conn,
        rows,
        lambda row, code: (
            code,
            _text(row.get("upc")),
            _text(row.get("package_size")),
            _text(row.get("package_size_unit")),
            _text(row.get("package_type")),
            _text(row.get("product_information")),
        ),
    )
    if not params:
        return 0

    unique_codes = sorted(set(codes))
    sql = """
        INSERT INTO dim_packaging (
            drug_code, upc, package_size, package_size_unit, package_type,
            product_information
        ) VALUES (?, ?, ?, ?, ?, ?)
    """
    with conn:
        # Delete every affected drug_code up front, not per batch, or a later
        # batch would wipe rows an earlier one just inserted.
        for start in range(0, len(unique_codes), BATCH_SIZE):
            chunk = unique_codes[start : start + BATCH_SIZE]
            placeholders = ",".join("?" * len(chunk))
            conn.execute(
                "DELETE FROM dim_packaging WHERE drug_code IN ({0})".format(placeholders),
                chunk,
            )
        for start in range(0, len(params), BATCH_SIZE):
            conn.executemany(sql, params[start : start + BATCH_SIZE])
    return len(params)


def load_statuses(conn: sqlite3.Connection, rows: Iterable[Dict[str, Any]]) -> int:
    params, _ = _child_params(
        conn,
        rows,
        lambda row, code: (
            code,
            _key_text(row.get("status")),
            _key_text(row.get("history_date")),
            _text(row.get("original_market_date")),
            _text(row.get("expiration_date")),
            _int(row.get("external_status_code")),
            _text(row.get("lot_number")),
        ),
    )
    sql = """
        INSERT INTO fact_status (
            drug_code, status, history_date, original_market_date,
            expiration_date, external_status_code, lot_number
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(drug_code, status, history_date) DO UPDATE SET
            original_market_date = excluded.original_market_date,
            expiration_date      = excluded.expiration_date,
            external_status_code = excluded.external_status_code,
            lot_number           = excluded.lot_number
    """
    return _executemany_batched(conn, sql, params)


def load_recalls(conn: sqlite3.Connection, records: Iterable[Dict[str, Any]]) -> int:
    now = _utc_now()
    params = []
    for record in records:
        recall_id = _text(record.get("recall_id"))
        title = _text(record.get("title"))
        full_text = record.get("full_text") or ""
        if not recall_id or not title or not full_text.strip():
            continue  # title and full_text are NOT NULL in the schema
        params.append(
            (
                recall_id,
                title,
                _text(record.get("url")),
                _text(record.get("category")),
                _text(record.get("start_date")),
                _text(record.get("date_published")),
                full_text,
                now,
            )
        )
    sql = """
        INSERT INTO doc_recall (
            recall_id, title, url, category, start_date, date_published,
            full_text, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(recall_id) DO UPDATE SET
            title          = excluded.title,
            url            = excluded.url,
            category       = excluded.category,
            start_date     = excluded.start_date,
            date_published = excluded.date_published,
            full_text      = excluded.full_text,
            fetched_at     = excluded.fetched_at
    """
    return _executemany_batched(conn, sql, params)


# Maps a DPD endpoint name to its loader, so the pipeline can iterate over
# config.DPD_ENDPOINTS without a chain of if-statements.
DPD_LOADERS: Dict[str, Callable[[sqlite3.Connection, Iterable[Dict[str, Any]]], int]] = {
    "drugproduct": load_drug_products,
    "activeingredient": load_active_ingredients,
    "company": load_companies,
    "form": load_forms,
    "packaging": load_packaging,
    "route": load_routes,
    "schedule": load_schedules,
    "status": load_statuses,
    "therapeuticclass": load_therapeutic_classes,
}

DPD_TARGET_TABLE: Dict[str, str] = {
    "drugproduct": "dim_drug",
    "activeingredient": "dim_active_ingredient",
    "company": "dim_company",
    "form": "dim_form",
    "packaging": "dim_packaging",
    "route": "dim_route",
    "schedule": "dim_schedule",
    "status": "fact_status",
    "therapeuticclass": "dim_therapeutic_class",
}
