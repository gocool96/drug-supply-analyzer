"""Tests for the database layer, against a throwaway SQLite file.

The idempotency tests are the important ones: a refresh re-pulls the whole
public dataset, so running it twice has to leave the database unchanged.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List

import pytest

from src.db import loader


# ---------------------------------------------------------------------------
# Fixtures and sample payloads (shaped exactly like the live API responses)
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_path(tmp_path):
    return tmp_path / "test_drug_supply.db"


@pytest.fixture()
def conn(db_path):
    loader.init_db(db_path)
    connection = loader.connect(db_path)
    yield connection
    connection.close()


DRUGS: List[Dict[str, Any]] = [
    {
        "drug_code": 65137,
        "class_name": "Human",
        "drug_identification_number": "02241497",
        "brand_name": "VENTOLIN HFA",
        "descriptor": "",
        "number_of_ais": "1",
        "ai_group_no": "0108887003",
        "company_name": "GLAXOSMITHKLINE INC",
        "last_update_date": "2026-07-07",
    },
    {
        "drug_code": 225,
        "class_name": "Human",
        "drug_identification_number": "00000019",
        "brand_name": "PLACIDYL CAP 200MG",
        "descriptor": "",
        "number_of_ais": "1",
        "ai_group_no": "0100000019",
        "company_name": "ABBOTT LABORATORIES, LIMITED",
        "last_update_date": "1998-01-01",
    },
]

INGREDIENTS = [
    {"drug_code": 65137, "ingredient_name": "SALBUTAMOL (SALBUTAMOL SULFATE)",
     "strength": "100", "strength_unit": "MCG", "dosage_value": "", "dosage_unit": "ACT"},
    {"drug_code": 225, "ingredient_name": "ETHCHLORVYNOL", "strength": "200",
     "strength_unit": "MG", "dosage_value": "", "dosage_unit": ""},
    # Orphan: no matching dim_drug row, so the FK would reject it.
    {"drug_code": 999999, "ingredient_name": "GHOST", "strength": "1",
     "strength_unit": "MG", "dosage_value": "", "dosage_unit": ""},
]

COMPANIES = [
    {"company_code": 11423, "company_name": "ROFIL MEDICAL INTERNATIONAL N.V.",
     "company_type": "DIN OWNER", "street_name": "Kleine Krogt 4", "city_name": "Breda",
     "province_name": None, "country_name": "Netherlands", "postal_code": "4825 AB",
     "post_office_box": None, "suite_number": None},
]

FORMS = [{"drug_code": 65137, "pharmaceutical_form_code": 12, "pharmaceutical_form_name": "AEROSOL"}]
ROUTES = [{"drug_code": 65137, "route_of_administration_code": 20,
           "route_of_administration_name": "INHALATION"}]
SCHEDULES = [{"drug_code": 65137, "schedule_name": "Prescription"}]
CLASSES = [{"drug_code": 65137, "tc_atc_number": "R03AC02", "tc_atc": "SALBUTAMOL"}]
PACKAGING = [
    {"drug_code": 65137, "upc": "", "package_size": "", "package_size_unit": "",
     "package_type": "", "product_information": "200 Doses"},
    {"drug_code": 65137, "upc": "", "package_size": "", "package_size_unit": "",
     "package_type": "", "product_information": "60 Doses"},
]
STATUSES = [
    {"drug_code": 65137, "status": "Marketed", "history_date": "2001-11-22",
     "original_market_date": "2001-11-22", "external_status_code": 2,
     "expiration_date": None, "lot_number": ""},
    {"drug_code": 225, "status": "Cancelled Post Market", "history_date": "1996-09-10",
     "original_market_date": "1971-12-31", "external_status_code": 4,
     "expiration_date": None, "lot_number": ""},
]

RECALLS = [
    {"recall_id": "76745", "title": "Mint-Losartan/HCTZ product recall", "url": "https://x/76745",
     "category": "3", "start_date": "2021-10-25", "date_published": None,
     "full_text": "Summary\nIssue: Product Safety"},
]


def load_everything(conn: sqlite3.Connection) -> Dict[str, int]:
    """Run every loader once, in dependency order."""
    return {
        "dim_drug": loader.load_drug_products(conn, DRUGS),
        "dim_company": loader.load_companies(conn, COMPANIES),
        "dim_active_ingredient": loader.load_active_ingredients(conn, INGREDIENTS),
        "dim_form": loader.load_forms(conn, FORMS),
        "dim_route": loader.load_routes(conn, ROUTES),
        "dim_schedule": loader.load_schedules(conn, SCHEDULES),
        "dim_therapeutic_class": loader.load_therapeutic_classes(conn, CLASSES),
        "dim_packaging": loader.load_packaging(conn, PACKAGING),
        "fact_status": loader.load_statuses(conn, STATUSES),
        "doc_recall": loader.load_recalls(conn, RECALLS),
    }


def count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute("SELECT COUNT(*) FROM {0}".format(table)).fetchone()[0]


# ---------------------------------------------------------------------------
# Schema bootstrap
# ---------------------------------------------------------------------------


def test_init_db_creates_the_expected_objects(db_path):
    loader.init_db(db_path)
    assert db_path.exists()
    conn = loader.connect(db_path)
    try:
        names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
        }
    finally:
        conn.close()
    assert {"dim_drug", "fact_status", "doc_recall", "rag_chunk", "ingest_run"} <= names
    assert "v_current_status" in names


def test_init_db_is_idempotent(db_path):
    loader.init_db(db_path)
    conn = loader.connect(db_path)
    loader.load_drug_products(conn, DRUGS)
    conn.close()

    loader.init_db(db_path)  # must not raise and must not wipe data
    loader.init_db(db_path)

    conn = loader.connect(db_path)
    try:
        assert count(conn, "dim_drug") == len(DRUGS)
    finally:
        conn.close()


def test_connect_enables_foreign_keys(conn):
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_foreign_keys_are_actually_enforced(conn):
    loader.load_drug_products(conn, DRUGS)
    with pytest.raises(sqlite3.IntegrityError):
        with conn:
            conn.execute(
                "INSERT INTO fact_status (drug_code, status, history_date) VALUES (?, ?, ?)",
                (424242, "Marketed", "2020-01-01"),
            )


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_loading_twice_does_not_duplicate_rows(conn):
    first = load_everything(conn)
    counts_after_first = {table: count(conn, table) for table in first}

    second = load_everything(conn)
    counts_after_second = {table: count(conn, table) for table in second}

    assert counts_after_first == counts_after_second
    assert counts_after_first["dim_drug"] == 2
    assert counts_after_first["dim_packaging"] == 2
    assert counts_after_first["fact_status"] == 2
    assert counts_after_first["doc_recall"] == 1


def test_reload_updates_changed_attributes(conn):
    loader.load_drug_products(conn, DRUGS)
    changed = [dict(DRUGS[0], brand_name="VENTOLIN HFA (RENAMED)")]
    loader.load_drug_products(conn, changed)

    row = conn.execute(
        "SELECT brand_name FROM dim_drug WHERE drug_code = 65137"
    ).fetchone()
    assert row["brand_name"] == "VENTOLIN HFA (RENAMED)"
    assert count(conn, "dim_drug") == 2


def test_packaging_reload_drops_retired_packages(conn):
    # dim_packaging has no unique key, so it is replaced per drug_code.
    loader.load_drug_products(conn, DRUGS)
    loader.load_packaging(conn, PACKAGING)
    loader.load_packaging(conn, PACKAGING[:1])
    assert count(conn, "dim_packaging") == 1


def test_duplicate_rows_within_one_batch_collapse(conn):
    loader.load_drug_products(conn, DRUGS)
    loader.load_active_ingredients(conn, INGREDIENTS + INGREDIENTS)
    assert count(conn, "dim_active_ingredient") == 2


# ---------------------------------------------------------------------------
# Orphan filtering and coercion
# ---------------------------------------------------------------------------


def test_orphan_child_rows_are_skipped_not_fatal(conn):
    loader.load_drug_products(conn, DRUGS)
    rows = loader.load_active_ingredients(conn, INGREDIENTS)
    assert rows == 2  # the drug_code 999999 row is dropped
    assert count(conn, "dim_active_ingredient") == 2


def test_number_of_ais_string_is_stored_as_integer(conn):
    loader.load_drug_products(conn, DRUGS)
    row = conn.execute("SELECT number_of_ais FROM dim_drug WHERE drug_code = 65137").fetchone()
    assert row["number_of_ais"] == 1


def test_empty_strings_become_null_for_non_key_columns(conn):
    loader.load_drug_products(conn, DRUGS)
    row = conn.execute("SELECT descriptor FROM dim_drug WHERE drug_code = 65137").fetchone()
    assert row["descriptor"] is None


def test_null_key_column_still_deduplicates(conn):
    # SQLite treats NULLs as distinct inside a UNIQUE constraint, so key
    # columns are normalized to "" -- otherwise this would insert twice.
    loader.load_drug_products(conn, DRUGS)
    rows = [{"drug_code": 65137, "schedule_name": None}]
    loader.load_schedules(conn, rows)
    loader.load_schedules(conn, rows)
    assert count(conn, "dim_schedule") == 1


def test_recalls_without_text_are_rejected(conn):
    bad = [{"recall_id": "1", "title": "Empty", "full_text": "   "}]
    assert loader.load_recalls(conn, bad) == 0
    assert count(conn, "doc_recall") == 0


# ---------------------------------------------------------------------------
# ingest_run bookkeeping
# ---------------------------------------------------------------------------


def test_start_and_finish_run_success(conn):
    run_id = loader.start_run(conn, "dpd", "drugproduct")
    row = conn.execute("SELECT * FROM ingest_run WHERE run_id = ?", (run_id,)).fetchone()
    assert row["status"] == "running"
    assert row["finished_at"] is None

    loader.finish_run(conn, run_id, rows=1234, status="success")
    row = conn.execute("SELECT * FROM ingest_run WHERE run_id = ?", (run_id,)).fetchone()
    assert row["status"] == "success"
    assert row["rows_ingested"] == 1234
    assert row["finished_at"] is not None
    assert row["error_message"] is None


def test_finish_run_records_failure(conn):
    run_id = loader.start_run(conn, "recalls", "health")
    loader.finish_run(conn, run_id, 0, "failed", "FetchError: HTTP 503")
    row = conn.execute("SELECT * FROM ingest_run WHERE run_id = ?", (run_id,)).fetchone()
    assert row["status"] == "failed"
    assert "503" in row["error_message"]


# ---------------------------------------------------------------------------
# View and reporting helpers
# ---------------------------------------------------------------------------


def test_current_status_view_returns_latest_row_per_drug(conn):
    loader.load_drug_products(conn, DRUGS)
    history = STATUSES + [
        {"drug_code": 65137, "status": "Dormant", "history_date": "2024-05-01",
         "original_market_date": "2001-11-22", "external_status_code": 3,
         "expiration_date": None, "lot_number": ""},
    ]
    loader.load_statuses(conn, history)

    row = conn.execute(
        "SELECT status FROM v_current_status WHERE drug_code = 65137"
    ).fetchone()
    assert row["status"] == "Dormant"


def test_table_counts_covers_every_table(conn):
    load_everything(conn)
    counts = loader.table_counts(conn)
    assert counts["dim_drug"] == 2
    assert counts["doc_recall"] == 1
    assert counts["rag_chunk"] == 0


def test_known_drug_codes(conn):
    loader.load_drug_products(conn, DRUGS)
    assert loader.known_drug_codes(conn) == {65137, 225}
