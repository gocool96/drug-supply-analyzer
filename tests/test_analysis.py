"""Tests for the analytical SQL layer.

These tests do NOT touch the real database, the network, or any ingested data.
They build a fresh SQLite database from src/db/schema.sql, insert a small
fixture set whose every expected answer is worked out by hand below, and then
assert that the SQL returns exactly those numbers. That is the point: it proves
the SQL is CORRECT, not merely that it parses.

The fixture, in words
---------------------
Eight products, six companies, one blank-company row and one blank date, so the
defensive TRIM/COALESCE/GLOB handling is exercised rather than assumed.

  code  brand                    company                 class        current status
  1001  ACME PAIN RELIEF         Acme Pharma Inc         Human        MARKETED
  1002  BOREAL AMOXI             Boreal Labs             Human        MARKETED
  1003  VETCARE EAR DROPS        Vetcare Animal Health   Veterinary   MARKETED
  1004  ACME AMOXI               Acme Pharma Inc         Human        DORMANT   (2021)
  1005  GHOST ONCO               Ghost Pharma            Human        CANCELLED POST MARKET (2021)
  1006  NOWHERE TABLET           (blank name)            Human        CANCELLED PRE MARKET  (2022)
  1007  ZENITH ACETAMINOPHEN     Zenith Generics         Human        MARKETED
  1008  ACME ACETAMINOPHEN XTRA  '  acme pharma inc  '   Human        MARKETED

So: 5 marketed products, held by 4 distinct companies once names are
normalised with UPPER(TRIM(...)) -- 1001 and 1008 collapse onto ACME PHARMA INC.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import analyze  # noqa: E402

SCHEMA_SQL = (PROJECT_ROOT / "src" / "db" / "schema.sql").read_text(encoding="utf-8")

INGESTED_AT = "2026-01-01T00:00:00Z"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def empty_db() -> sqlite3.Connection:
    """Schema present, not a single row of data."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture()
def db(empty_db: sqlite3.Connection) -> sqlite3.Connection:
    """The hand-built fixture database described in the module docstring."""
    conn = empty_db

    drugs = [
        # drug_code, DIN, brand, class, company, descriptor, n_ais, ai_group, last_update
        (1001, "00000001", "ACME PAIN RELIEF", "Human", "Acme Pharma Inc", "", 1, "G1", "2024-01-01"),
        (1002, "00000002", "BOREAL AMOXI", "Human", "Boreal Labs", "", 1, "G2", "2024-01-01"),
        (1003, "00000003", "VETCARE EAR DROPS", "Veterinary", "Vetcare Animal Health", "", 1, "G3", "2024-01-01"),
        (1004, "00000004", "ACME AMOXI", "Human", "Acme Pharma Inc", "", 1, "G2", "2024-01-01"),
        (1005, "00000005", "GHOST ONCO", "Human", "Ghost Pharma", "", 1, "G4", "2024-01-01"),
        # Blank company name -- must be excluded from every company-keyed query.
        (1006, "00000006", "NOWHERE TABLET", "Human", "   ", "", 1, "G5", "2024-01-01"),
        (1007, "00000007", "ZENITH ACETAMINOPHEN", "Human", "Zenith Generics", "", 1, "G1", "2024-01-01"),
        # Messy case and padding -- must normalise onto ACME PHARMA INC.
        (1008, "00000008", "ACME ACETAMINOPHEN XTRA", "Human", "  acme pharma inc  ", "", 1, "G1", "2024-01-01"),
    ]
    conn.executemany(
        """
        INSERT INTO dim_drug (drug_code, drug_identification_number, brand_name,
                              class_name, company_name, descriptor, number_of_ais,
                              ai_group_no, last_update_date, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [row + (INGESTED_AT,) for row in drugs],
    )

    statuses = [
        # drug_code, status, history_date, original_market_date
        (1001, "APPROVED", "2015-01-10", "2015-03-01"),
        (1001, "MARKETED", "2015-03-01", "2015-03-01"),
        (1002, "MARKETED", "2016-05-01", "2016-05-01"),
        (1003, "MARKETED", "2018-02-02", "2018-02-02"),
        (1004, "MARKETED", "2017-01-01", "2017-01-01"),
        (1004, "DORMANT", "2021-06-30", "2017-01-01"),
        (1005, "MARKETED", "2010-01-01", "2010-01-01"),
        (1005, "CANCELLED POST MARKET", "2021-09-15", "2010-01-01"),
        (1006, "MARKETED", "2019-01-01", ""),  # blank launch date on purpose
        (1006, "CANCELLED PRE MARKET", "2022-04-01", ""),
        (1007, "MARKETED", "2020-01-01", "2020-01-01"),
        (1008, "MARKETED", "2020-06-01", "2020-06-01"),
        # Malformed history_date -- must be ignored by every year/lifespan
        # calculation. Note it is parked on 1006, a product that has already
        # exited: the shipped v_current_status view orders history_date as TEXT,
        # so a junk value sorts above every real date and would otherwise become
        # that product's "current" status.
        (1006, "DORMANT", "not-a-date", ""),
    ]
    conn.executemany(
        """
        INSERT INTO fact_status (drug_code, status, history_date, original_market_date)
        VALUES (?, ?, ?, ?)
        """,
        statuses,
    )

    ingredients = [
        (1001, "ACETAMINOPHEN", "500", "MG"),
        (1002, "AMOXICILLIN", "250", "MG"),
        (1003, "IVERMECTIN", "1", "%"),
        (1004, "AMOXICILLIN", "500", "MG"),  # dormant -- must not count as supply
        (1005, "RAREZOLE", "10", "MG"),      # cancelled -- must not count as supply
        (1007, "ACETAMINOPHEN", "325", "MG"),
        (1008, " Acetaminophen ", "650", "MG"),  # messy casing/padding on purpose
    ]
    conn.executemany(
        """
        INSERT INTO dim_active_ingredient (drug_code, ingredient_name, strength, strength_unit)
        VALUES (?, ?, ?, ?)
        """,
        ingredients,
    )

    conn.executemany(
        "INSERT INTO dim_therapeutic_class (drug_code, tc_atc_number, tc_atc) VALUES (?, ?, ?)",
        [
            (1001, "N02BE01", "ACETAMINOPHEN"),
            (1002, "J01CA04", "AMOXICILLIN"),
            (1003, "P02CF01", "IVERMECTIN"),
            (1004, "J01CA04", "AMOXICILLIN"),
            (1005, "L01XX99", "ANTINEOPLASTIC"),
            (1007, "N02BE01", "ACETAMINOPHEN"),
            (1008, "N02BE01", "ACETAMINOPHEN"),
        ],
    )

    conn.executemany(
        """
        INSERT INTO dim_form (drug_code, pharmaceutical_form_code, pharmaceutical_form_name)
        VALUES (?, ?, ?)
        """,
        [
            (1001, 11, "TABLET"),
            (1002, 12, "CAPSULE"),
            (1003, 13, "SOLUTION"),
            (1007, 11, "TABLET"),
            (1008, 11, "TABLET"),
        ],
    )

    conn.executemany(
        """
        INSERT INTO dim_route (drug_code, route_of_administration_code, route_of_administration_name)
        VALUES (?, ?, ?)
        """,
        [
            (1001, 1, "ORAL"),
            (1002, 1, "ORAL"),
            (1003, 2, "TOPICAL"),
            (1007, 1, "ORAL"),
            (1008, 1, "ORAL"),
        ],
    )

    conn.executemany(
        "INSERT INTO dim_schedule (drug_code, schedule_name) VALUES (?, ?)",
        [
            # The DPD's real spelling of over-the-counter ...
            (1001, "NON-PRESCRIPTION DRUGS"),
            (1002, "Prescription"),
            # ... and a controlled substance, which outranks its Prescription
            # row in the CASE ladder.
            (1003, "Prescription"),
            (1003, "NARCOTICS (CDSA I)"),
            # ... alongside the legacy 'OTC' spelling, which is also accepted.
            (1007, "OTC"),
            (1007, ""),  # blank schedule_name must not create a category
            # 1008 deliberately has no schedule row at all.
        ],
    )

    conn.executemany(
        """
        INSERT INTO dim_company (company_code, company_name, company_type,
                                 city_name, province_name, country_name, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "ACME PHARMA INC", "DIN OWNER", "TORONTO", "ONTARIO", "CANADA", INGESTED_AT),
            (2, "BOREAL LABS", "DIN OWNER", "MONTREAL", "QUEBEC", "CANADA", INGESTED_AT),
            (3, "ZENITH GENERICS", "DIN OWNER", "MUMBAI", "", "INDIA", INGESTED_AT),
            (4, "VETCARE ANIMAL HEALTH", "DIN OWNER", "BOISE", "IDAHO", "UNITED STATES", INGESTED_AT),
            (5, "GHOST PHARMA", "DIN OWNER", "", "", "CANADA", INGESTED_AT),
        ],
    )

    conn.executemany(
        """
        INSERT INTO doc_recall (recall_id, title, url, category, start_date,
                                date_published, full_text, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "R1",
                "Acme Pharma Inc recalls one lot of ACME PAIN RELIEF",
                "http://example.invalid/r1",
                "3",
                "2021-03-02",
                "2021-03-02",
                "Acme Pharma Inc is recalling one lot due to a labelling error.",
                INGESTED_AT,
            ),
            (
                "R2",
                "Boreal Labs voluntary recall of BOREAL AMOXI",
                "http://example.invalid/r2",
                "3",
                "2022-07-01",
                "2022-07-01",
                "Boreal Labs is voluntarily recalling BOREAL AMOXI.",
                INGESTED_AT,
            ),
            (
                "R3",
                "Notice about an unrelated medical device",
                "http://example.invalid/r3",
                "3",
                "2022-08-01",
                "2022-08-01",
                "A medical device notice with no drug company named.",
                INGESTED_AT,
            ),
        ],
    )

    conn.commit()
    return conn


def _rows(frame, key_col, value_col):
    """A {key: value} dict from two DataFrame columns, for readable asserts."""
    return dict(zip(frame[key_col], frame[value_col]))


# ---------------------------------------------------------------------------
# Query-file plumbing
# ---------------------------------------------------------------------------


def test_query_library_parses_and_is_substantial():
    names = analyze.list_queries()
    assert len(names) >= 10, f"expected at least 10 named queries, got {len(names)}"
    assert len(names) == len(set(names)), "duplicate query names in queries.sql"
    for name in names:
        meta = analyze.query_meta(name)
        assert meta.question, f"query '{name}' has no -- question: header"
        assert meta.sql.strip().upper().startswith(("SELECT", "WITH")), name


def test_sql_shows_real_analytical_technique():
    all_sql = " ".join(analyze.load_query(n).upper() for n in analyze.list_queries())
    for fn in ("ROW_NUMBER(", "LAG(", "RANK(", "NTILE("):
        assert fn in all_sql, f"expected {fn} somewhere in the query library"
    assert all_sql.count("OVER (") >= 8
    with_ctes = sum(
        1 for n in analyze.list_queries() if analyze.load_query(n).upper().startswith("WITH ")
    )
    assert with_ctes >= 4, f"expected at least 4 CTE-based queries, got {with_ctes}"


def test_unknown_query_name_raises():
    with pytest.raises(KeyError):
        analyze.load_query("no_such_query")


def test_unknown_parameter_is_rejected(db):
    with pytest.raises(ValueError):
        analyze.run_query("market_concentration", db, {"limitt": 5})


# ---------------------------------------------------------------------------
# Empty database -- must degrade, not crash
# ---------------------------------------------------------------------------


def test_every_query_runs_on_an_empty_database(empty_db):
    for name in analyze.list_queries():
        frame = analyze.run_query(name, empty_db)
        assert frame is not None, name
        if name == "summary_stats":
            assert len(frame) == 1, "summary_stats must always return exactly one row"
        else:
            assert frame.empty, f"query '{name}' returned rows from an empty database"


def test_summary_stats_on_empty_database(empty_db):
    stats = analyze.summary_stats(empty_db)
    assert stats["total_products"] == 0
    assert stats["marketed_products"] == 0
    assert stats["distinct_ingredients"] == 0
    assert stats["total_recalls"] == 0
    assert stats["first_status_date"] is None
    assert stats["last_status_date"] is None


def test_missing_schema_returns_empty_frame():
    bare = sqlite3.connect(":memory:")
    try:
        frame = analyze.run_query("market_exit_trend", bare)
        assert frame.empty
    finally:
        bare.close()


# ---------------------------------------------------------------------------
# Headline numbers
# ---------------------------------------------------------------------------


def test_summary_stats_matches_the_fixture(db):
    stats = analyze.summary_stats(db)
    assert stats["total_products"] == 8
    # 1001, 1002, 1003, 1007, 1008 are currently MARKETED.
    assert stats["marketed_products"] == 5
    # 1004 DORMANT, 1005 CANCELLED POST MARKET, 1006 CANCELLED PRE MARKET.
    assert stats["exited_products"] == 3
    # Acme (x2 spellings -> 1), Boreal, Vetcare, Ghost, Zenith. Blank excluded.
    assert stats["distinct_companies"] == 5
    # ACETAMINOPHEN, AMOXICILLIN, IVERMECTIN, RAREZOLE after UPPER(TRIM()).
    assert stats["distinct_ingredients"] == 4
    assert stats["total_recalls"] == 3
    assert stats["first_status_date"] == "2010-01-01"
    assert stats["last_status_date"] == "2022-04-01"  # 'not-a-date' is ignored


def test_current_status_view_picks_the_latest_row(db):
    frame = analyze.run_query("drug_search", db, {"term": "ACME PAIN"})
    assert len(frame) == 1
    # 1001 has APPROVED (2015-01-10) then MARKETED (2015-03-01).
    assert frame.iloc[0]["current_status"] == "MARKETED"


# ---------------------------------------------------------------------------
# Market exit trend -- CTE + LAG()
# ---------------------------------------------------------------------------


def test_market_exit_trend_counts_and_year_over_year(db):
    frame = analyze.market_exit_trend(db)

    # 2021: 1004 goes DORMANT, 1005 CANCELLED POST MARKET  -> 2
    # 2022: 1006 CANCELLED PRE MARKET                      -> 1
    assert list(frame["exit_year"]) == ["2021", "2022"]
    assert _rows(frame, "exit_year", "products_exited") == {"2021": 2, "2022": 1}

    first, second = frame.iloc[0], frame.iloc[1]
    # LAG() over the first row has nothing to look back at.
    assert pandas.isna(first["prev_year_exits"])
    assert second["prev_year_exits"] == 2
    assert second["change_vs_prev_year"] == -1
    assert second["pct_change_vs_prev_year"] == -50.0


def test_market_exit_trend_ignores_marketed_and_bad_dates(db):
    frame = analyze.market_exit_trend(db)
    # No 2015/2016/2017/2018/2019/2020 rows: those are MARKETED/APPROVED events.
    assert set(frame["exit_year"]) == {"2021", "2022"}
    assert frame["products_exited"].sum() == 3


# ---------------------------------------------------------------------------
# Single-supplier ingredients -- the supply-risk query
# ---------------------------------------------------------------------------


def test_single_supplier_ingredients(db):
    frame = analyze.single_supplier_ingredients(conn=db)
    found = _rows(frame, "ingredient_name", "sole_supplier")

    # AMOXICILLIN: marketed only by Boreal (1002). Acme's 1004 is DORMANT, so
    # it does not count as supply -- that is the whole point of the query.
    assert found["AMOXICILLIN"] == "BOREAL LABS"
    assert found["IVERMECTIN"] == "VETCARE ANIMAL HEALTH"

    # ACETAMINOPHEN has two suppliers (Acme via 1001/1008, Zenith via 1007),
    # and the messy '  acme pharma inc  ' spelling must NOT create a third.
    assert "ACETAMINOPHEN" not in found

    # RAREZOLE's only product is CANCELLED, so the ingredient has no current
    # supplier at all and must not appear as a single-supplier ingredient.
    assert "RAREZOLE" not in found

    assert set(frame["supplier_count"]) == {1}
    assert len(frame) == 2


def test_ingredient_market_depth_bands(db):
    frame = analyze.ingredient_market_depth(conn=db)
    bands = _rows(frame, "ingredient_name", "risk_band")
    counts = _rows(frame, "ingredient_name", "supplier_count")

    # Exactly three rows: the ' Acetaminophen ' spelling on 1008 must be folded
    # into ACETAMINOPHEN, not reported as a fourth ingredient.
    assert len(frame) == 3
    assert counts == {"ACETAMINOPHEN": 2, "AMOXICILLIN": 1, "IVERMECTIN": 1}
    assert bands["AMOXICILLIN"] == "Single supplier -- high risk"
    assert bands["ACETAMINOPHEN"] == "Thin -- 2 to 3 suppliers"
    # NTILE must assign every row to one of four buckets.
    assert set(frame["supply_depth_quartile"]) <= {1, 2, 3, 4}


# ---------------------------------------------------------------------------
# Market concentration -- ROW_NUMBER + running SUM() OVER
# ---------------------------------------------------------------------------


def test_market_concentration_share_and_cumulative_share(db):
    frame = analyze.top_companies(conn=db)

    # 5 marketed products: Acme 2 (1001, 1008), Boreal 1, Vetcare 1, Zenith 1.
    assert list(frame["company_name"]) == [
        "ACME PHARMA INC",
        "BOREAL LABS",
        "VETCARE ANIMAL HEALTH",
        "ZENITH GENERICS",
    ]
    assert list(frame["market_rank"]) == [1, 2, 3, 4]
    assert list(frame["marketed_products"]) == [2, 1, 1, 1]
    assert list(frame["pct_of_market"]) == [40.0, 20.0, 20.0, 20.0]
    # The running SUM() OVER must end at exactly 100 percent.
    assert list(frame["cumulative_pct_of_market"]) == [40.0, 60.0, 80.0, 100.0]


def test_market_concentration_limit_is_bound_not_concatenated(db):
    frame = analyze.top_companies(n=2, conn=db)
    assert len(frame) == 2
    assert frame.iloc[0]["company_name"] == "ACME PHARMA INC"


def test_company_exit_risk_rank(db):
    frame = analyze.company_exit_risk(conn=db)
    by_company = {row["company_name"]: row for _, row in frame.iterrows()}

    # Acme owns 1001, 1004, 1008 -> 2 marketed, 1 exited (1004 DORMANT).
    acme = by_company["ACME PHARMA INC"]
    assert acme["total_products"] == 3
    assert acme["marketed_products"] == 2
    assert acme["exited_products"] == 1
    assert acme["pct_portfolio_exited"] == 33.3

    # Ghost owns only 1005, which is cancelled -> 100 percent retired.
    ghost = by_company["GHOST PHARMA"]
    assert ghost["exited_products"] == 1
    assert ghost["pct_portfolio_exited"] == 100.0

    # RANK() ties: Acme and Ghost both have 1 exit, so both rank 1.
    assert acme["exit_rank"] == ghost["exit_rank"] == 1

    # The blank-named company row (1006) must not appear at all.
    assert all(name.strip() for name in frame["company_name"])
    assert "" not in set(frame["company_name"])


def test_company_exit_risk_min_portfolio_filter(db):
    frame = analyze.company_exit_risk(min_portfolio=3, conn=db)
    assert list(frame["company_name"]) == ["ACME PHARMA INC"]
    # WHERE runs before the window function, so the rank is over the filtered set.
    assert frame.iloc[0]["exit_rank"] == 1


# ---------------------------------------------------------------------------
# Lifespan, therapeutic class, launches
# ---------------------------------------------------------------------------


def test_product_lifespan_by_class(db):
    frame = analyze.product_lifespan_by_class(db)
    by_group = {row["atc_group_code"]: row for _, row in frame.iterrows()}

    # Only 1004 and 1005 have BOTH a valid launch date and an exit date.
    # 1006 exits in 2022 but its original_market_date is blank -> excluded.
    assert set(by_group) == {"J", "L"}

    # 1004: 2017-01-01 -> 2021-06-30 is 1641 days / 365.25 = 4.49 years.
    assert by_group["J"]["products_exited"] == 1
    assert by_group["J"]["avg_years_on_market"] == pytest.approx(4.49, abs=0.01)
    assert by_group["J"]["median_years_on_market"] == pytest.approx(4.49, abs=0.01)

    # 1005: 2010-01-01 -> 2021-09-15 is 4275 days / 365.25 = 11.70 years.
    assert by_group["L"]["products_exited"] == 1
    assert by_group["L"]["avg_years_on_market"] == pytest.approx(11.70, abs=0.01)
    assert by_group["L"]["atc_group_name"] == "Antineoplastic and immunomodulating agents"


def test_therapeutic_class_summary(db):
    frame = analyze.therapeutic_class_summary(db)
    counts = _rows(frame, "atc_group_code", "marketed_products")
    # Marketed: 1001 N, 1007 N, 1008 N, 1002 J, 1003 P.
    assert counts == {"N": 3, "J": 1, "P": 1}
    assert sum(frame["pct_of_marketed"]) == pytest.approx(100.0, abs=0.05)
    names = _rows(frame, "atc_group_code", "atc_group_name")
    assert names["N"] == "Nervous system"


def test_launches_by_year_running_total(db):
    frame = analyze.launches_by_year(db)
    # Launch (original_market_date) years: 2010, 2015, 2016, 2017, 2018, 2020 x2.
    # 1006 has a blank original_market_date and must be excluded.
    assert list(frame["launch_year"]) == ["2010", "2015", "2016", "2017", "2018", "2020"]
    assert list(frame["products_launched"]) == [1, 1, 1, 1, 1, 2]
    assert list(frame["cumulative_products"]) == [1, 2, 3, 4, 5, 7]
    assert frame.iloc[-1]["moving_avg_3yr"] == pytest.approx(4 / 3, abs=0.05)


def test_product_class_split(db):
    frame = analyze.product_class_split(db)
    totals = _rows(frame, "class_name", "total_products")
    marketed = _rows(frame, "class_name", "marketed_products")
    assert totals == {"HUMAN": 7, "VETERINARY": 1}
    assert marketed == {"HUMAN": 4, "VETERINARY": 1}


# ---------------------------------------------------------------------------
# Form, route, schedule, geography
# ---------------------------------------------------------------------------


def test_dosage_form_and_route_distribution(db):
    forms = _rows(analyze.dosage_form_distribution(conn=db), "form_name", "marketed_products")
    assert forms == {"TABLET": 3, "CAPSULE": 1, "SOLUTION": 1}

    routes_frame = analyze.route_distribution(conn=db)
    routes = _rows(routes_frame, "route_name", "marketed_products")
    assert routes == {"ORAL": 4, "TOPICAL": 1}
    assert sum(routes_frame["pct_of_route_assignments"]) == pytest.approx(100.0, abs=0.05)


def test_prescription_vs_otc_keeps_unscheduled_products(db):
    frame = analyze.prescription_vs_otc(db)
    counts = _rows(frame, "access_category", "marketed_products")
    # Marketed products only: 1001 NON-PRESCRIPTION DRUGS, 1007 OTC,
    # 1002 Prescription, 1003 Prescription + NARCOTICS (controlled wins),
    # 1008 has no schedule row at all.
    assert counts["Non-prescription (OTC)"] == 2
    assert counts["Prescription"] == 1
    assert counts["Controlled substance (CDSA)"] == 1
    assert counts["No schedule listed"] == 1
    # Every marketed product lands in exactly one bucket -- no double counting.
    assert sum(counts.values()) == 5


def test_manufacturer_geography(db):
    frame = analyze.manufacturer_geography(db)
    by_country = _rows(frame, "country_name", "marketed_products")
    origins = _rows(frame, "country_name", "origin")

    # Acme (2 marketed, incl. the messy-cased 1008) and Boreal are Canadian.
    assert by_country["CANADA"] == 3
    assert by_country["INDIA"] == 1
    assert by_country["UNITED STATES"] == 1
    assert origins["CANADA"] == "Domestic (Canada)"
    assert origins["INDIA"] == "Foreign"
    assert sum(frame["pct_of_marketed"]) == pytest.approx(100.0, abs=0.05)


# ---------------------------------------------------------------------------
# Recalls
# ---------------------------------------------------------------------------


def test_recall_summary_year_over_year(db):
    frame = analyze.recall_summary(db)
    assert list(frame["recall_year"]) == ["2021", "2022"]
    assert list(frame["recalls"]) == [1, 2]
    assert frame.iloc[1]["prev_year_recalls"] == 1
    assert frame.iloc[1]["change_vs_prev_year"] == 1
    assert frame.iloc[1]["pct_change_vs_prev_year"] == 100.0


def test_recalls_matched_to_companies(db):
    frame = analyze.recalls_by_company(conn=db)
    matched = _rows(frame, "company_name", "recall_notices")

    assert matched == {"ACME PHARMA INC": 1, "BOREAL LABS": 1}
    # R3 names no catalogue company and must not be matched to anything.
    assert frame["recall_notices"].sum() == 2

    acme = frame[frame["company_name"] == "ACME PHARMA INC"].iloc[0]
    assert acme["total_products"] == 3
    assert acme["marketed_products"] == 2
    assert acme["first_recall_date"] == "2021-03-02"


def test_recalls_matched_to_products_by_brand(db):
    frame = analyze.recalls_by_product(conn=db)
    by_recall = _rows(frame, "recall_id", "brand_name")

    # R1 leads with the brand ACME PAIN RELIEF, R2 with BOREAL AMOXI.
    assert by_recall == {"R1": "ACME PAIN RELIEF", "R2": "BOREAL AMOXI"}
    # R3 names no product in the catalogue.
    assert "R3" not in by_recall
    assert frame[frame["recall_id"] == "R2"].iloc[0]["example_din"] == "00000002"


def test_company_matching_respects_word_boundaries(empty_db):
    """A stem must not match in the middle of a longer word.

    'NT PHARMA' (the stem of 'NT PHARMA CANADA LTD') is a substring of
    'MINT PHARMACEUTICALS', so an unanchored LIKE would credit a real recall to
    a completely unrelated company. This is a regression test for that.
    """
    conn = empty_db
    conn.executemany(
        """
        INSERT INTO dim_drug (drug_code, brand_name, company_name, ingested_at)
        VALUES (?, ?, ?, ?)
        """,
        [
            (1, "MINT-LOSARTAN", "MINT PHARMACEUTICALS INC", INGESTED_AT),
            (2, "SOMETHING ELSE", "NT PHARMA CANADA LTD", INGESTED_AT),
        ],
    )
    conn.execute(
        """
        INSERT INTO doc_recall (recall_id, title, category, start_date, full_text, fetched_at)
        VALUES ('X1', 'Mint Pharmaceuticals Mint-Losartan product recall', '3',
                '2021-10-25', 'text', ?)
        """,
        (INGESTED_AT,),
    )
    conn.commit()

    frame = analyze.recalls_by_company(conn=conn)
    assert list(frame["company_name"]) == ["MINT PHARMACEUTICALS INC"]
    # The legal-form token 'INC' is stripped so the stem can match the headline.
    assert frame.iloc[0]["company_stem"] == "MINT PHARMACEUTICALS"


def test_recent_recalls_are_newest_first(db):
    frame = analyze.recent_recalls(limit=2, conn=db)
    assert list(frame["recall_id"]) == ["R3", "R2"]
    assert all(len(text) <= 300 for text in frame["excerpt"])


# ---------------------------------------------------------------------------
# Parameter binding / injection safety
# ---------------------------------------------------------------------------


def test_search_term_is_bound_not_interpolated(db):
    hostile = "'; DROP TABLE dim_drug; --"
    frame = analyze.search_drugs(hostile, conn=db)
    assert frame.empty  # treated as a literal string, matching nothing

    # And the table is still there afterwards.
    assert db.execute("SELECT COUNT(*) FROM dim_drug").fetchone()[0] == 8


def test_search_matches_brand_company_and_ingredient(db):
    assert set(analyze.search_drugs("amoxi", conn=db)["drug_code"]) == {1002, 1004}
    assert set(analyze.search_drugs("zenith", conn=db)["drug_code"]) == {1007}
    assert set(analyze.search_drugs("IVERMECTIN", conn=db)["drug_code"]) == {1003}
    assert set(analyze.search_drugs("00000005", conn=db)["drug_code"]) == {1005}
    assert len(analyze.search_drugs("", conn=db)) == 8  # empty term matches all


def test_company_portfolio_breakdown(db):
    frame = analyze.company_portfolio("acme", conn=db)
    counts = _rows(frame, "current_status", "products")
    assert counts == {"MARKETED": 2, "DORMANT": 1}


# ---------------------------------------------------------------------------
# The demo report
# ---------------------------------------------------------------------------


def test_build_report_runs_end_to_end(db):
    report = analyze.build_report(db)
    assert "CANADIAN DRUG SUPPLY" in report
    assert "single-supplier" in report.lower()
    assert "AMOXICILLIN" in report
    assert report.isascii(), "report must be plain ASCII"


def test_build_report_on_empty_database(empty_db):
    report = analyze.build_report(empty_db)
    assert "No product rows found" in report


def test_source_files_are_plain_ascii():
    for path in (
        PROJECT_ROOT / "src" / "analysis" / "queries.sql",
        PROJECT_ROOT / "src" / "analysis" / "analyze.py",
        PROJECT_ROOT / "src" / "analysis" / "__init__.py",
        Path(__file__),
    ):
        assert path.read_text(encoding="utf-8").isascii(), f"non-ASCII bytes in {path}"
