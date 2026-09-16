-- Canadian Drug Supply & Safety Analyzer -- SQLite schema
--
-- Design notes (these matter in an interview, read docs/ARCHITECTURE.md):
--
-- This is a star-ish schema. dim_drug is the hub; every DPD child table joins
-- back to it on drug_code, which is Health Canada's internal product key.
-- drug_code -- NOT the DIN -- is the join key, because a single DIN can map to
-- more than one drug_code over a product's lifetime.
--
-- fact_status is the only true fact table: it has a date grain (history_date)
-- and is what makes trend analysis possible. Everything else is descriptive.
--
-- doc_recall and rag_chunk are the document side. They are deliberately kept
-- in the same database as the analytics tables so the RAG layer can filter
-- retrieval by structured fields (company, date) before doing vector search.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Ingestion bookkeeping
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ingest_run (
    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source        TEXT    NOT NULL,          -- 'dpd' | 'recalls'
    endpoint      TEXT    NOT NULL,
    started_at    TEXT    NOT NULL,          -- ISO8601 UTC
    finished_at   TEXT,
    rows_ingested INTEGER DEFAULT 0,
    status        TEXT    NOT NULL DEFAULT 'running',  -- running|success|failed
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS ix_ingest_run_source ON ingest_run(source, started_at);

-- ---------------------------------------------------------------------------
-- Dimensions -- Health Canada Drug Product Database
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS dim_drug (
    drug_code                  INTEGER PRIMARY KEY,
    drug_identification_number TEXT,
    brand_name                 TEXT,
    class_name                 TEXT,
    company_name               TEXT,
    descriptor                 TEXT,
    number_of_ais              INTEGER,
    ai_group_no                TEXT,
    last_update_date           TEXT,
    ingested_at                TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_drug_din     ON dim_drug(drug_identification_number);
CREATE INDEX IF NOT EXISTS ix_drug_company ON dim_drug(company_name);
CREATE INDEX IF NOT EXISTS ix_drug_class   ON dim_drug(class_name);

CREATE TABLE IF NOT EXISTS dim_company (
    company_code    INTEGER PRIMARY KEY,
    company_name    TEXT,
    company_type    TEXT,
    street_name     TEXT,
    city_name       TEXT,
    province_name   TEXT,
    country_name    TEXT,
    postal_code     TEXT,
    post_office_box TEXT,
    suite_number    TEXT,
    ingested_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_company_name    ON dim_company(company_name);
CREATE INDEX IF NOT EXISTS ix_company_country ON dim_company(country_name);

CREATE TABLE IF NOT EXISTS dim_active_ingredient (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code       INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    ingredient_name TEXT,
    strength        TEXT,
    strength_unit   TEXT,
    dosage_value    TEXT,
    dosage_unit     TEXT,
    UNIQUE (drug_code, ingredient_name, strength, strength_unit)
);

CREATE INDEX IF NOT EXISTS ix_ai_drug ON dim_active_ingredient(drug_code);
CREATE INDEX IF NOT EXISTS ix_ai_name ON dim_active_ingredient(ingredient_name);

CREATE TABLE IF NOT EXISTS dim_form (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code               INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    pharmaceutical_form_code INTEGER,
    pharmaceutical_form_name TEXT,
    UNIQUE (drug_code, pharmaceutical_form_code)
);

CREATE INDEX IF NOT EXISTS ix_form_drug ON dim_form(drug_code);

CREATE TABLE IF NOT EXISTS dim_route (
    id                            INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code                     INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    route_of_administration_code  INTEGER,
    route_of_administration_name  TEXT,
    UNIQUE (drug_code, route_of_administration_code)
);

CREATE INDEX IF NOT EXISTS ix_route_drug ON dim_route(drug_code);

CREATE TABLE IF NOT EXISTS dim_schedule (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code     INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    schedule_name TEXT,
    UNIQUE (drug_code, schedule_name)
);

CREATE INDEX IF NOT EXISTS ix_schedule_drug ON dim_schedule(drug_code);

CREATE TABLE IF NOT EXISTS dim_therapeutic_class (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code     INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    tc_atc_number TEXT,
    tc_atc        TEXT,
    UNIQUE (drug_code, tc_atc_number)
);

CREATE INDEX IF NOT EXISTS ix_tc_drug ON dim_therapeutic_class(drug_code);
CREATE INDEX IF NOT EXISTS ix_tc_atc  ON dim_therapeutic_class(tc_atc_number);

CREATE TABLE IF NOT EXISTS dim_packaging (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code           INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    upc                 TEXT,
    package_size        TEXT,
    package_size_unit   TEXT,
    package_type        TEXT,
    product_information TEXT
);

CREATE INDEX IF NOT EXISTS ix_pack_drug ON dim_packaging(drug_code);

-- ---------------------------------------------------------------------------
-- Fact -- product market status over time
-- ---------------------------------------------------------------------------
-- This is the supply signal. A product moving to DORMANT or CANCELLED is a
-- product leaving the Canadian market. original_market_date vs history_date
-- gives product lifespan.

CREATE TABLE IF NOT EXISTS fact_status (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_code            INTEGER NOT NULL REFERENCES dim_drug(drug_code) ON DELETE CASCADE,
    status               TEXT,
    history_date         TEXT,
    original_market_date TEXT,
    expiration_date      TEXT,
    external_status_code INTEGER,
    lot_number           TEXT,
    UNIQUE (drug_code, status, history_date)
);

CREATE INDEX IF NOT EXISTS ix_status_drug   ON fact_status(drug_code);
CREATE INDEX IF NOT EXISTS ix_status_status ON fact_status(status);
CREATE INDEX IF NOT EXISTS ix_status_date   ON fact_status(history_date);

-- ---------------------------------------------------------------------------
-- Documents -- health product recalls and advisories (RAG corpus)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS doc_recall (
    recall_id      TEXT PRIMARY KEY,
    title          TEXT NOT NULL,
    url            TEXT,
    category       TEXT,            -- '3' = health products
    start_date     TEXT,
    date_published TEXT,
    full_text      TEXT NOT NULL,   -- panels flattened, HTML stripped
    fetched_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_recall_date ON doc_recall(start_date);

-- Chunked text with its embedding. Embeddings are stored as a float32 numpy
-- buffer; embedding_dim lets the loader reshape without guessing.
CREATE TABLE IF NOT EXISTS rag_chunk (
    chunk_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    recall_id     TEXT NOT NULL REFERENCES doc_recall(recall_id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    text          TEXT NOT NULL,
    embedding     BLOB,
    embedding_dim INTEGER,
    backend       TEXT,             -- 'sentence-transformers' | 'tfidf'
    UNIQUE (recall_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS ix_chunk_recall ON rag_chunk(recall_id);

-- ---------------------------------------------------------------------------
-- Convenience view -- latest status per drug
-- ---------------------------------------------------------------------------
-- A product has many status rows. Analysts almost always want the most recent
-- one. Doing this once as a view keeps the window function out of every query.

CREATE VIEW IF NOT EXISTS v_current_status AS
SELECT drug_code, status, history_date, original_market_date, expiration_date
FROM (
    SELECT
        drug_code,
        status,
        history_date,
        original_market_date,
        expiration_date,
        ROW_NUMBER() OVER (
            PARTITION BY drug_code
            ORDER BY COALESCE(history_date, '0000-00-00') DESC, id DESC
        ) AS rn
    FROM fact_status
)
WHERE rn = 1;
