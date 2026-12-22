# Canadian Drug Supply & Safety Analyzer

An end-to-end analytics project on Canadian open health data: a scheduled ETL
pipeline into a SQLite warehouse, analytical SQL over a star schema, supply-risk
indicators, and a retrieval-augmented question-answering layer over Health
Canada recall notices -- presented through a Streamlit dashboard.

Everything runs from public Government of Canada APIs. **No API key and no
account are required** to ingest the data or run the dashboard.

```
537,831 rows ingested in 23 seconds  |  58,253 drug products  |  112 tests passing
```

---

## Why this project exists

Drug shortages are a recurring problem in Canada, and supply concentration is a
contributing factor: when only one company markets a given active ingredient,
that ingredient is one manufacturing problem away from a national shortage.

This project makes that measurable. It ingests every drug product authorised in
Canada, models it relationally, and computes which ingredients have exactly one
supplier -- a deterministic, explainable leading indicator rather than a black
box prediction.

---

## What it does

| Stage | What happens |
|---|---|
| **Ingest** | Nine Health Canada Drug Product Database endpoints plus the health product recalls feed, with retry, exponential backoff and a courtesy delay |
| **Load** | Upserts into SQLite. Idempotent -- re-running never duplicates rows. Every run is recorded in an `ingest_run` audit table |
| **Model** | Star-ish schema: `dim_drug` hub, `fact_status` fact table with a date grain, seven dimension tables, plus a `v_current_status` view |
| **Analyze** | 21 named SQL queries using CTEs and window functions (`ROW_NUMBER`, `LAG`, `RANK`, `NTILE`, `SUM OVER`) |
| **Retrieve** | Recall notices chunked, embedded, and stored as vectors; cosine similarity search implemented directly in numpy |
| **Answer** | Retrieved passages sent to Claude with an instruction to answer only from them. Degrades to passage-only retrieval with no API key |
| **Present** | Streamlit dashboard with four tabs, including a SQL explorer showing the query behind every result |

---

## Data sources

| Source | Auth | What it provides |
|---|---|---|
| [Health Canada Drug Product Database](https://health-products.canada.ca/api/documentation/dpd-documentation-en.html) | None | Every authorised drug product: brand, company, active ingredients, dosage form, route, schedule, ATC class, packaging, market status |
| [Health product recalls and advisories](https://healthycanadians.gc.ca/recall-alert-rappel-avis/) | None | Recall and safety advisory notices as full-text documents |

Drug Shortages Canada was evaluated and **deliberately rejected**: its API
requires a registered account and the site blocks automated access. A project
that cannot be run without credentials is a project nobody runs.

---

## Quick start

```bash
git clone <this repo>
cd drug-supply-analyzer
pip install -r requirements.txt

python scripts/refresh.py          # ingest everything (~25 seconds)
streamlit run src/app/streamlit_app.py
```

Optional, for generated answers rather than retrieved passages only:

```bash
set ANTHROPIC_API_KEY=sk-ant-...   # Windows
export ANTHROPIC_API_KEY=sk-ant-.. # macOS / Linux
```

Optional, for better embeddings than the TF-IDF default (pulls in PyTorch,
roughly 2 GB):

```bash
pip install sentence-transformers
```

### Other entry points

```bash
python scripts/refresh.py --recalls-only --max-rows 50   # fast partial refresh
python -m src.analysis.analyze                            # text report to stdout
python -m src.analysis.analyze --list                     # list all named queries
python -m src.analysis.analyze --query single_supplier_ingredients
python -m pytest tests/ -q                                # 112 tests, no network
```

---

## Scheduling

`scripts/refresh.py` is the scheduled entry point. Scheduling is deliberately
left to the operating system rather than pulling in Airflow -- for one pipeline
on one machine, a scheduler dependency would be weight without benefit.

Windows Task Scheduler:

```
python H:\go\drug-supply-analyzer\scripts\refresh.py
```

cron, daily at 03:00:

```
0 3 * * * cd /path/to/drug-supply-analyzer && python scripts/refresh.py
```

Because every load is an upsert on a natural key, a scheduled refresh is safe
to re-run and safe to retry after a failure.

---

## Selected analysis

**Single-supplier active ingredients** -- the supply-risk signal. Ingredients
where exactly one company markets a product. Note `COUNT(DISTINCT company)`
rather than `COUNT(*)`: one company can market several products containing the
same ingredient, and counting products would hide the risk.

**Market concentration** -- company share of marketed products with a
cumulative Pareto share, using a window function.

**Market exit trend** -- products moving to a cancelled or dormant status per
year, with year-over-year change via `LAG()`.

**Product lifespan by therapeutic class** -- time from
`original_market_date` to exit, grouped by ATC anatomical main group.

All 21 queries live in [`src/analysis/queries.sql`](src/analysis/queries.sql),
each with the business question it answers written above it.

---

## Project layout

```
config.py                 all tunable settings in one file
requirements.txt
scripts/refresh.py        scheduled entry point
src/
  ingest/                 HTTP client with retry, API clients, pipeline
  db/schema.sql           the data model, heavily commented
  db/loader.py            idempotent upserts, transactional batches
  analysis/queries.sql    21 named analytical queries
  analysis/analyze.py     query runner and DataFrame helpers
  rag/                    chunking, embeddings, vector store, retrieval, QA
  app/streamlit_app.py    dashboard
tests/                    112 tests, no network calls
docs/
  ARCHITECTURE.md         design decisions and the reasoning behind them
```

---

## Design notes

- **`drug_code` is the join key, not the DIN.** One DIN can map to multiple
  `drug_code` values over a product's lifetime, so joining on DIN silently fans
  out rows.
- **SQLite, not Postgres.** Single file, no server, no credentials, and real
  SQL including window functions and views. The limits are genuine -- weak
  concurrent writes, no user management -- so it would be the wrong choice for
  a multi-user service. Plain `sqlite3` and standard SQL keep the Postgres
  migration path open.
- **Cosine similarity is hand-written in numpy**, not imported. At a few
  thousand chunks a brute-force scan takes milliseconds; FAISS or pgvector earn
  their complexity at a scale this project does not have.
- **The RAG layer works without an API key.** With no key it still retrieves
  and shows source passages -- retrieval carries the information; generation
  only rewrites it. That degradation is deliberate.

---

## Daily change tracking

A small job answers "what changed in the drug list since yesterday?". It runs
once a day on a server (`scripts/run_daily.sh`, started by cron).

1. **Snapshot.** It downloads the status feed (one row per product, about
   58,600 rows) and keeps three columns: `drug_code`, `status`, `history_date`.
   The file is a gzipped CSV in `data/snapshots/`, about 270 KB, and stays on
   the server. It is not committed. The last 7 are kept.
2. **Compare.** It matches today's snapshot with the previous one by drug code.
   A code only in the new one is `added`, only in the old one is `removed`, and
   a code in both with a different status is `status_changed`. A change of date
   alone is ignored.
3. **Record.** Changes are appended to `changes/changes.csv` with the day they
   were detected. A day with no changes writes nothing, so nothing is committed.

To see the changes per day, by kind and status:

```
python scripts/changes_report.py
```

The query is `CHANGES_PER_DAY_BY_STATUS` in `src/changes/report.py`. It loads
`changes/changes.csv` into an in-memory SQLite table and groups by day, kind of
change and status. For a removed product the status is the one it had before it
disappeared.

Safety checks, so a bad download cannot produce a false report:

- an empty feed, a missing file or a cut-short file stops the run with an error
- if the new snapshot has more than 5 percent fewer products than the old one,
  the run stops instead of reporting thousands of removals (the 5 percent limit
  is a first guess, `MAX_DROP` in `src/changes/compare.py`)
- a snapshot that fails these checks is deleted, so it never becomes tomorrow's
  baseline
- running twice on the same day replaces that day's rows, with no duplicates

What it showed in its first days: on 19 December it recorded 13 changes (6
products added as Approved and 7 moved from Approved to Marketed), and 0 on 20
and 21 December. Three days is too few to say how often the feed changes.

Run it by hand:

```
python scripts/daily_changes.py            # snapshot, compare, record
python scripts/compare.py OLD.csv.gz NEW.csv.gz   # compare two snapshots
```

## What this project does not do

- No authentication or multi-user support -- it is a single-user analytical tool
- No real-time ingestion; data refreshes on a schedule
- No trained model predicting shortages -- the supply-risk indicators are
  deterministic SQL, chosen because a rules-based indicator can be explained to
  a pharmacist and a model cannot
- Not deployed publicly; it runs locally

---

## Licence and data attribution

Code: MIT. Data is provided by Health Canada under the
[Open Government Licence - Canada](https://open.canada.ca/en/open-government-licence-canada).
This project is not affiliated with or endorsed by Health Canada.
