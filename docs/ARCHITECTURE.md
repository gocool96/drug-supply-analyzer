# Architecture -- Canadian Drug Supply & Safety Analyzer

Read this before the interview prep. It explains what the system does and,
more importantly, WHY each decision was made. In an interview, the "why" is
what separates someone who built a thing from someone who copied a tutorial.

---

## 1. What the project does, in one paragraph

It pulls two public Government of Canada datasets -- the Health Canada Drug
Product Database and the health product recall notices -- into a local SQLite
warehouse on a repeatable schedule. It models them relationally so they can be
queried with real analytical SQL, computes supply-risk indicators (which drugs
are leaving the market, which active ingredients have only one supplier), and
puts a retrieval-augmented question-answering layer over the recall notices so
you can ask plain-English questions and get answers grounded in the actual
source documents. A Streamlit dashboard presents all of it.

## 2. Why this problem

Two honest reasons, and you should give both:

1. **It mirrors real work already done.** At Accord Healthcare the job was
   drug utilization data, medication error analysis, and demand tracking that
   fed inventory planning. That work used private healthcare data that cannot
   be published. This project reproduces the same *shape* of problem on open
   Canadian data, so the work becomes something that can actually be shown.
2. **The supply-risk question is genuinely interesting.** Drug shortages are a
   real and recurring problem in Canada. The single-supplier query in this
   project is a legitimate leading indicator: if only one company markets a
   given active ingredient, that ingredient is one manufacturing problem away
   from a national shortage.

## 3. Data sources

Both are public, need no API key, and no account. That was a hard requirement:
anyone should be able to clone the repo and run it.

| Source | What it gives | Endpoint |
|---|---|---|
| Health Canada Drug Product Database (DPD) | Every drug product authorised in Canada -- brand, company, ingredients, dosage form, route, schedule, ATC class, packaging, and market status history | `health-products.canada.ca/api/drug/{endpoint}/?lang=en&type=json` |
| Health product recalls and advisories | Recall and safety advisory notices as full text documents | `healthycanadians.gc.ca/recall-alert-rappel-avis/api/recent/en` and `/api/{id}/en` |

**A source that was deliberately rejected:** Drug Shortages Canada
(drugshortagescanada.ca) publishes actual shortage reports and would have been
the ideal source. Its API requires a registered account and the site blocks
automated access. A portfolio project that cannot be run without credentials
is a portfolio project nobody runs, so it was dropped. Say this if asked --
"I evaluated it and rejected it for this reason" is a much stronger answer
than not having considered it.

## 4. The data model

A star-ish schema. The full DDL is in `src/db/schema.sql`, which is worth
reading before an interview because the comments in it are the explanation.

```
                      dim_company
                           |
                    (company_name)
                           |
  dim_active_ingredient    |     dim_therapeutic_class
  dim_form                 |     dim_route
  dim_packaging            |     dim_schedule
          \                |                /
           \               |               /
            +--------- dim_drug ----------+          <- the hub
                     (drug_code PK)
                           |
                     fact_status                     <- the only true fact
              (drug_code, status, history_date)

  doc_recall  ---<  rag_chunk                        <- the document side
  (full_text)       (text + embedding BLOB)
```

Decisions worth defending:

- **`drug_code` is the join key, not the DIN.** The DIN (Drug Identification
  Number) is the number printed on the box and the one a human would reach
  for, but a single DIN can map to more than one `drug_code` across a
  product's lifetime. Joining on DIN would silently fan out rows. This is
  exactly the kind of detail an interviewer probes for.
- **`fact_status` is the only real fact table.** It has a date grain
  (`history_date`) and it is what makes any trend analysis possible.
  Everything else describes a product rather than recording an event.
- **`v_current_status` is a view, not a table.** A product has many status
  rows; almost every question wants the latest one. Defining the
  `ROW_NUMBER() OVER (PARTITION BY drug_code ORDER BY history_date DESC)`
  once as a view keeps that window function out of a dozen queries.
- **Documents live in the same database as the analytics tables.** This is
  not accidental. Because `doc_recall` sits alongside `dim_drug`, retrieval
  can be filtered by structured fields (company, date range) *before* vector
  search runs. Pure vector databases make that hybrid filtering harder.

## 5. Why SQLite

The honest answer, and it is a good one: **the right database is the smallest
one that meets the requirement.**

- Single file, zero setup, no server, no credentials. Clone and run.
- The dataset is tens of thousands of rows, not billions.
- It is real SQL -- window functions, CTEs, views all work, so nothing about
  the query work is a toy.

Know the limits, and volunteer them before you are asked: SQLite has weak
concurrent-write support and no real user management, so it is wrong for a
multi-user production service. The migration path is Postgres, and because
the code uses plain `sqlite3` with standard SQL rather than an ORM, the
schema and most queries would port with modest changes.

## 6. The pipeline

```
  refresh.py
      |
      +--> DPD client ------> 9 endpoints, JSON --------+
      |                                                  |--> loader --> SQLite
      +--> Recalls client --> listing, then details -----+       (upserts,
                              HTML flattened to text             transactional,
                                                                 idempotent)
      |
      +--> ingest_run table records every run: source, timing, rows, status
```

Three properties that matter:

1. **Idempotent.** Every load is an upsert on a natural key. Running the
   pipeline twice does not duplicate rows. This is what makes a scheduled
   refresh safe.
2. **Fault-isolated.** One failing endpoint records its failure in
   `ingest_run` and the pipeline continues. A partial refresh beats a total
   failure.
3. **Observable.** The `ingest_run` table is the audit trail -- when it last
   ran, how long it took, how many rows, what broke. If asked "how would you
   know if the pipeline silently stopped working", the answer is in that table.

Scheduling is deliberately left to the operating system (Windows Task
Scheduler or cron calling `scripts/refresh.py`) rather than pulling in Airflow
or Prefect. For one pipeline on one machine, a scheduler dependency would be
weight without benefit. Name Airflow as what you would reach for once there
were real inter-task dependencies and backfills.

## 7. The RAG layer

RAG = Retrieval-Augmented Generation. The point of it: instead of asking a
language model a question and hoping it knows the answer, you first *retrieve*
the relevant source text, then ask the model to answer *using only that text*.
It converts a memory problem into a reading-comprehension problem, which is
what makes the answers checkable.

The flow:

```
  recall notices (doc_recall.full_text)
        |
        v
  chunk into overlapping windows (~900 chars, 150 char overlap)
        |
        v
  embed each chunk -> float32 vector -> stored as BLOB in rag_chunk
        |
        v
  question -> embed with the SAME model -> cosine similarity vs all chunks
        |
        v
  top K passages -> sent to Claude with "answer only from these"
        |
        v
  grounded answer + the source passages shown alongside
```

Decisions to be able to defend:

- **Why chunk at all?** Whole documents dilute the embedding -- a single
  vector for a long document averages away the specific fact you are looking
  for. Chunks keep the vector focused on a narrow piece of text.
- **Why overlap?** Because a fact that straddles a chunk boundary would
  otherwise be split in half and retrievable by neither chunk.
- **Why cosine similarity?** It measures the angle between vectors, ignoring
  magnitude. Two passages about the same topic point in the same direction
  even if one is longer. Implemented directly with numpy (normalise, then dot
  product) rather than importing a helper -- so it can be explained.
- **Why a TF-IDF fallback?** The better embeddings come from
  sentence-transformers, which pulls in PyTorch at roughly 2 GB. Making that
  mandatory means most people never run the project. So the backend is
  pluggable, and falls back to scikit-learn TF-IDF. Be straight about the
  tradeoff: TF-IDF matches on shared vocabulary, so it misses paraphrase --
  a question about "heart medication" will not match a passage saying
  "cardiac" unless that word appears. Neural embeddings capture that meaning.
- **Why does it work without an API key?** With no key, the system still
  retrieves and displays the source passages; it just does not write prose
  over them. Retrieval is the part that carries the information. That
  degradation is deliberate, not a limitation.
- **Numpy instead of a vector database.** At a few thousand chunks, a brute
  force cosine scan over a numpy matrix takes milliseconds. FAISS, pgvector
  or Pinecone earn their complexity at a scale this project does not have.
  Know the name of the upgrade path; do not pretend you needed it.

## 8. Repository layout

```
drug-supply-analyzer/
  config.py                 all tunable settings, one file
  requirements.txt
  scripts/refresh.py        the scheduled entry point
  src/
    ingest/                 API clients and the pipeline orchestrator
    db/                     schema.sql and the loader
    analysis/               queries.sql (the SQL showcase) and analyze.py
    rag/                    chunking, embeddings, vector store, QA
    app/streamlit_app.py    the dashboard
  tests/                    pytest, no network calls
  docs/
    ARCHITECTURE.md         this file
```

## 9. What this project deliberately does NOT do

Volunteering limitations makes you sound like an engineer rather than a
salesperson. Say these before you are caught by them:

- No authentication, no multi-user support. It is a single-user analytical tool.
- No real-time ingestion. The data refreshes on a schedule; it is not streaming.
- No machine learning model predicting shortages. The supply-risk indicators
  are deterministic SQL, not a trained model. That was a deliberate choice --
  a rules-based indicator that can be explained to a pharmacist beats a model
  that cannot.
- No Power BI or Tableau layer. The dashboard is Streamlit, in Python.
- Not deployed publicly. It runs locally.
