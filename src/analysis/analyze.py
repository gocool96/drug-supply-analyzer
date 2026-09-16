"""Run the named SQL queries in ``queries.sql`` and hand back tidy DataFrames.

Design notes worth being able to defend:

* The SQL is not embedded in Python. ``queries.sql`` is a plain, runnable SQL
  file with a small comment-header convention on top of it. That keeps the SQL
  reviewable on its own terms and stops it rotting into f-strings.
* Every parameter is BOUND (``:name`` style, passed to sqlite3 as a dict).
  Nothing user-supplied is ever concatenated into a statement.
* Defaults for parameters are declared next to the query that uses them, with
  ``-- param: name = value``, so a caller can run any query with no arguments.
* An empty (or schema-only) database returns empty DataFrames rather than
  raising. Dashboards should degrade, not explode.

Run ``python -m src.analysis.analyze`` for a text report over the configured
database.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Union

import pandas as pd

# config.py lives at the project root. Make sure it is importable whether this
# module is run as "python -m src.analysis.analyze" from the root, imported by
# pytest, or imported by Streamlit.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import DB_PATH, SCHEMA_PATH  # noqa: E402

QUERIES_PATH = Path(__file__).resolve().parent / "queries.sql"

ParamValue = Union[str, int, float, None]
Params = Mapping[str, ParamValue]


# ---------------------------------------------------------------------------
# Query file parsing
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^\s*--\s*name\s*:\s*(\S+)\s*$", re.IGNORECASE)
_QUESTION_RE = re.compile(r"^\s*--\s*question\s*:\s*(.*)$", re.IGNORECASE)
_CONTINUATION_RE = re.compile(r"^\s*--\s{2,}(\S.*)$")
_TECHNIQUE_RE = re.compile(r"^\s*--\s*technique\s*:\s*(.*)$", re.IGNORECASE)
_PARAM_RE = re.compile(r"^\s*--\s*param\s*:\s*([A-Za-z_]\w*)\s*=\s*(.*?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class QueryDef:
    """One named query parsed out of ``queries.sql``."""

    name: str
    question: str
    technique: str
    sql: str
    defaults: Dict[str, ParamValue] = field(default_factory=dict)

    @property
    def parameters(self) -> List[str]:
        return sorted(self.defaults)


def _coerce_default(raw: str) -> ParamValue:
    """Turn a text default from the SQL header into an int/float/str."""
    text = raw.strip()
    if text == "":
        return ""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _parse_query_file(text: str) -> Dict[str, QueryDef]:
    """Parse the whole query file into ``{name: QueryDef}``."""
    queries: Dict[str, QueryDef] = {}

    current: Optional[str] = None
    question_lines: List[str] = []
    technique_lines: List[str] = []
    defaults: Dict[str, ParamValue] = {}
    body: List[str] = []
    last_header: Optional[str] = None  # 'question' | 'technique' | None

    def flush() -> None:
        if current is None:
            return
        sql = "\n".join(body).strip()
        if not sql:
            raise ValueError(f"Query '{current}' in {QUERIES_PATH.name} has no SQL body.")
        queries[current] = QueryDef(
            name=current,
            question=" ".join(question_lines).strip(),
            technique=" ".join(technique_lines).strip(),
            sql=sql,
            defaults=dict(defaults),
        )

    for line in text.splitlines():
        name_match = _NAME_RE.match(line)
        if name_match:
            flush()
            current = name_match.group(1)
            question_lines, technique_lines, defaults, body = [], [], {}, []
            last_header = None
            continue

        if current is None:
            continue  # file-level preamble

        question_match = _QUESTION_RE.match(line)
        if question_match:
            question_lines.append(question_match.group(1).strip())
            last_header = "question"
            continue

        technique_match = _TECHNIQUE_RE.match(line)
        if technique_match:
            technique_lines.append(technique_match.group(1).strip())
            last_header = "technique"
            continue

        param_match = _PARAM_RE.match(line)
        if param_match:
            defaults[param_match.group(1)] = _coerce_default(param_match.group(2))
            last_header = None
            continue

        # A "--   continued text" line extends whichever header came before it.
        continuation = _CONTINUATION_RE.match(line)
        if continuation and not body and last_header in ("question", "technique"):
            if last_header == "question":
                question_lines.append(continuation.group(1).strip())
            else:
                technique_lines.append(continuation.group(1).strip())
            continue

        if not body and (line.strip().startswith("--") or not line.strip()):
            # Any other comment or blank line before the SQL starts is prose.
            last_header = None
            continue

        body.append(line)

    flush()
    return queries


_QUERY_CACHE: Optional[Dict[str, QueryDef]] = None


def _queries() -> Dict[str, QueryDef]:
    global _QUERY_CACHE
    if _QUERY_CACHE is None:
        _QUERY_CACHE = _parse_query_file(QUERIES_PATH.read_text(encoding="utf-8"))
    return _QUERY_CACHE


def list_queries() -> List[str]:
    """Names of every query in the library, in file order."""
    return list(_queries())


def query_meta(name: str) -> QueryDef:
    """Full metadata for one named query."""
    try:
        return _queries()[name]
    except KeyError:
        known = ", ".join(list_queries())
        raise KeyError(f"Unknown query '{name}'. Available queries: {known}") from None


def load_query(name: str) -> str:
    """The raw SQL text of one named query."""
    return query_meta(name).sql


def describe_queries() -> pd.DataFrame:
    """A DataFrame catalogue of the query library -- handy in a notebook."""
    rows = [
        {
            "name": q.name,
            "question": q.question,
            "technique": q.technique,
            "parameters": ", ".join(q.parameters),
        }
        for q in _queries().values()
    ]
    return pd.DataFrame(rows, columns=["name", "question", "technique", "parameters"])


# ---------------------------------------------------------------------------
# Database access
# ---------------------------------------------------------------------------


@contextmanager
def connect(db_path: Optional[Union[str, Path]] = None) -> Iterator[sqlite3.Connection]:
    """Open a read-oriented connection to the analytics database."""
    path = Path(db_path) if db_path is not None else Path(DB_PATH)
    conn = sqlite3.connect(str(path))
    try:
        conn.row_factory = sqlite3.Row
        yield conn
    finally:
        conn.close()


def create_schema(conn: sqlite3.Connection) -> None:
    """Apply ``src/db/schema.sql`` to a connection. Used by tests and demos."""
    conn.executescript(Path(SCHEMA_PATH).read_text(encoding="utf-8"))
    conn.commit()


_MISSING_OBJECT_RE = re.compile(r"no such (table|view|column)", re.IGNORECASE)


def run_query(
    name: str,
    conn: Optional[sqlite3.Connection] = None,
    params: Optional[Params] = None,
) -> pd.DataFrame:
    """Run a named query and return the result as a DataFrame.

    ``params`` is merged over the defaults declared in ``queries.sql``, so any
    query can be called with no arguments at all. Values are bound by sqlite3;
    they are never interpolated into the SQL text.
    """
    query = query_meta(name)
    bound: Dict[str, ParamValue] = dict(query.defaults)
    if params:
        unknown = set(params) - set(query.defaults)
        if unknown:
            raise ValueError(
                f"Query '{name}' does not take parameter(s): {', '.join(sorted(unknown))}. "
                f"It accepts: {', '.join(query.parameters) or '(none)'}"
            )
        bound.update(params)

    if conn is not None:
        return _execute(query, conn, bound)

    db_file = Path(DB_PATH)
    if not db_file.exists():
        # Nothing ingested yet. Degrade rather than crash: the dashboard shows
        # an empty table and its own "run the ingest first" message.
        return pd.DataFrame()
    with connect(db_file) as own_conn:
        return _execute(query, own_conn, bound)


def _execute(
    query: QueryDef, conn: sqlite3.Connection, bound: Dict[str, ParamValue]
) -> pd.DataFrame:
    try:
        return pd.read_sql_query(query.sql, conn, params=bound or None)
    except (sqlite3.OperationalError, pd.errors.DatabaseError) as exc:
        if _MISSING_OBJECT_RE.search(str(exc)):
            # Schema has not been created yet -- an empty result is the honest
            # answer, and it keeps a half-built database from taking down a UI.
            return pd.DataFrame()
        raise


# ---------------------------------------------------------------------------
# Higher-level helpers -- the API the dashboard actually calls
# ---------------------------------------------------------------------------


def status_value_census(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Every status value in fact_status with counts and date range."""
    return run_query("status_value_census", conn)


def market_exit_trend(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Products leaving the market per year, with year-over-year change."""
    return run_query("market_exit_trend", conn)


def launches_by_year(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """New product launches per year with a running total and 3-year average."""
    return run_query("launches_by_year", conn)


def product_lifespan_by_class(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Years on market before exit, summarised by ATC anatomical group."""
    return run_query("product_lifespan_by_class", conn)


def market_concentration(
    n: int = 20, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Company market-share table with a cumulative (Pareto) share column."""
    return run_query("market_concentration", conn, {"limit": int(n)})


def top_companies(n: int = 20, conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Alias for :func:`market_concentration` -- the dashboard's preferred name."""
    return market_concentration(n=n, conn=conn)


def single_supplier_ingredients(
    limit: int = 100, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Active ingredients currently marketed in Canada by exactly one company."""
    return run_query("single_supplier_ingredients", conn, {"limit": int(limit)})


def ingredient_market_depth(
    limit: int = 100, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Supplier depth per ingredient, bucketed into risk quartiles."""
    return run_query("ingredient_market_depth", conn, {"limit": int(limit)})


def therapeutic_class_summary(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Marketed products by ATC anatomical main group."""
    return run_query("therapeutic_class_summary", conn)


def product_class_split(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Human vs veterinary vs biologic and friends, from dim_drug.class_name."""
    return run_query("product_class_split", conn)


def dosage_form_distribution(
    limit: int = 25, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Most common pharmaceutical forms among marketed products."""
    return run_query("dosage_form_distribution", conn, {"limit": int(limit)})


def route_distribution(
    limit: int = 25, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Most common routes of administration among marketed products."""
    return run_query("route_distribution", conn, {"limit": int(limit)})


def prescription_vs_otc(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Marketed catalogue split by prescription status."""
    return run_query("prescription_vs_otc", conn)


def manufacturer_geography(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Domestic vs foreign share of the marketed catalogue, by country."""
    return run_query("manufacturer_geography", conn)


def company_exit_risk(
    min_portfolio: int = 1, limit: int = 25, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Companies ranked by how much of their portfolio has left the market."""
    return run_query(
        "company_exit_risk",
        conn,
        {"min_portfolio": int(min_portfolio), "limit": int(limit)},
    )


def recalls_by_company(
    min_name_length: int = 6, limit: int = 50, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Recall notices matched by name to companies in the drug catalogue."""
    return run_query(
        "recalls_by_company",
        conn,
        {"min_name_length": int(min_name_length), "limit": int(limit)},
    )


def recalls_by_product(
    min_name_length: int = 8, limit: int = 50, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Recall notices matched by brand name to specific products."""
    return run_query(
        "recalls_by_product",
        conn,
        {"min_name_length": int(min_name_length), "limit": int(limit)},
    )


def recent_recalls(
    limit: int = 25, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """The most recent recall notices on file."""
    return run_query("recent_recalls", conn, {"limit": int(limit)})


def recall_summary(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Recall notices per year with the year-over-year change."""
    return run_query("recall_volume_by_year", conn)


def recall_panels(
    limit: int = 25, conn: Optional[sqlite3.Connection] = None
) -> Dict[str, pd.DataFrame]:
    """Everything the dashboard's recall section needs, in one call."""
    return {
        "by_year": recall_summary(conn),
        "by_company": recalls_by_company(limit=limit, conn=conn),
        "by_product": recalls_by_product(limit=limit, conn=conn),
        "recent": recent_recalls(limit=limit, conn=conn),
    }


def search_drugs(
    term: str, limit: int = 50, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """Free-text product search. ``term`` is bound, never concatenated."""
    return run_query("drug_search", conn, {"term": str(term), "limit": int(limit)})


def company_portfolio(
    company: str, limit: int = 50, conn: Optional[sqlite3.Connection] = None
) -> pd.DataFrame:
    """One company's portfolio broken down by current status."""
    return run_query(
        "company_portfolio", conn, {"company": str(company), "limit": int(limit)}
    )


def summary_stats(conn: Optional[sqlite3.Connection] = None) -> Dict[str, Any]:
    """Headline numbers for the whole database, as a plain dict.

    Always returns every key. On an empty or missing database the counts are
    zero and the dates are ``None``.
    """
    blank: Dict[str, Any] = {
        "total_products": 0,
        "marketed_products": 0,
        "exited_products": 0,
        "distinct_companies": 0,
        "registered_companies": 0,
        "distinct_ingredients": 0,
        "status_events": 0,
        "total_recalls": 0,
        "first_status_date": None,
        "last_status_date": None,
        "first_recall_date": None,
        "last_recall_date": None,
    }

    frame = run_query("summary_stats", conn)
    if frame.empty:
        return blank

    row = frame.iloc[0].to_dict()
    stats = dict(blank)
    for key in blank:
        if key in row:
            value = row[key]
            stats[key] = None if pd.isna(value) else value

    for key in (
        "total_products",
        "marketed_products",
        "exited_products",
        "distinct_companies",
        "registered_companies",
        "distinct_ingredients",
        "status_events",
        "total_recalls",
    ):
        stats[key] = int(stats[key] or 0)

    return stats


# ---------------------------------------------------------------------------
# Text report -- "python -m src.analysis.analyze"
# ---------------------------------------------------------------------------


def _rule(title: str, width: int = 78) -> str:
    return f"\n{title}\n{'-' * min(width, max(len(title), 12))}"


def _render(frame: pd.DataFrame, max_rows: int = 12) -> str:
    if frame is None or frame.empty:
        return "  (no rows)"
    shown = frame.head(max_rows)
    text = shown.to_string(index=False)
    lines = ["  " + line for line in text.splitlines()]
    if len(frame) > max_rows:
        lines.append(f"  ... {len(frame) - max_rows} more row(s)")
    return "\n".join(lines)


def build_report(conn: Optional[sqlite3.Connection] = None) -> str:
    """A readable plain-text analysis report over the configured database."""
    out: List[str] = []
    out.append("=" * 78)
    out.append("CANADIAN DRUG SUPPLY & SAFETY ANALYZER -- analysis report")
    out.append("=" * 78)
    out.append(f"Database: {Path(DB_PATH)}")

    stats = summary_stats(conn)
    out.append(_rule("Headline numbers"))
    label_width = max(len(k) for k in stats)
    for key, value in stats.items():
        pretty = f"{value:,}" if isinstance(value, int) else (value if value else "n/a")
        out.append(f"  {key.replace('_', ' '):<{label_width}}  {pretty}")

    if stats["total_products"] == 0:
        out.append(
            "\n  No product rows found. Run the ingest step first, then re-run\n"
            "  this report:  python -m src.ingest.run_ingest"
        )
        return "\n".join(out)

    sections = [
        ("Status values present in fact_status", status_value_census(conn)),
        ("Market exits per year (with year-over-year change)", market_exit_trend(conn)),
        ("New product launches per year", launches_by_year(conn)),
        ("Product lifespan before exit, by ATC group", product_lifespan_by_class(conn)),
        ("Market concentration -- top companies", top_companies(15, conn)),
        ("Companies with the most products retired", company_exit_risk(conn=conn, limit=10)),
        ("SUPPLY RISK -- single-supplier active ingredients", single_supplier_ingredients(15, conn)),
        ("Ingredient supply depth (risk bands)", ingredient_market_depth(15, conn)),
        ("Therapeutic class breakdown (ATC anatomical group)", therapeutic_class_summary(conn)),
        ("Product class split (human / veterinary / biologic)", product_class_split(conn)),
        ("Dosage forms", dosage_form_distribution(12, conn)),
        ("Routes of administration", route_distribution(12, conn)),
        ("Prescription vs over-the-counter", prescription_vs_otc(conn)),
        ("Manufacturer geography", manufacturer_geography(conn)),
    ]

    recalls = recall_panels(limit=10, conn=conn)
    sections.append(("Recalls per year", recalls["by_year"]))
    sections.append(("Recalls matched to catalogue companies", recalls["by_company"]))
    sections.append(
        (
            "Recalls matched to specific products by brand name",
            recalls["by_product"].drop(columns=["title"], errors="ignore"),
        )
    )
    sections.append(("Most recent recall notices", recalls["recent"].drop(columns=["excerpt"], errors="ignore")))

    for title, frame in sections:
        out.append(_rule(title))
        out.append(_render(frame))

    out.append("")
    out.append(f"{len(list_queries())} named queries available: {', '.join(list_queries())}")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] in ("-l", "--list"):
        catalogue = describe_queries()
        for _, row in catalogue.iterrows():
            print(f"{row['name']}\n    Q: {row['question']}")
            if row["parameters"]:
                print(f"    params: {row['parameters']}")
        return 0

    if argv and argv[0] in ("-q", "--query"):
        if len(argv) < 2:
            print("usage: python -m src.analysis.analyze --query <name>", file=sys.stderr)
            return 2
        print(run_query(argv[1]).to_string(index=False))
        return 0

    print(build_report())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
