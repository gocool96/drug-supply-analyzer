"""Streamlit dashboard for the Canadian Drug Supply & Safety Analyzer.

HOW TO RUN
----------
From the project root (H:\\go\\drug-supply-analyzer):

    streamlit run src/app/streamlit_app.py

If the database has not been built yet, the app still starts and tells you to
run the ingest first:

    python scripts/refresh.py

WHAT THIS FILE IS RESPONSIBLE FOR
---------------------------------
Presentation only. Every number on screen comes from src/analysis/analyze.py,
every passage from src/rag/qa.py, and every row from the SQLite database
described in src/db/schema.sql. Nothing is computed here except formatting.

SQLITE THREADING DECISION
-------------------------
Streamlit reruns the whole script on every interaction, and it does so on a
script-runner thread that is not guaranteed to be the thread that created any
cached object. A sqlite3.Connection is bound to its creating thread unless it
is opened with check_same_thread=False, so caching one connection in
st.cache_resource and reusing it across reruns is the classic way to get
"SQLite objects created in a thread can only be used in that same thread".

This app therefore opens a SHORT-LIVED CONNECTION PER CALL (see db_connection()
below) instead of caching one. Reasons:

  1. Opening SQLite on a local file is cheap -- microseconds -- so the cost is
     invisible next to the query itself.
  2. Every connection is created and closed on the same thread, so the
     thread-affinity problem cannot occur at all. No check_same_thread=False,
     which would silence the guard rather than remove the hazard.
  3. The dashboard is read-only, so there is no transaction state worth
     keeping alive between reruns.

Expensive results are cached instead of the connection: st.cache_data with a
TTL wraps the DataFrame-returning analysis calls, which is where the real time
goes. That gives the speed benefit of caching without sharing a handle across
threads.
"""

from __future__ import annotations

import sqlite3
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import pandas as pd
import streamlit as st

# `streamlit run src/app/streamlit_app.py` puts src/app on sys.path, not the
# project root, so `import config` and `from src...` would fail. Fix that first,
# before any project import.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402  (must follow the sys.path fix above)

try:
    import altair as alt
except ImportError:  # pragma: no cover -- altair ships with streamlit
    alt = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Optional imports of modules built by other parts of the project.
# The dashboard must start even if one of them is missing or broken, so each
# import failure is recorded and surfaced in the UI instead of crashing.
# ---------------------------------------------------------------------------

IMPORT_ERRORS: Dict[str, str] = {}

try:
    from src.db.loader import connect as loader_connect  # type: ignore
except Exception as exc:  # noqa: BLE001 -- any failure must degrade, not crash
    loader_connect = None  # type: ignore[assignment]
    IMPORT_ERRORS["src.db.loader"] = f"{type(exc).__name__}: {exc}"

try:
    from src.analysis import analyze as analysis  # type: ignore
except Exception as exc:  # noqa: BLE001
    analysis = None  # type: ignore[assignment]
    IMPORT_ERRORS["src.analysis.analyze"] = f"{type(exc).__name__}: {exc}"

try:
    from src.rag.qa import answer as rag_answer  # type: ignore
except Exception as exc:  # noqa: BLE001
    rag_answer = None  # type: ignore[assignment]
    IMPORT_ERRORS["src.rag.qa"] = f"{type(exc).__name__}: {exc}"

try:
    from src.rag.index import build_index  # type: ignore
except Exception as exc:  # noqa: BLE001
    build_index = None  # type: ignore[assignment]
    IMPORT_ERRORS["src.rag.index"] = f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAGE_TITLE = "Canadian Drug Supply & Safety Analyzer"

# Five minutes. The underlying data only changes when scripts/refresh.py runs,
# so a short TTL is purely a safety net against a stale screen during a demo.
CACHE_TTL_SECONDS = 300

REFRESH_COMMAND = "python scripts/refresh.py"


def _full_width_kwargs() -> Dict[str, Any]:
    """Kwargs that make an element fill its container, on old and new Streamlit.

    Streamlit 1.49 replaced use_container_width=True with width="stretch" and
    logs a deprecation notice for the old spelling. requirements.txt allows
    streamlit>=1.30, so pick the spelling the installed version prefers rather
    than hard-coding either one.
    """
    try:
        parts = str(st.__version__).split(".")
        version = (int(parts[0]), int(parts[1]))
    except (AttributeError, IndexError, ValueError):
        return {"use_container_width": True}
    return {"width": "stretch"} if version >= (1, 49) else {"use_container_width": True}


FULL_WIDTH: Dict[str, Any] = _full_width_kwargs()

# Tables worth showing a row count for in the sidebar, in reading order.
SIDEBAR_TABLES: Sequence[str] = (
    "dim_drug",
    "dim_company",
    "dim_active_ingredient",
    "dim_therapeutic_class",
    "fact_status",
    "doc_recall",
    "rag_chunk",
    "ingest_run",
)

EXAMPLE_QUESTIONS: Sequence[str] = (
    "Which products were recalled because of a labelling problem?",
    "What sterility or contamination issues have been reported?",
    "Which companies issued the most recent recalls?",
    "What should a patient do if they have an affected lot at home?",
)


# ---------------------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------------------

def _open_connection() -> sqlite3.Connection:
    """Open one SQLite connection on the calling thread.

    Prefers src.db.loader.connect() so the app inherits whatever PRAGMAs the
    loader sets. Falls back to a plain read of config.DB_PATH so the dashboard
    still works if the loader module is unavailable.
    """
    if loader_connect is not None:
        try:
            conn = loader_connect()
        except TypeError:
            # Tolerate a loader whose connect() requires the path explicitly.
            conn = loader_connect(config.DB_PATH)  # type: ignore[misc]
    else:
        conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_connection() -> Iterator[sqlite3.Connection]:
    """Per-call connection. See the module docstring for why it is not cached."""
    conn = _open_connection()
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 -- closing must never break a render
            pass


def _table_names(conn: sqlite3.Connection) -> List[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def _count_rows(conn: sqlite3.Connection, table: str) -> Optional[int]:
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.Error:
        return None


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_db_status() -> Dict[str, Any]:
    """Existence, size, row counts and last ingest run. Never raises."""
    status: Dict[str, Any] = {
        "path": str(config.DB_PATH),
        "exists": config.DB_PATH.exists(),
        "size_mb": None,
        "counts": {},
        "last_ingest": None,
        "error": None,
        "has_data": False,
    }
    if not status["exists"]:
        return status
    try:
        status["size_mb"] = config.DB_PATH.stat().st_size / (1024 * 1024)
        with db_connection() as conn:
            present = set(_table_names(conn))
            counts = {}
            for table in SIDEBAR_TABLES:
                counts[table] = _count_rows(conn, table) if table in present else None
            status["counts"] = counts
            status["has_data"] = bool(counts.get("dim_drug") or counts.get("doc_recall"))
            if "ingest_run" in present:
                row = conn.execute(
                    "SELECT source, endpoint, started_at, finished_at, "
                    "       rows_ingested, status "
                    "FROM ingest_run "
                    "ORDER BY COALESCE(finished_at, started_at) DESC, run_id DESC "
                    "LIMIT 1"
                ).fetchone()
                if row is not None:
                    status["last_ingest"] = dict(row)
    except Exception as exc:  # noqa: BLE001
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


# ---------------------------------------------------------------------------
# Analysis wrappers
#
# The analysis module is written by another part of the project. Its documented
# signatures are mixed -- some functions take a connection, some open their own
# -- so each wrapper calls the documented form and retries the other on
# TypeError. That keeps the dashboard working if a signature drifts slightly.
# ---------------------------------------------------------------------------

def _require_analysis() -> Any:
    if analysis is None:
        raise RuntimeError(
            "src/analysis/analyze.py could not be imported: "
            + IMPORT_ERRORS.get("src.analysis.analyze", "module not found")
        )
    return analysis


def _call_flexible(func: Callable[..., Any], *args: Any) -> Any:
    """Call func(conn, *args); if it does not want a connection, call func(*args)."""
    with db_connection() as conn:
        try:
            return func(conn, *args)
        except TypeError:
            pass
    return func(*args)


def _call_no_conn(func: Callable[..., Any], *args: Any) -> Any:
    """Call func(*args); if it insists on a connection, pass one."""
    try:
        return func(*args)
    except TypeError:
        with db_connection() as conn:
            return func(conn, *args)


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_summary_stats() -> Dict[str, Any]:
    stats = _call_flexible(_require_analysis().summary_stats)
    return dict(stats) if stats else {}


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_market_exit_trend() -> pd.DataFrame:
    return _as_dataframe(_call_no_conn(_require_analysis().market_exit_trend))


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_top_companies(n: int) -> pd.DataFrame:
    return _as_dataframe(_call_no_conn(_require_analysis().top_companies, n))


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_single_supplier_ingredients() -> pd.DataFrame:
    return _as_dataframe(_call_no_conn(_require_analysis().single_supplier_ingredients))


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_therapeutic_class_summary() -> pd.DataFrame:
    return _as_dataframe(_call_no_conn(_require_analysis().therapeutic_class_summary))


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_recall_summary() -> pd.DataFrame:
    return _as_dataframe(_call_no_conn(_require_analysis().recall_summary))


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_query_names() -> List[str]:
    return list(_require_analysis().list_queries())


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def get_named_query(name: str) -> pd.DataFrame:
    mod = _require_analysis()
    with db_connection() as conn:
        try:
            return _as_dataframe(mod.run_query(name, conn))
        except TypeError:
            pass
    return _as_dataframe(mod.run_query(name))


def get_query_sql(name: str) -> Optional[str]:
    """Best-effort lookup of the SQL text behind a named query.

    The analysis module owns the queries; this only reads them so an
    interviewer can see the SQL. Several plausible shapes are probed because
    the exact container is that module's choice, not this one's.
    """
    mod = analysis
    if mod is None:
        return None
    for attr in ("QUERIES", "NAMED_QUERIES", "SQL_QUERIES", "QUERY_SQL"):
        container = getattr(mod, attr, None)
        if isinstance(container, dict) and name in container:
            value = container[name]
            if isinstance(value, str):
                return value
            for key in ("sql", "query", "text"):
                if isinstance(value, dict) and isinstance(value.get(key), str):
                    return value[key]
            sql_attr = getattr(value, "sql", None)
            if isinstance(sql_attr, str):
                return sql_attr
    for fname in ("query_sql", "get_query_sql", "get_query", "sql_for"):
        func = getattr(mod, fname, None)
        if callable(func):
            try:
                result = func(name)
            except Exception:  # noqa: BLE001 -- optional convenience only
                continue
            if isinstance(result, str):
                return result
    return None


# ---------------------------------------------------------------------------
# Small presentation helpers
# ---------------------------------------------------------------------------

def _as_dataframe(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if value is None:
        return pd.DataFrame()
    return pd.DataFrame(value)


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "n/a" if value is None else str(value)


def _pick_stat(stats: Dict[str, Any], *candidates: str) -> Any:
    """Read a headline number from summary_stats under any of several names."""
    lowered = {str(k).lower(): v for k, v in stats.items()}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def _numeric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _label(column: str) -> str:
    return str(column).replace("_", " ").strip().title()


def download_button(df: pd.DataFrame, filename: str, key: str) -> None:
    """CSV download for a table. Silently skipped for empty frames."""
    if df.empty:
        return
    st.download_button(
        label="Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


@contextmanager
def section(label: str) -> Iterator[None]:
    """Isolate one block of the UI.

    A failure inside the block is reported in place, so one broken query cannot
    blank the whole dashboard mid-demo.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 -- deliberate UI-level boundary
        st.error(f"{label} could not be rendered. {type(exc).__name__}: {exc}")
        with st.expander("Technical detail"):
            st.code(traceback.format_exc(), language="text")


def line_chart(
    df: pd.DataFrame,
    title: str,
    x_label: str,
    y_label: str,
    x_column: Optional[str] = None,
) -> None:
    """Labelled line chart. Falls back to st.line_chart if altair is absent."""
    if df.empty:
        st.info("No rows to chart yet.")
        return
    x_col = x_column or _pick_x_column(df, prefer_period=True)
    y_cols = [c for c in _numeric_columns(df) if c != x_col]
    if not y_cols:
        st.info("No numeric column available to chart.")
        return
    if alt is None:
        st.line_chart(df.set_index(x_col)[y_cols])
        return
    long = df[[x_col] + y_cols].melt(
        id_vars=[x_col], var_name="series", value_name="value"
    )
    chart = (
        alt.Chart(long, title=title)
        .mark_line(point=True)
        .encode(
            x=alt.X(f"{x_col}:O", title=x_label),
            y=alt.Y("value:Q", title=y_label),
            color=alt.Color("series:N", title="Series"),
            tooltip=[x_col, "series", "value"],
        )
        .properties(height=340)
    )
    st.altair_chart(chart, **FULL_WIDTH)


def bar_chart(
    df: pd.DataFrame,
    title: str,
    x_label: str,
    y_label: str,
    label_column: Optional[str] = None,
    value_column: Optional[str] = None,
    horizontal: bool = True,
) -> None:
    """Labelled bar chart. Falls back to st.bar_chart if altair is absent."""
    if df.empty:
        st.info("No rows to chart yet.")
        return
    label_col = label_column or _pick_x_column(df)
    numeric = [c for c in _numeric_columns(df) if c != label_col]
    if not numeric:
        st.info("No numeric column available to chart.")
        return
    value_col = value_column if value_column in numeric else numeric[0]
    plot_df = df[[label_col, value_col]].dropna()
    if alt is None:
        st.bar_chart(plot_df.set_index(label_col))
        return
    if horizontal:
        encoding = dict(
            y=alt.Y(f"{label_col}:N", title=y_label, sort="-x"),
            x=alt.X(f"{value_col}:Q", title=x_label),
        )
    else:
        encoding = dict(
            x=alt.X(f"{label_col}:N", title=x_label, sort="-y"),
            y=alt.Y(f"{value_col}:Q", title=y_label),
        )
    chart = (
        alt.Chart(plot_df, title=title)
        .mark_bar()
        .encode(tooltip=[label_col, value_col], **encoding)
        .properties(height=max(320, 26 * len(plot_df)) if horizontal else 340)
    )
    st.altair_chart(chart, **FULL_WIDTH)


def _pick_x_column(df: pd.DataFrame, prefer_period: bool = False) -> str:
    """Choose a sensible category/period axis without hard-coding column names.

    The analysis module owns the column names, so the axis is inferred: a
    time-like column wins for trends, otherwise the first non-numeric column,
    otherwise the first column.
    """
    if prefer_period:
        for column in df.columns:
            name = str(column).lower()
            if any(token in name for token in ("year", "month", "quarter", "period", "date")):
                return str(column)
    numeric = set(_numeric_columns(df))
    for column in df.columns:
        if column not in numeric:
            return str(column)
    return str(df.columns[0])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(status: Dict[str, Any]) -> None:
    sb = st.sidebar
    sb.title("Environment")

    sb.caption("Database")
    sb.code(status["path"], language="text")
    if status["exists"]:
        size = status.get("size_mb")
        sb.success(f"Found ({size:.1f} MB)" if size is not None else "Found")
    else:
        sb.error("Not found")

    if status.get("error"):
        sb.warning(f"Could not read the database: {status['error']}")

    counts = status.get("counts") or {}
    if counts:
        sb.caption("Row counts")
        counts_df = pd.DataFrame(
            [
                {"Table": table, "Rows": _fmt_int(value) if value is not None else "-"}
                for table, value in counts.items()
            ]
        )
        sb.dataframe(counts_df, hide_index=True, **FULL_WIDTH)

    sb.caption("Last ingest run")
    last = status.get("last_ingest")
    if last:
        when = last.get("finished_at") or last.get("started_at") or "unknown"
        sb.write(f"**{when}**")
        sb.write(
            f"{last.get('source', '?')} / {last.get('endpoint', '?')} -- "
            f"{last.get('status', '?')}, {_fmt_int(last.get('rows_ingested'))} rows"
        )
    else:
        sb.write("No ingest run recorded.")

    sb.divider()
    sb.caption("RAG configuration")
    backend = config.EMBEDDING_BACKEND
    if backend == "auto":
        sb.write("Embeddings: **auto** (sentence-transformers if installed, else TF-IDF)")
    else:
        sb.write(f"Embeddings: **{backend}**")
    sb.write(f"Default top-k: **{config.RETRIEVAL_TOP_K}**")
    sb.write(f"Answer model: **{config.ANTHROPIC_MODEL}**")

    # Never render the credential itself -- only whether one is present.
    if config.has_anthropic_credentials():
        sb.success("Anthropic API key: configured")
    else:
        sb.info("Anthropic API key: not configured (retrieval-only mode)")

    sb.divider()
    if sb.button("Rebuild RAG index", **FULL_WIDTH):
        rebuild_index()

    if IMPORT_ERRORS:
        sb.divider()
        sb.caption("Modules that failed to import")
        for module_name, message in IMPORT_ERRORS.items():
            sb.warning(f"{module_name}: {message}")


def rebuild_index() -> None:
    if build_index is None:
        st.sidebar.error(
            "src/rag/index.py is not available: "
            + IMPORT_ERRORS.get("src.rag.index", "module not found")
        )
        return
    try:
        with st.spinner("Rebuilding the RAG index. This can take a minute."):
            with db_connection() as conn:
                try:
                    build_index(conn, rebuild=True)
                except TypeError:
                    build_index(conn)  # tolerate a build_index without the flag
        st.cache_data.clear()
        st.sidebar.success("Index rebuilt.")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Rebuild failed. {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def render_overview() -> None:
    st.subheader("Headline numbers")
    with section("Summary statistics"):
        stats = get_summary_stats()
        if not stats:
            st.info("summary_stats() returned nothing.")
        else:
            tiles = [
                ("Total products", _pick_stat(
                    stats, "total_products", "products", "drug_products",
                    "n_products", "total_drug_products", "total_dins")),
                ("Currently marketed", _pick_stat(
                    stats, "currently_marketed", "marketed_products", "marketed",
                    "n_marketed", "active_products")),
                ("Companies", _pick_stat(
                    stats, "distinct_companies", "companies", "n_companies",
                    "total_companies", "company_count")),
                ("Active ingredients", _pick_stat(
                    stats, "distinct_active_ingredients", "active_ingredients",
                    "ingredients", "n_active_ingredients", "ingredient_count")),
                ("Recall notices", _pick_stat(
                    stats, "recall_notices", "recalls", "total_recalls",
                    "n_recalls", "recall_count")),
            ]
            if all(value is None for _, value in tiles):
                # Unknown key names -- show whatever summary_stats produced.
                tiles = [(_label(k), v) for k, v in list(stats.items())[:5]]
            columns = st.columns(len(tiles))
            for column, (label, value) in zip(columns, tiles):
                column.metric(label, _fmt_int(value) if value is not None else "n/a")

    st.divider()
    st.subheader("Market exit trend")
    st.caption(
        "Products leaving the Canadian market over time, from the status "
        "history in fact_status. A rising line means more products going "
        "dormant or cancelled."
    )
    with section("Market exit trend"):
        trend = get_market_exit_trend()
        line_chart(
            trend,
            title="Products leaving the Canadian market over time",
            x_label="Period",
            y_label="Products",
        )
        with st.expander("Underlying data"):
            st.dataframe(trend, hide_index=True, **FULL_WIDTH)
            download_button(trend, "market_exit_trend.csv", "dl_trend")


def render_market_supply() -> None:
    st.subheader("Top companies by marketed products")
    top_n = st.slider("How many companies", min_value=5, max_value=40, value=15, step=5)
    with section("Top companies"):
        companies = get_top_companies(top_n)
        bar_chart(
            companies,
            title=f"Top {top_n} companies by marketed product count",
            x_label="Marketed products",
            y_label="Company",
        )
        st.dataframe(companies, hide_index=True, **FULL_WIDTH)
        download_button(companies, "top_companies.csv", "dl_companies")

    st.divider()
    st.subheader("Therapeutic class breakdown")
    st.caption(
        "Products grouped by ATC therapeutic class -- where the Canadian "
        "market is concentrated by type of medicine."
    )
    with section("Therapeutic class breakdown"):
        classes = get_therapeutic_class_summary()
        bar_chart(
            classes,
            title="Products by therapeutic class",
            x_label="Products",
            y_label="Therapeutic class",
        )
        st.dataframe(classes, hide_index=True, **FULL_WIDTH)
        download_button(classes, "therapeutic_class_summary.csv", "dl_classes")

    st.divider()
    st.subheader("Single-supplier active ingredients")
    st.warning(
        "Why this table matters: these active ingredients are supplied to the "
        "Canadian market by exactly one company. They are the ingredients most "
        "exposed to a shortage -- if that single supplier has a manufacturing, "
        "quality or recall problem, there is no second source to absorb the "
        "demand and patients feel it immediately."
    )
    with section("Single-supplier active ingredients"):
        single = get_single_supplier_ingredients()
        if single.empty:
            st.info("No single-supplier ingredients found in the current data.")
        else:
            st.caption(f"{len(single):,} single-supplier ingredients identified.")
        st.dataframe(single, hide_index=True, **FULL_WIDTH)
        download_button(single, "single_supplier_ingredients.csv", "dl_single")


def render_recalls_qa() -> None:
    st.subheader("Recall activity")
    with section("Recall summary"):
        recalls = get_recall_summary()
        if not recalls.empty:
            st.dataframe(recalls, hide_index=True, **FULL_WIDTH)
            download_button(recalls, "recall_summary.csv", "dl_recalls")
        else:
            st.info("No recall summary rows available.")

    st.divider()
    st.subheader("Ask a question about the recall notices")
    st.caption(
        "Retrieval-augmented generation over the recall corpus: the question is "
        "embedded, the closest passages are retrieved from rag_chunk, and an "
        "answer is written over those passages only."
    )

    # Example buttons are rendered BEFORE the text input on purpose: a click
    # triggers a rerun, and writing the widget's session_state key must happen
    # before that widget is created.
    st.write("Example questions:")
    example_columns = st.columns(len(EXAMPLE_QUESTIONS))
    for index, (column, question) in enumerate(zip(example_columns, EXAMPLE_QUESTIONS)):
        if column.button(question, key=f"example_{index}", **FULL_WIDTH):
            st.session_state["qa_question"] = question

    question = st.text_input(
        "Your question",
        key="qa_question",
        placeholder="For example: which recalls involved a labelling error?",
    )
    default_top_k = min(15, max(1, int(config.RETRIEVAL_TOP_K)))
    top_k = st.slider(
        "Passages to retrieve (top-k)",
        min_value=1,
        max_value=15,
        value=default_top_k,
        help="How many chunks of recall text to retrieve before answering.",
    )
    asked = st.button("Ask", type="primary")

    if asked:
        st.session_state.pop("qa_result", None)
        st.session_state.pop("qa_error", None)
        if not question.strip():
            st.warning("Type a question first.")
        elif rag_answer is None:
            st.session_state["qa_error"] = (
                "src/rag/qa.py is not available: "
                + IMPORT_ERRORS.get("src.rag.qa", "module not found")
            )
        else:
            try:
                with st.spinner("Retrieving passages..."):
                    with db_connection() as conn:
                        st.session_state["qa_result"] = rag_answer(
                            conn, question, top_k
                        )
            except Exception as exc:  # noqa: BLE001
                st.session_state["qa_error"] = f"{type(exc).__name__}: {exc}"

    if st.session_state.get("qa_error"):
        st.error(f"The question could not be answered. {st.session_state['qa_error']}")

    result = st.session_state.get("qa_result")
    if result:
        with section("Answer and sources"):
            render_qa_result(result)


def render_qa_result(result: Dict[str, Any]) -> None:
    grounded = bool(result.get("grounded"))
    answer_text = result.get("answer")
    model = result.get("model") or "unknown"
    passages = result.get("passages") or []

    if grounded and answer_text:
        st.markdown("### Answer")
        st.markdown(answer_text)
        st.caption(f"Generated by {model} from the passages below.")
    else:
        st.info(
            "Retrieval-only mode: no Anthropic API key is configured, so the app "
            "is showing the retrieved source passages without writing an answer "
            "over them. This is expected behaviour -- retrieval is the part that "
            "has to be right, and it is fully visible below. Set ANTHROPIC_API_KEY "
            "to enable generated answers."
        )

    st.markdown("### Retrieved source passages")
    if not passages:
        st.warning(
            "Nothing was retrieved. If rag_chunk is empty, use "
            "'Rebuild RAG index' in the sidebar."
        )
        return

    for position, passage in enumerate(passages, start=1):
        title = passage.get("title") or passage.get("recall_id") or "Untitled recall"
        score = passage.get("score")
        try:
            score_text = f"score {float(score):.3f}"
        except (TypeError, ValueError):
            score_text = "score n/a"
        with st.expander(f"{position}. {title}  --  {score_text}"):
            recall_id = passage.get("recall_id")
            if recall_id:
                st.caption(f"Recall ID: {recall_id}")
            st.write(passage.get("text") or "(no text)")
            url = passage.get("url")
            if url:
                st.markdown(f"[Open the source notice on Health Canada]({url})")


def render_sql_explorer() -> None:
    st.subheader("Named SQL queries")
    st.caption(
        "Read-only. These are the queries the analysis layer runs, shown "
        "verbatim next to their results. Arbitrary SQL entry is deliberately "
        "not offered."
    )
    with section("SQL explorer"):
        names = get_query_names()
        if not names:
            st.info("The analysis module exposes no named queries.")
            return
        name = st.selectbox("Query", names, index=0)

        sql_text = get_query_sql(name)
        st.markdown("**SQL**")
        if sql_text:
            st.code(sql_text.strip(), language="sql")
        else:
            st.info(
                "The analysis module does not expose the SQL text for this "
                "query, so only the result is shown."
            )

        st.markdown("**Result**")
        df = get_named_query(name)
        st.caption(f"{len(df):,} rows x {len(df.columns)} columns")
        st.dataframe(df, **FULL_WIDTH, hide_index=True)
        download_button(df, f"{name}.csv", f"dl_query_{name}")


# ---------------------------------------------------------------------------
# Missing / empty database screen
# ---------------------------------------------------------------------------

def render_no_data(status: Dict[str, Any]) -> None:
    if not status["exists"]:
        st.error("No database found. The dashboard has nothing to show yet.")
    else:
        st.error("The database exists but has no data in it yet.")

    st.markdown(
        "Build it by running the ingest from the project root. It downloads "
        "Health Canada's Drug Product Database and the health product recall "
        "notices, then loads them into SQLite:"
    )
    st.code(REFRESH_COMMAND, language="bash")
    st.markdown(f"Expected database location: `{status['path']}`")
    st.caption(
        "Once the ingest finishes, reload this page. Everything else in the "
        "dashboard is disabled until then."
    )
    if status.get("error"):
        st.warning(f"Detail: {status['error']}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title(PAGE_TITLE)
    st.caption(
        "Health Canada Drug Product Database and health product recalls, "
        "loaded into SQLite, analysed for market and supply risk, and "
        "queried with retrieval-augmented generation."
    )

    status = load_db_status()
    render_sidebar(status)

    if not status["exists"] or not status["has_data"]:
        render_no_data(status)
        return  # the rest of the UI stays disabled

    if analysis is None:
        st.warning(
            "The analysis module could not be imported, so the analytics tabs "
            "will report errors in place: "
            + IMPORT_ERRORS.get("src.analysis.analyze", "module not found")
        )

    tab_overview, tab_market, tab_recalls, tab_sql = st.tabs(
        ["Overview", "Market & Supply", "Recalls & Q&A", "SQL Explorer"]
    )

    with tab_overview:
        with section("Overview tab"):
            render_overview()
    with tab_market:
        with section("Market & Supply tab"):
            render_market_supply()
    with tab_recalls:
        with section("Recalls & Q&A tab"):
            render_recalls_qa()
    with tab_sql:
        with section("SQL Explorer tab"):
            render_sql_explorer()


main()
