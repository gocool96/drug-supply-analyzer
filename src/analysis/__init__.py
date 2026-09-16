"""Analytical layer: a named SQL query library plus a thin pandas wrapper.

The SQL lives in ``queries.sql`` rather than in Python string literals on
purpose. It keeps the interesting artefact -- the SQL -- readable, reviewable
and diffable on its own, and it means a query can be pasted straight into a
SQLite shell without unpicking f-strings.

Public names are re-exported lazily (PEP 562). Importing them eagerly here
would put ``src.analysis.analyze`` in ``sys.modules`` before ``python -m
src.analysis.analyze`` gets to execute it, which makes runpy emit a warning.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "QueryDef",
    "build_report",
    "company_exit_risk",
    "company_portfolio",
    "connect",
    "create_schema",
    "describe_queries",
    "dosage_form_distribution",
    "ingredient_market_depth",
    "launches_by_year",
    "list_queries",
    "load_query",
    "manufacturer_geography",
    "market_concentration",
    "market_exit_trend",
    "prescription_vs_otc",
    "product_class_split",
    "product_lifespan_by_class",
    "query_meta",
    "recall_panels",
    "recall_summary",
    "recalls_by_company",
    "recent_recalls",
    "route_distribution",
    "run_query",
    "search_drugs",
    "single_supplier_ingredients",
    "status_value_census",
    "summary_stats",
    "therapeutic_class_summary",
    "top_companies",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import analyze

        return getattr(analyze, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(__all__)
