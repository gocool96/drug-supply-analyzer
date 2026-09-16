"""Client for the Health Canada Drug Product Database (DPD) JSON API.

Base: https://health-products.canada.ca/api/drug
Every endpoint accepts ``?lang=en&type=json``; adding ``&id=<drug_code>``
narrows to one product. drug_code is the join key across all nine endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import config

from .http import FetchError, HttpClient

log = logging.getLogger(__name__)

ENDPOINTS = tuple(config.DPD_ENDPOINTS)

# ``id`` filters by drug_code, which the company endpoint is not keyed on --
# asking for one there returns an empty placeholder row, so company is always
# pulled in bulk.
DRUG_CODE_FILTERABLE = frozenset(ENDPOINTS) - {"company"}


def endpoint_url(endpoint: str) -> str:
    return "{0}/{1}/".format(config.DPD_BASE_URL.rstrip("/"), endpoint)


def fetch_endpoint(
    endpoint: str,
    client: Optional[HttpClient] = None,
    drug_code: Optional[int] = None,
    din: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fetch one DPD endpoint as a list of dicts.

    ``max_rows`` defaults to config.MAX_ROWS_PER_ENDPOINT; 0 means unlimited.
    """
    if endpoint not in ENDPOINTS:
        raise ValueError("Unknown DPD endpoint: {0}".format(endpoint))

    client = client or HttpClient()
    limit = config.MAX_ROWS_PER_ENDPOINT if max_rows is None else max_rows

    params: Dict[str, Any] = {"lang": "en", "type": "json"}
    if drug_code is not None:
        if endpoint not in DRUG_CODE_FILTERABLE:
            raise ValueError("{0} cannot be filtered by drug_code".format(endpoint))
        params["id"] = drug_code
    if din is not None:
        params["din"] = din

    url = endpoint_url(endpoint)
    filtered = "id" in params or "din" in params

    # A filtered call returns at most a handful of rows; only the bulk pull is
    # big enough to be worth the streaming path.
    payload = (
        client.get_json(url, params=params)
        if filtered
        else client.get_json_streamed(url, params=params)
    )

    rows = normalize_rows(payload)
    if limit and len(rows) > limit:
        log.info("%s: truncating %d rows to %d (MAX_ROWS)", endpoint, len(rows), limit)
        rows = rows[:limit]
    log.info("%s: fetched %d rows", endpoint, len(rows))
    return rows


def fetch_drug_product_by_din(
    din: str, client: Optional[HttpClient] = None
) -> List[Dict[str, Any]]:
    """Look a product up by its DIN. Handy for spot checks and the app layer."""
    return fetch_endpoint("drugproduct", client=client, din=din, max_rows=0)


def fetch_all(
    client: Optional[HttpClient] = None,
    max_rows: Optional[int] = None,
    endpoints: Optional[List[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Fetch every endpoint. A failing endpoint raises -- callers decide policy."""
    client = client or HttpClient()
    selected = list(endpoints) if endpoints else list(ENDPOINTS)
    return {
        endpoint: fetch_endpoint(endpoint, client=client, max_rows=max_rows)
        for endpoint in selected
    }


def normalize_rows(payload: Any) -> List[Dict[str, Any]]:
    """Coerce a DPD payload to a list of dicts.

    The API returns a JSON array for bulk pulls but a bare object when a filter
    matches exactly one record, so callers would otherwise have to branch.
    """
    if payload is None:
        return []
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    raise FetchError("Unexpected DPD payload type: {0}".format(type(payload).__name__))
