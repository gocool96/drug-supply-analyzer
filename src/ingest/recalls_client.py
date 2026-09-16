"""Client for the Government of Canada recalls and safety alerts API.

Listing: /recall-alert-rappel-avis/api/recent/en
    -> {"results": {"ALL": [...], "FOOD": [...], "HEALTH": [...], ...}}
Detail:  /recall-alert-rappel-avis/api/{recallId}/en
    -> {..., "panels": [{"panelName", "title", "text"}, ...]}

Only the HEALTH bucket is used: this project is about drugs and medical
devices, and the other buckets (food, vehicles, consumer products) would only
dilute retrieval quality in the RAG layer.

The detail payload is HTML fragments spread across ~10 panels. We flatten them
into one plain-text document here rather than at query time, so the RAG layer
only ever sees clean text.
"""

from __future__ import annotations

import datetime as dt
import html
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

import config

from .http import FetchError, HttpClient

log = logging.getLogger(__name__)

# Tags that imply a line break; replaced before the generic tag strip so the
# document keeps its structure instead of collapsing into one paragraph.
_BLOCK_TAG_RE = re.compile(
    r"</?\s*(br|p|div|li|tr|h[1-6]|table|ul|ol|blockquote)\b[^>]*>", re.IGNORECASE
)
_TAG_RE = re.compile(r"<[^>]*>")
_SPACES_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Anything outside this window is a sentinel or a parsing artefact, not a date.
# One record in production returns -62169984000 (year 1, i.e. "no value").
_MIN_PLAUSIBLE_YEAR = 1990
_MAX_FUTURE_DAYS = 365


def html_to_text(raw: Optional[str]) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if not raw:
        return ""
    text = _BLOCK_TAG_RE.sub("\n", raw)
    text = _TAG_RE.sub("", text)
    # Unescape after stripping tags: doing it first would turn an escaped
    # "&lt;b&gt;" in the source copy into a real tag and delete it.
    text = html.unescape(text)
    # &nbsp; unescapes to U+00A0, which str.split() does not treat as whitespace.
    text = text.replace(chr(160), " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def flatten_panels(panels: Optional[Sequence[Dict[str, Any]]]) -> str:
    """Flatten the panel list into one readable plain-text document.

    Panel titles are kept as headings: they carry real signal ("Affected
    products", "What you should do") that helps a retrieved chunk stay
    self-explanatory once it is torn out of context.
    """
    if not panels:
        return ""

    sections: List[str] = []
    for panel in panels:
        if not isinstance(panel, dict):
            continue
        body = html_to_text(panel.get("text"))
        if not body:
            continue
        heading = html_to_text(panel.get("title")) or html_to_text(panel.get("panelName"))
        sections.append("{0}\n{1}".format(heading, body) if heading else body)

    return "\n\n".join(sections).strip()


def epoch_to_iso_date(value: Any) -> Optional[str]:
    """Convert unix epoch seconds to 'YYYY-MM-DD', or None if implausible.

    The feed uses out-of-range sentinels for "unknown" (-62169984000 shows up
    in live data). Returning None keeps the garbage out of the database instead
    of storing a year-1 date that would wreck every date filter downstream.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        return None

    now = dt.datetime.now(dt.timezone.utc)
    lowest = dt.datetime(_MIN_PLAUSIBLE_YEAR, 1, 1, tzinfo=dt.timezone.utc).timestamp()
    highest = (now + dt.timedelta(days=_MAX_FUTURE_DAYS)).timestamp()
    if seconds < lowest or seconds > highest:
        return None

    try:
        return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _first_valid_date(*values: Any) -> Optional[str]:
    """First value that converts to a plausible ISO date, else None."""
    for value in values:
        converted = epoch_to_iso_date(value)
        if converted is not None:
            return converted
    return None


def normalize_category(value: Any) -> Optional[str]:
    """The API sends category as a list (e.g. ['3']); the column is TEXT."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ",".join(parts) or None
    text = str(value).strip()
    return text or None


def fetch_listing(
    client: Optional[HttpClient] = None, category: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Fetch the recent-recalls listing and return the HEALTH bucket."""
    client = client or HttpClient()
    bucket = category or config.RECALLS_CATEGORY
    payload = client.get_json(config.RECALLS_RECENT_URL)

    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, dict):
        raise FetchError("Recalls listing had no 'results' object")

    items = results.get(bucket) or []
    if not isinstance(items, list):
        raise FetchError("Recalls bucket {0!r} was not a list".format(bucket))

    return [item for item in items if isinstance(item, dict) and item.get("recallId")]


def fetch_detail(recall_id: str, client: Optional[HttpClient] = None) -> Dict[str, Any]:
    """Fetch one recall detail record (raw payload)."""
    client = client or HttpClient()
    url = config.RECALLS_DETAIL_URL.format(recall_id=recall_id)
    payload = client.get_json(url)
    if not isinstance(payload, dict):
        raise FetchError("Recall {0} detail was not a JSON object".format(recall_id))
    return payload


def build_recall_record(
    recall_id: str,
    detail: Dict[str, Any],
    listing_item: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Shape one detail payload into a doc_recall row.

    Keyed on the id we *requested*, not detail['recallId']: the two differ in
    live data (listing '76745' -> detail 'RA-76745'), and the requested id is
    the one that round-trips back to the API.
    """
    listing_item = listing_item or {}
    title = html_to_text(detail.get("title") or listing_item.get("title")) or (
        "Recall {0}".format(recall_id)
    )
    url = detail.get("url") or listing_item.get("url")
    category = normalize_category(detail.get("category") or listing_item.get("category"))
    # The detail payload usually carries the -62169984000 sentinel for
    # date_published while the listing has the real value, so fall through to
    # whichever source actually parses instead of trusting detail blindly.
    published = _first_valid_date(
        detail.get("date_published"), listing_item.get("date_published")
    )

    return {
        "recall_id": str(recall_id),
        "title": title,
        "url": url,
        "category": category,
        "start_date": _first_valid_date(
            detail.get("start_date"), listing_item.get("start_date")
        ),
        "date_published": published,
        "full_text": flatten_panels(detail.get("panels")),
    }


def fetch_recalls(
    client: Optional[HttpClient] = None,
    max_docs: Optional[int] = None,
    listing: Optional[Iterable[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Fetch the HEALTH listing then its detail documents, ready for the loader.

    A detail fetch that fails is logged and skipped: one bad document should
    not cost us the other 59.
    """
    client = client or HttpClient()
    limit = config.MAX_RECALL_DOCS if max_docs is None else max_docs
    items = list(listing) if listing is not None else fetch_listing(client=client)
    if limit:
        items = items[:limit]

    records: List[Dict[str, Any]] = []
    seen = set()
    for item in items:
        recall_id = str(item.get("recallId") or "").strip()
        if not recall_id or recall_id in seen:
            continue
        seen.add(recall_id)
        try:
            detail = fetch_detail(recall_id, client=client)
        except FetchError as exc:
            log.warning("recall %s: detail fetch failed, skipping (%s)", recall_id, exc)
            continue
        record = build_recall_record(recall_id, detail, item)
        if not record["full_text"]:
            log.warning("recall %s: no usable panel text, skipping", recall_id)
            continue
        records.append(record)

    log.info("recalls: built %d documents from %d listing items", len(records), len(items))
    return records
