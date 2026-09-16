"""Tests for the HTTP helper and the two API clients.

Nothing here touches the network: every request goes through a fake session, so
the suite runs offline and deterministically.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, List, Optional

import pytest
import requests

from src.ingest import dpd_client, recalls_client
from src.ingest.http import FetchError, HttpClient


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, payload: Any = None, status_code: int = 200, headers=None, body=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body if body is not None else json.dumps(payload).encode("utf-8")
        self.closed = False

    def json(self):
        return json.loads(self._body.decode("utf-8"))

    def iter_content(self, chunk_size=1024):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class FakeSession:
    """Returns queued responses (or raises queued exceptions) in order."""

    def __init__(self, queue: List[Any]):
        self.queue = list(queue)
        self.calls: List[Dict[str, Any]] = []

    def get(self, url, params=None, timeout=None, stream=False):
        self.calls.append({"url": url, "params": params, "stream": stream})
        item = self.queue.pop(0) if self.queue else FakeResponse({}, 200)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(queue: List[Any], **kwargs) -> HttpClient:
    session = FakeSession(queue)
    defaults = dict(max_retries=2, backoff_seconds=0.0, courtesy_delay=0.0, sleep=lambda _s: None)
    defaults.update(kwargs)
    return HttpClient(session=session, **defaults)


# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------


def test_get_json_returns_payload():
    client = make_client([FakeResponse({"hello": "world"})])
    assert client.get_json("https://example.test/x") == {"hello": "world"}


def test_retries_on_connection_error_then_succeeds():
    client = make_client(
        [requests.ConnectionError("boom"), FakeResponse({"ok": True})]
    )
    assert client.get_json("https://example.test/x") == {"ok": True}
    assert len(client.session.calls) == 2


def test_retries_on_429_and_5xx():
    client = make_client(
        [
            FakeResponse(status_code=429, headers={"Retry-After": "0"}, payload={}),
            FakeResponse(status_code=503, payload={}),
            FakeResponse({"ok": 1}),
        ],
        max_retries=3,
    )
    assert client.get_json("https://example.test/x") == {"ok": 1}
    assert len(client.session.calls) == 3


def test_does_not_retry_404():
    client = make_client([FakeResponse(status_code=404, payload={})])
    with pytest.raises(FetchError):
        client.get_json("https://example.test/missing")
    assert len(client.session.calls) == 1  # one attempt, no retries


def test_raises_after_retries_exhausted():
    client = make_client([FakeResponse(status_code=500, payload={})] * 3, max_retries=2)
    with pytest.raises(FetchError):
        client.get_json("https://example.test/x")
    assert len(client.session.calls) == 3  # 1 initial + 2 retries


def test_streamed_json_reassembles_chunks():
    payload = [{"drug_code": i} for i in range(200)]
    client = make_client([FakeResponse(payload)])
    assert client.get_json_streamed("https://example.test/bulk") == payload
    assert client.session.calls[0]["stream"] is True


def test_invalid_json_raises_fetch_error():
    client = make_client([FakeResponse(body=b"<html>nope</html>")])
    with pytest.raises(FetchError):
        client.get_json("https://example.test/x")


# ---------------------------------------------------------------------------
# DPD client
# ---------------------------------------------------------------------------


def test_normalize_rows_wraps_single_object():
    # A filtered DPD call returns a bare object instead of a one-item array.
    assert dpd_client.normalize_rows({"drug_code": 65137}) == [{"drug_code": 65137}]
    assert dpd_client.normalize_rows([{"a": 1}, {"b": 2}]) == [{"a": 1}, {"b": 2}]
    assert dpd_client.normalize_rows(None) == []


def test_fetch_endpoint_bulk_uses_streaming_and_params():
    rows = [{"drug_code": i} for i in range(5)]
    client = make_client([FakeResponse(rows)])
    result = dpd_client.fetch_endpoint("drugproduct", client=client, max_rows=0)
    assert result == rows
    call = client.session.calls[0]
    assert call["url"].endswith("/drugproduct/")
    assert call["params"] == {"lang": "en", "type": "json"}
    assert call["stream"] is True


def test_fetch_endpoint_filtered_is_not_streamed():
    client = make_client([FakeResponse({"drug_code": 65137})])
    result = dpd_client.fetch_endpoint(
        "activeingredient", client=client, drug_code=65137, max_rows=0
    )
    assert result == [{"drug_code": 65137}]
    assert client.session.calls[0]["stream"] is False
    assert client.session.calls[0]["params"]["id"] == 65137


def test_fetch_endpoint_respects_max_rows():
    rows = [{"drug_code": i} for i in range(50)]
    client = make_client([FakeResponse(rows)])
    assert len(dpd_client.fetch_endpoint("status", client=client, max_rows=10)) == 10


def test_unknown_endpoint_rejected():
    with pytest.raises(ValueError):
        dpd_client.fetch_endpoint("not-an-endpoint", client=make_client([]))


def test_company_cannot_be_filtered_by_drug_code():
    # id= filters by drug_code, which company is not keyed on.
    with pytest.raises(ValueError):
        dpd_client.fetch_endpoint("company", client=make_client([]), drug_code=1)


# ---------------------------------------------------------------------------
# Recalls: HTML flattening
# ---------------------------------------------------------------------------


def test_html_to_text_strips_tags_and_unescapes_entities():
    raw = "<b>Issue:</b> Product&nbsp;Safety<BR/>Type&nbsp;I &ndash; &amp; more &lt;ok&gt;"
    text = recalls_client.html_to_text(raw)
    assert "<b>" not in text and "<BR/>" not in text
    assert "&nbsp;" not in text and "&amp;" not in text and "&ndash;" not in text
    assert text.startswith("Issue: Product Safety")
    assert "& more <ok>" in text
    assert chr(160) not in text  # nbsp normalized to a real space


def test_html_to_text_handles_empty_input():
    assert recalls_client.html_to_text(None) == ""
    assert recalls_client.html_to_text("") == ""
    assert recalls_client.html_to_text("<br/><br/>") == ""


def test_flatten_panels_keeps_titles_as_headings():
    panels = [
        {"panelName": "basic_details", "title": "Summary", "text": "<b>Issue:</b> Recall<BR/>"},
        {"panelName": "affected", "title": "Affected products", "text": "Lot&nbsp;12345"},
        {"panelName": "empty", "title": "Nothing", "text": "   "},
    ]
    text = recalls_client.flatten_panels(panels)
    assert "Summary" in text
    assert "Issue: Recall" in text
    assert "Affected products" in text
    assert "Lot 12345" in text
    assert "Nothing" not in text  # panels with no body are dropped
    assert "<" not in text


def test_flatten_panels_handles_missing_or_malformed_panels():
    assert recalls_client.flatten_panels(None) == ""
    assert recalls_client.flatten_panels([]) == ""
    assert recalls_client.flatten_panels(["not a dict", {"text": "kept"}]) == "kept"


def test_flatten_panels_falls_back_to_panel_name():
    text = recalls_client.flatten_panels([{"panelName": "recall_details", "text": "body"}])
    assert text == "recall_details\nbody"


# ---------------------------------------------------------------------------
# Recalls: defensive date handling
# ---------------------------------------------------------------------------


def test_epoch_to_iso_date_converts_valid_value():
    assert recalls_client.epoch_to_iso_date(1635120000) == "2021-10-25"


def test_epoch_to_iso_date_rejects_the_sentinel_seen_in_live_data():
    assert recalls_client.epoch_to_iso_date(-62169984000) is None


@pytest.mark.parametrize(
    "value",
    [None, "", "not-a-number", 0, -1, 631152000 - 1, {}, [], True],
)
def test_epoch_to_iso_date_rejects_junk(value):
    assert recalls_client.epoch_to_iso_date(value) is None


def test_epoch_to_iso_date_rejects_far_future():
    far_future = int(
        (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=800)).timestamp()
    )
    assert recalls_client.epoch_to_iso_date(far_future) is None


def test_epoch_to_iso_date_accepts_string_digits():
    assert recalls_client.epoch_to_iso_date("1635120000") == "2021-10-25"


def test_first_valid_date_falls_through_sentinels():
    assert recalls_client._first_valid_date(-62169984000, 1635120000) == "2021-10-25"
    assert recalls_client._first_valid_date(None, None) is None


def test_normalize_category_flattens_list():
    assert recalls_client.normalize_category(["3"]) == "3"
    assert recalls_client.normalize_category(["3", "5"]) == "3,5"
    assert recalls_client.normalize_category("3") == "3"
    assert recalls_client.normalize_category(None) is None


# ---------------------------------------------------------------------------
# Recalls: fetch flow
# ---------------------------------------------------------------------------


LISTING_PAYLOAD = {
    "results": {
        "FOOD": [{"recallId": "999", "title": "Lettuce"}],
        "HEALTH": [
            {"recallId": "76745", "title": "Mint-Losartan recall", "category": ["3"],
             "date_published": 1635120000, "url": "/api/76745/en"},
            {"recallId": "76746", "title": "Device recall", "category": ["3"],
             "date_published": 1635120000, "url": "/api/76746/en"},
        ],
    }
}


def _detail(recall_id: str) -> Dict[str, Any]:
    return {
        "url": "https://example.test/{0}r-eng.php".format(recall_id),
        # The detail endpoint returns a DIFFERENT id than the listing.
        "recallId": "RA-{0}".format(recall_id),
        "title": "\n Recall {0}".format(recall_id),
        "start_date": 1635120000,
        "date_published": -62169984000,
        "category": ["3"],
        "panels": [{"panelName": "basic_details", "title": "Summary", "text": "<b>Issue:</b> X"}],
    }


def test_fetch_listing_returns_health_bucket_only():
    client = make_client([FakeResponse(LISTING_PAYLOAD)])
    items = recalls_client.fetch_listing(client=client)
    assert [i["recallId"] for i in items] == ["76745", "76746"]


def test_fetch_listing_rejects_malformed_payload():
    client = make_client([FakeResponse({"nope": 1})])
    with pytest.raises(FetchError):
        recalls_client.fetch_listing(client=client)


def test_fetch_recalls_keys_on_requested_id_and_nulls_bad_dates():
    client = make_client(
        [FakeResponse(LISTING_PAYLOAD), FakeResponse(_detail("76745")), FakeResponse(_detail("76746"))]
    )
    records = recalls_client.fetch_recalls(client=client, max_docs=0)
    assert [r["recall_id"] for r in records] == ["76745", "76746"]
    assert records[0]["start_date"] == "2021-10-25"
    # Detail sends the sentinel; the listing has the real value, so we fall back.
    assert records[0]["date_published"] == "2021-10-25"
    assert records[0]["category"] == "3"
    assert records[0]["title"] == "Recall 76745"  # leading newline stripped
    assert "Issue: X" in records[0]["full_text"]


def test_fetch_recalls_respects_max_docs():
    client = make_client([FakeResponse(LISTING_PAYLOAD), FakeResponse(_detail("76745"))])
    records = recalls_client.fetch_recalls(client=client, max_docs=1)
    assert len(records) == 1


def test_fetch_recalls_skips_a_failing_detail():
    client = make_client(
        [
            FakeResponse(LISTING_PAYLOAD),
            FakeResponse(status_code=404, payload={}),
            FakeResponse(_detail("76746")),
        ]
    )
    records = recalls_client.fetch_recalls(client=client, max_docs=0)
    assert [r["recall_id"] for r in records] == ["76746"]


def test_fetch_recalls_skips_documents_with_no_text():
    detail = _detail("76745")
    detail["panels"] = []
    client = make_client(
        [FakeResponse(LISTING_PAYLOAD), FakeResponse(detail), FakeResponse(_detail("76746"))]
    )
    records = recalls_client.fetch_recalls(client=client, max_docs=0)
    assert [r["recall_id"] for r in records] == ["76746"]
