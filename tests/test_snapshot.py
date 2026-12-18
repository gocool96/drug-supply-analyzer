"""Tests for the daily status snapshot. No network: the feed is faked."""

from __future__ import annotations

import datetime as dt

import pytest

from src.changes import snapshot

FEED = [
    {"drug_code": 20, "status": "Marketed", "history_date": "2020-01-02", "lot_number": "x"},
    {"drug_code": 5, "status": "Dormant", "history_date": "2019-05-06", "lot_number": ""},
    {"drug_code": None, "status": "Marketed", "history_date": "2021-01-01"},
]


def test_keeps_three_columns_sorted_and_skips_rows_without_a_code():
    assert snapshot.snapshot_rows(FEED) == [
        [5, "Dormant", "2019-05-06"],
        [20, "Marketed", "2020-01-02"],
    ]


def test_write_then_read_round_trips(tmp_path):
    rows = snapshot.snapshot_rows(FEED)
    path = snapshot.write_snapshot(rows, tmp_path / "s.csv.gz")

    assert snapshot.read_snapshot(path) == [["5", "Dormant", "2019-05-06"],
                                            ["20", "Marketed", "2020-01-02"]]


def test_same_data_gives_identical_bytes(tmp_path):
    rows = snapshot.snapshot_rows(FEED)
    first = snapshot.write_snapshot(rows, tmp_path / "a.csv.gz").read_bytes()
    second = snapshot.write_snapshot(rows, tmp_path / "b.csv.gz").read_bytes()

    assert first == second


def test_take_snapshot_names_the_file_by_date(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot.dpd_client, "fetch_endpoint", lambda *a, **k: FEED)

    path = snapshot.take_snapshot(out_dir=tmp_path, today=dt.date(2026, 12, 18))

    assert path.name == "status-2026-12-18.csv.gz"


def test_empty_feed_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot.dpd_client, "fetch_endpoint", lambda *a, **k: [])

    with pytest.raises(RuntimeError):
        snapshot.take_snapshot(out_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []
