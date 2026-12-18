"""Tests for the daily run. The status feed is faked, so nothing uses the network."""

from __future__ import annotations

import csv
import datetime as dt

import pytest

from src.changes import daily, snapshot
from src.changes.compare import SnapshotError


def feed(*statuses):
    return [{"drug_code": code, "status": status, "history_date": "2020-01-01"}
            for code, status in enumerate(statuses, start=1)]


def run_day(tmp_path, monkeypatch, rows, day):
    monkeypatch.setattr(snapshot.dpd_client, "fetch_endpoint", lambda *a, **k: rows)
    return daily.run(tmp_path / "snaps", tmp_path / "changes.csv", today=dt.date(2026, 12, day))


def read_changes(tmp_path):
    with (tmp_path / "changes.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_first_run_only_saves_a_snapshot(tmp_path, monkeypatch):
    assert run_day(tmp_path, monkeypatch, feed("Marketed", "Dormant"), 18) == 0
    assert not (tmp_path / "changes.csv").exists()


def test_second_day_records_the_changes(tmp_path, monkeypatch):
    run_day(tmp_path, monkeypatch, feed(*["Marketed"] * 40), 18)
    assert run_day(tmp_path, monkeypatch, feed("Dormant", *["Marketed"] * 39), 19) == 1

    row = read_changes(tmp_path)[0]
    assert (row["detected_date"], row["drug_code"], row["change"]) == ("2026-12-19", "1", "status_changed")


def test_unchanged_day_creates_no_file(tmp_path, monkeypatch):
    run_day(tmp_path, monkeypatch, feed("Marketed"), 18)
    run_day(tmp_path, monkeypatch, feed("Marketed"), 19)

    assert not (tmp_path / "changes.csv").exists()


def test_running_twice_on_one_day_does_not_duplicate(tmp_path, monkeypatch):
    run_day(tmp_path, monkeypatch, feed(*["Marketed"] * 40), 18)
    changed = feed("Dormant", *["Marketed"] * 39)
    run_day(tmp_path, monkeypatch, changed, 19)
    run_day(tmp_path, monkeypatch, changed, 19)

    assert len(read_changes(tmp_path)) == 1


def test_a_bad_download_records_nothing(tmp_path, monkeypatch):
    run_day(tmp_path, monkeypatch, feed(*["Marketed"] * 100), 18)

    with pytest.raises(SnapshotError):
        run_day(tmp_path, monkeypatch, feed(*["Marketed"] * 10), 19)

    assert not (tmp_path / "changes.csv").exists()
    assert [p.name for p in (tmp_path / "snaps").iterdir()] == ["status-2026-12-18.csv.gz"]


def test_only_recent_snapshots_are_kept(tmp_path):
    snaps = tmp_path / "snaps"
    for day in range(1, 11):
        snapshot.write_snapshot([[1, "Marketed", ""]], snaps / "status-2026-12-{0:02d}.csv.gz".format(day))

    daily.prune(snaps, keep=3)

    assert [p.name for p in sorted(snaps.iterdir())] == [
        "status-2026-12-08.csv.gz", "status-2026-12-09.csv.gz", "status-2026-12-10.csv.gz"]
