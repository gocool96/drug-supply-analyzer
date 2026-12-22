"""Tests for the changes report. A small changes file is written by hand."""

from __future__ import annotations

from src.changes import report
from src.changes.daily import merge_changes


def change(code, kind, old, new):
    return {"drug_code": code, "change": kind, "old_status": old, "new_status": new,
            "old_date": "", "new_date": ""}


def test_counts_per_day_kind_and_status(tmp_path):
    path = tmp_path / "changes.csv"
    merge_changes(path, "2026-12-19", [
        change("1", "added", "", "Approved"),
        change("2", "added", "", "Approved"),
        change("3", "status_changed", "Approved", "Marketed"),
    ])
    merge_changes(path, "2026-12-20", [change("4", "status_changed", "Marketed", "Dormant")])
    assert report.changes_per_day_by_status(path) == [
        ("2026-12-19", "added", "Approved", 2),
        ("2026-12-19", "status_changed", "Marketed", 1),
        ("2026-12-20", "status_changed", "Dormant", 1),
    ]


def test_removed_product_uses_its_old_status(tmp_path):
    path = tmp_path / "changes.csv"
    merge_changes(path, "2026-12-19", [change("9", "removed", "Cancelled Post Market", "")])
    assert report.changes_per_day_by_status(path) == [
        ("2026-12-19", "removed", "Cancelled Post Market", 1)]


def test_missing_file_gives_no_rows(tmp_path):
    assert report.changes_per_day_by_status(tmp_path / "nothing.csv") == []


def test_days_with_no_changes_are_absent(tmp_path):
    path = tmp_path / "changes.csv"
    merge_changes(path, "2026-12-19", [change("1", "added", "", "Approved")])
    merge_changes(path, "2026-12-21", [])
    assert [row[0] for row in report.changes_per_day_by_status(path)] == ["2026-12-19"]
