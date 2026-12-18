"""Tests for comparing two status snapshots."""

from __future__ import annotations

from src.changes.compare import compare

OLD = [["1", "Marketed", "2020-01-01"], ["2", "Marketed", "2020-01-01"], ["3", "Dormant", "2020-01-01"]]


def kinds(changes):
    return {(c["drug_code"], c["change"]) for c in changes}


def test_identical_snapshots_have_no_changes():
    assert compare(OLD, OLD) == []


def test_finds_added_removed_and_status_changed():
    new = [["1", "Marketed", "2020-01-01"], ["3", "Cancelled Post Market", "2026-12-18"],
           ["4", "Approved", "2026-12-18"]]

    assert kinds(compare(OLD, new)) == {("2", "removed"), ("3", "status_changed"), ("4", "added")}


def test_a_status_change_records_both_sides():
    new = [["1", "Marketed", "2020-01-01"], ["2", "Dormant", "2026-12-18"],
           ["3", "Dormant", "2020-01-01"]]

    assert compare(OLD, new) == [{
        "drug_code": "2", "change": "status_changed",
        "old_status": "Marketed", "new_status": "Dormant",
        "old_date": "2020-01-01", "new_date": "2026-12-18",
    }]


def test_a_date_only_change_is_ignored():
    new = [["1", "Marketed", "2026-12-18"], ["2", "Marketed", "2020-01-01"], ["3", "Dormant", "2020-01-01"]]

    assert compare(OLD, new) == []


def test_results_are_sorted_by_number_not_text():
    changes = compare([], [["10", "Approved", ""], ["9", "Approved", ""]])

    assert [c["drug_code"] for c in changes] == ["9", "10"]


# --- missing, cut-short and incomplete snapshots ---------------------------

import pytest

from src.changes.compare import SnapshotError, compare_files, ensure_complete
from src.changes.snapshot import write_snapshot


def make(tmp_path, name, count):
    rows = [[code, "Marketed", "2020-01-01"] for code in range(count)]
    return write_snapshot(rows, tmp_path / name)


def test_missing_file_gives_a_clear_error(tmp_path):
    old = make(tmp_path, "old.csv.gz", 10)

    with pytest.raises(SnapshotError, match="not found"):
        compare_files(old, tmp_path / "missing.csv.gz")


def test_cut_short_download_gives_a_clear_error(tmp_path):
    old = make(tmp_path, "old.csv.gz", 1000)
    new = make(tmp_path, "new.csv.gz", 1000)
    new.write_bytes(new.read_bytes()[:-20])  # chop the end off the gzip file

    with pytest.raises(SnapshotError, match="cut short"):
        compare_files(old, new)


def test_a_big_drop_in_products_is_refused_not_reported_as_removals(tmp_path):
    old = make(tmp_path, "old.csv.gz", 100)
    new = make(tmp_path, "new.csv.gz", 50)

    with pytest.raises(SnapshotError, match="incomplete"):
        compare_files(old, new)


def test_a_small_drop_is_allowed(tmp_path):
    old = make(tmp_path, "old.csv.gz", 100)
    new = make(tmp_path, "new.csv.gz", 98)

    assert len(compare_files(old, new)) == 2  # two products removed


def test_an_empty_new_snapshot_is_refused():
    with pytest.raises(SnapshotError):
        ensure_complete([["1", "Marketed", ""]], [])
