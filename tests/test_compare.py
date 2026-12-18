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
