"""An item whose input tokens the harness did not name is not read as fitting the context (issue #577)."""

from __future__ import annotations

from ablator.evaluate.capability import context_check


def test_items_without_input_tokens_keep_the_run_from_reading_as_fitted():
    items = {"a": {"item_id": "a", "input_tokens": 1000}, "b": {"item_id": "b"}, "c": {"item_id": "c"}}
    record = context_check(items, 4096, 1024)
    assert record["status"] != "fits"
    assert record["status"].startswith("partially checked")
    assert record["items_without_input_tokens"] == ["b", "c"]
    assert record["items_that_do_not_fit"] == []


def test_an_item_that_does_not_fit_decides_the_status_over_unchecked_ones():
    items = {"a": {"item_id": "a", "input_tokens": 4000}, "b": {"item_id": "b"}}
    record = context_check(items, 4096, 1024)
    assert record["status"] == "does not fit"
    assert record["items_that_do_not_fit"] == ["a"]
    assert record["items_without_input_tokens"] == ["b"]


def test_every_item_named_and_fitting_reads_as_fitted():
    items = {"a": {"item_id": "a", "input_tokens": 1000}, "b": {"item_id": "b", "input_tokens": 2000}}
    record = context_check(items, 4096, 1024)
    assert record["status"] == "fits"
    assert record["items_without_input_tokens"] == []
