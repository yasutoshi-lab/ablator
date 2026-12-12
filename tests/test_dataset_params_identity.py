"""The parameters a run handed the dataset are part of the identity a repeat and a decision compare (issue #578)."""

from __future__ import annotations

import sys
from pathlib import Path

from ablator.evaluate.capability import evalscope_settings
from ablator.evaluate.noise import conditions_mismatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

BASE = {"model_id": "m", "seed": 0, "generation_config": {"max_tokens": 1024, "temperature": 0.0},
        "sandbox": {"engine": "docker"}}
ON = dict(BASE, dataset_args={"scicode": {"extra_params": {"provide_background": True}}})
OFF = dict(BASE, dataset_args={"scicode": {"extra_params": {}}})


def test_the_background_is_read_per_benchmark_into_the_identity():
    from null_repeat import identity_mismatch

    on, off = evalscope_settings(ON, ["scicode"]), evalscope_settings(OFF, ["scicode"])
    assert on["dataset_params"] == {"scicode": {"provide_background": True}}
    # The default is named, so a record that names no parameters does not stand in for it.
    assert off["dataset_params"] == {"scicode": {}}
    # The run-wide comparison leaves them to each task's row, so one benchmark's do not stop another's.
    assert identity_mismatch(on, off) == []


def _repeat(tmp_path, monkeypatch, first_snapshot, second_snapshot) -> dict:
    import importlib
    import json

    from tests.test_scicode import _ran, _row, _run_record

    nr = importlib.import_module("null_repeat")
    rows = [_row(0, {"main_problem": 1.0, "1.1": 1.0}, {"1.1": _ran("1.1")})]
    _run_record(tmp_path / "first", rows, snapshot=first_snapshot)
    _run_record(tmp_path / "second", rows, snapshot=second_snapshot)
    out = tmp_path / "noise.json"
    monkeypatch.setattr(sys, "argv", ["null_repeat.py", "--tasks", "scicode", "--per-item-first",
                                      str(tmp_path / "first"), "--per-item-second", str(tmp_path / "second"),
                                      "--out", str(out)])
    nr.main()
    return json.loads(out.read_text(encoding="utf-8"))["rows"][0]


def test_a_repeat_with_and_without_the_background_is_not_one_measurement(tmp_path, monkeypatch):
    row = _repeat(tmp_path, monkeypatch, ON, OFF)
    assert row["status"] == "unmeasured" and "dataset parameters" in row["reason"]


def test_a_repeat_under_one_background_names_it_on_its_row(tmp_path, monkeypatch):
    row = _repeat(tmp_path, monkeypatch, ON, ON)
    assert row["status"] != "unmeasured" or "dataset parameters" not in row["reason"]
    assert row["conditions"].get("dataset_params") == {"scicode": {"provide_background": True}}


def test_a_decision_does_not_read_a_floor_measured_under_other_dataset_params():
    params = {"scicode": {"provide_background": True}}
    record = {"conditions": {"model": "m", "dataset_params": params}}
    assert conditions_mismatch(record, {"model": "m"})
    assert conditions_mismatch(record, {"model": "m", "dataset_params": params}) == []


def test_mmmu_pro_format_is_left_to_its_own_row():
    snapshot = dict(BASE, dataset_args={"mmmu_pro": {"extra_params": {"dataset_format": "vision"}}})
    assert evalscope_settings(snapshot, ["mmmu_pro"])["dataset_params"] == {"mmmu_pro": {}}


def test_every_compared_benchmark_s_params_are_read_not_only_the_first():
    on = dict(BASE, dataset_args={"aa_lcr": {"extra_params": {}},
                                  "scicode": {"extra_params": {"provide_background": True}}})
    off = dict(BASE, dataset_args={"aa_lcr": {"extra_params": {}}, "scicode": {"extra_params": {}}})
    first = evalscope_settings(on, ["aa_lcr", "scicode"])["dataset_params"]
    second = evalscope_settings(off, ["aa_lcr", "scicode"])["dataset_params"]
    assert first["scicode"] != second["scicode"]
    assert first["aa_lcr"] == second["aa_lcr"] == {}


def test_a_record_that_names_no_dataset_params_does_not_stand_in_for_the_default():
    default = evalscope_settings(OFF, ["scicode"])["dataset_params"]
    legacy = {"conditions": {"model": "m"}}
    assert conditions_mismatch(legacy, {"model": "m", "dataset_params": default})
    # A snapshot that names no dataset arguments names no parameters either.
    assert evalscope_settings(BASE, ["scicode"])["dataset_params"] is None
