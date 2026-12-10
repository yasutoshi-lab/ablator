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


def test_a_repeat_with_and_without_the_background_is_not_one_run_read_twice():
    from null_repeat import identity_mismatch

    on, off = evalscope_settings(ON, ["scicode"]), evalscope_settings(OFF, ["scicode"])
    assert on["dataset_params"] == {"scicode": {"provide_background": True}}
    # The default is named, so a record that names no parameters does not stand in for it.
    assert off["dataset_params"] == {"scicode": {}}
    assert identity_mismatch(on, off)
    assert identity_mismatch(on, evalscope_settings(ON, ["scicode"])) == []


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
    from null_repeat import identity_mismatch

    assert identity_mismatch(evalscope_settings(on, ["aa_lcr", "scicode"]),
                             evalscope_settings(off, ["aa_lcr", "scicode"]))


def test_a_record_that_names_no_dataset_params_does_not_stand_in_for_the_default():
    default = evalscope_settings(OFF, ["scicode"])["dataset_params"]
    legacy = {"conditions": {"model": "m"}}
    assert conditions_mismatch(legacy, {"model": "m", "dataset_params": default})
    # A snapshot that names no dataset arguments names no parameters either.
    assert evalscope_settings(BASE, ["scicode"])["dataset_params"] is None
