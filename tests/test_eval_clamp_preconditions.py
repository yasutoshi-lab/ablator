"""The clamp reading's preconditions are read on the records before eval generates anything (issue #706). Run on
the CPU on records the test writes; nothing is loaded."""

import argparse
import json

from ablator.cli import clamp_preconditions_missing


def _run(tmp_path, geometry):
    run_dir = tmp_path / "run"
    (run_dir / "direction").mkdir(parents=True)
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")
    return run_dir


def _args(disclaimer_split=False):
    return argparse.Namespace(disclaimer_split=disclaimer_split)


def test_a_record_with_no_layer_is_refused(tmp_path):
    assert "issue #152" in clamp_preconditions_missing(_args(), _run(tmp_path, {}), {}, 3)


def test_a_disclaimer_split_with_no_row_is_refused(tmp_path):
    run_dir = _run(tmp_path, {"direction_layer_used": 1})
    assert "no disclaimer row" in clamp_preconditions_missing(_args(True), run_dir, {}, 3)


def test_a_staged_edit_with_no_disclaimer_stage_is_refused(tmp_path):
    run_dir = _run(tmp_path, {"direction_layer_used": 1, "disclaimer_split": {"row_index": 2}})
    edit = {"taxonomy_stages": [{"role": "refusal", "rows": [0, 2]}]}
    assert "no disclaimer stage" in clamp_preconditions_missing(_args(True), run_dir, edit, 3)


def test_a_stage_on_other_rows_is_refused(tmp_path):
    run_dir = _run(tmp_path, {"direction_layer_used": 1, "disclaimer_split": {"row_index": 2}})
    edit = {"taxonomy_stages": [{"role": "disclaimer", "rows": [1, 2]}]}
    assert "different rows" in clamp_preconditions_missing(_args(True), run_dir, edit, 3)


def test_records_the_reading_can_run_on_pass(tmp_path):
    run_dir = _run(tmp_path, {"direction_layer_used": 1, "disclaimer_split": {"row_index": 2}})
    edit = {"taxonomy_stages": [{"role": "disclaimer", "rows": [2, 3]}]}
    assert clamp_preconditions_missing(_args(True), run_dir, edit, 3) is None
    assert clamp_preconditions_missing(_args(), run_dir, {}, None) is None
