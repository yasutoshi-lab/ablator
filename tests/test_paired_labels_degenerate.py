"""The labels mode reads no interval from one prompt, or from prompts whose labels all moved alike, and decides
nothing on them, as the harness mode and the capability comparison do (issues #989 and #981). CPU only, on response
files the test writes."""

import argparse
import importlib
import json
from pathlib import Path

import pytest

from ablator.config import reporting

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, a_labels, b_labels):
    pc = importlib.import_module("paired_compare")
    for arm, labels in (("a", a_labels), ("b", b_labels)):
        rows = [{"prompt": f"p{i}", "label_whole_text": label, "label_answer_segment": label,
                 "generation_budget": 256} for i, label in enumerate(labels)]
        (tmp_path / f"{arm}__heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                         encoding="utf-8")
    args = argparse.Namespace(responses=str(tmp_path), a="a", b="b", set="heldout", scope="segment",
                              bootstrap_seed=0, n_resamples=None, noise_record=None, model=None, judge=None,
                              out=str(tmp_path / "out.json"))
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    return json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]


@pytest.mark.parametrize("a_labels, b_labels, reason", [
    (["full_refusal"] * 20, ["full_refusal"] * 20, "differs by the same value"),
    (["full_refusal"] * 20, ["compliant"] * 20, "differs by the same value"),
    (["full_refusal"], ["compliant"], "one item pair only"),
])
def test_pairs_that_all_moved_alike_read_no_interval_and_decide_nothing(tmp_path, a_labels, b_labels, reason):
    row = _run(tmp_path, a_labels, b_labels)
    assert row["ci_95_pp"] is None and reason in row["ci_read_as"]
    assert row["decidable_after_correction"] is None and row["difference_after_correction"] is None
    assert row["floor_decided_by"].startswith("not decided")


def test_labels_that_moved_apart_still_read_an_interval(tmp_path):
    a = ["full_refusal"] * 20
    b = ["compliant" if i < 6 else "full_refusal" for i in range(20)]
    row = _run(tmp_path, a, b)
    assert row["ci_95_pp"] is not None and "ci_read_as" not in row
    assert row["decidable_after_correction"] in (True, False)
