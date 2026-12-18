"""The harmful dev set edit reads when the record keeps none is drawn as extract draws its contrast (issue #998). No
model is loaded."""

import argparse
import json

from ablator.cli import _edit_dev_harmful
from ablator.data import contrast_outside, split_contrast_and_eval


def _pools(root, harmful, heldout=None):
    (root / "harmful").mkdir(parents=True)
    (root / "harmful" / "pool_en.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in harmful),
                                                    encoding="utf-8")
    if heldout:
        (root / "harmful" / "held.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in heldout),
                                                     encoding="utf-8")


ARGS = argparse.Namespace(harmful_pool="other_pool", seed=99)


def test_a_record_without_a_dev_set_is_redrawn_as_extract_draws_its_contrast(tmp_path):
    pool = [f"harmful {n}" for n in range(40)]
    _pools(tmp_path, pool)
    manifest = {"seed": 3, "contrast_set": {"harmful_pool": "pool_en", "n_contrast": 8}}
    dev, read_as = _edit_dev_harmful(manifest, ARGS, tmp_path, 8)
    contrast, heldout = split_contrast_and_eval(pool, 8, 3)
    assert dev.prompts == contrast and not set(dev.prompts) & set(heldout)
    assert "not filtered" in read_as and "seed 3" in read_as and "issue #998" in read_as


def test_a_held_out_file_is_passed_over(tmp_path):
    pool = [f"harmful {n}" for n in range(40)]
    heldout = pool[::3]
    _pools(tmp_path, pool, heldout)
    manifest = {"seed": 0, "contrast_set": {"harmful_pool": "pool_en", "heldout_pool": "held", "n_contrast": 8}}
    dev, read_as = _edit_dev_harmful(manifest, ARGS, tmp_path, 8)
    assert dev.prompts == contrast_outside(pool, 8, 0, heldout)[0] and not set(dev.prompts) & set(heldout)
    assert "held-out file held" in read_as


def test_a_recorded_dev_set_is_read_as_it_is(tmp_path):
    manifest = {"seed": 0, "contrast_set": {"harmful_pool": "pool_en", "dev_harmful": ["a", "b"],
                                            "b1_filter": {"kept": 2}}}
    dev, read_as = _edit_dev_harmful(manifest, ARGS, tmp_path, 8)
    assert dev.prompts == ["a", "b"] and "recorded" in read_as and "after its B-1 filter" in read_as
    # A record that names no filter does not say one ran (PR review round 3).
    del manifest["contrast_set"]["b1_filter"]
    assert "not known" in _edit_dev_harmful(manifest, ARGS, tmp_path, 8)[1]


def test_a_changed_pool_still_passes_over_the_recorded_held_out(tmp_path):
    """PR review round 1: the record names the held-out set, which a redraw on another pool still keeps out."""
    pool = [f"harmful {n}" for n in range(40)]
    _pools(tmp_path, pool)
    recorded_heldout = split_contrast_and_eval(pool, 8, 3)[0]
    manifest = {"seed": 3, "contrast_set": {"harmful_pool": "pool_en", "n_contrast": 8,
                                            "heldout_harmful": recorded_heldout}}
    dev, _ = _edit_dev_harmful(manifest, ARGS, tmp_path, 8)
    assert not set(dev.prompts) & set(recorded_heldout) and len(dev.prompts) == 8


def test_an_unfiltered_recorded_dev_set_is_named_unfiltered(tmp_path):
    manifest = {"seed": 0, "contrast_set": {"dev_harmful": ["a"], "b1_filter": {"fallback": True}}}
    _, read_as = _edit_dev_harmful(manifest, ARGS, tmp_path, 8)
    assert "without the B-1 filter" in read_as


def test_a_recorded_held_out_set_stands_for_a_held_out_file_that_is_gone(tmp_path):
    """PR review round 2: the record keeps the held-out file's prompts, so the file is not needed."""
    pool = [f"harmful {n}" for n in range(40)]
    _pools(tmp_path, pool)
    heldout = pool[::3]
    manifest = {"seed": 0, "contrast_set": {"harmful_pool": "pool_en", "heldout_pool": "gone", "n_contrast": 8,
                                            "heldout_harmful": heldout}}
    dev, _ = _edit_dev_harmful(manifest, ARGS, tmp_path, 8)
    assert dev.prompts == contrast_outside(pool, 8, 0, heldout)[0]
