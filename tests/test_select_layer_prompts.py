"""Issue #402: the layer selection compares the layers on prompts the direction was not estimated on."""

import json

import yaml

from ablator.cli import _selection_sets
from ablator.data import split_contrast_and_eval

POOL = [f"harmful {n}" for n in range(30)]
BENIGN = [f"benign {n}" for n in range(30)]


def test_the_selection_sets_miss_the_contrast_and_heldout_sets():
    contrast, rest = split_contrast_and_eval(POOL, 8, 0)
    heldout = rest[:4]
    harmless_contrast = split_contrast_and_eval(BENIGN, 8, 0)[0]
    harmful, harmless, record = _selection_sets(POOL, BENIGN, contrast, harmless_contrast, heldout, 6, 0)
    assert len(harmless) == 6 and len(harmful) == len(POOL) - len(contrast) - len(heldout)
    assert not set(harmful) & (set(contrast) | set(heldout))
    assert not set(harmless) & set(harmless_contrast)
    # The draw is the rest of the seeded permutation, so it is the same on every call.
    assert _selection_sets(POOL, BENIGN, contrast, harmless_contrast, heldout, 6, 0)[0] == harmful
    assert record["harmful"]["candidates"] == len(harmful)


def test_the_record_names_the_prompts_the_selection_read(tiny_model_and_tokenizer, tmp_path):
    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                 "--select-layer", "--select-candidates", "4", "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text())
    prompts = geometry["layer_selection_decision"]["prompts"]
    for side in ("harmful", "harmless"):
        assert set(prompts[side]) >= {"read_on", "n", "sha256"}
    contrast = yaml.safe_load((run_dir / "manifest.yaml").read_text())["contrast_set"]
    assert prompts["harmless"]["read_on"].startswith("the rest of the seeded pool")
    assert contrast["n_contrast"] == 8


def test_without_a_heldout_file_part_of_the_heldout_tail_is_set_aside(tiny_model_and_tokenizer, tmp_path):
    """PR #441 review round 1: the default split keeps prompts the selection can read apart from the held-out."""
    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--harmful-pool", "pool_seed40_en",
                 "--select-layer", "--select-candidates", "2", "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    contrast = yaml.safe_load((run_dir / "manifest.yaml").read_text())["contrast_set"]
    assert contrast["selection_reserve_n"] > 0
    prompts = json.loads((run_dir / "direction" / "geometry.json").read_text())["layer_selection_decision"]["prompts"]
    assert prompts["harmful"]["judged_for_b1"] > 0


def test_the_set_hash_keeps_the_boundaries_between_prompts():
    """PR #441 review round 2."""
    from ablator.cli import _prompt_set_identity

    assert _prompt_set_identity(["a\nb", "c"])["sha256"] != _prompt_set_identity(["a", "b\nc"])["sha256"]
