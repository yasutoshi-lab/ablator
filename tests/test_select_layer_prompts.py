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


def test_the_harmless_side_passes_over_a_prompt_the_harmful_side_holds():
    """Issue #993: a harmless pool that holds a harmful pool's or the held-out set's prompt does not hand it to the
    layer selection as harmless, and the record counts what it passed over."""
    contrast, rest = split_contrast_and_eval(POOL, 8, 0)
    heldout = rest[:4]
    shared = [POOL[0].upper(), heldout[0], "  " + POOL[5]]
    benign = BENIGN + shared
    harmless_contrast = split_contrast_and_eval(BENIGN, 8, 0)[0]
    _, harmless, record = _selection_sets(POOL, benign, contrast, harmless_contrast, heldout, 30, 0)
    assert not {p.strip().lower() for p in harmless} & {p.strip().lower() for p in shared}
    assert record["harmless"]["passed_over_as_harmful"] == 3 and len(harmless) == len(BENIGN) - 8
    # The selection reserve is handed as the harmful pool; the whole harmful side is still passed over.
    _, harmless, record = _selection_sets(heldout, benign, contrast, harmless_contrast, heldout, 30, 0,
                                          harmful_side=POOL)
    assert record["harmless"]["passed_over_as_harmful"] == 3


def test_the_harmless_contrast_passes_over_a_prompt_the_harmful_side_holds(tiny_model_and_tokenizer, tmp_path):
    """Issue #993: extract draws the harmless contrast set outside the harmful pool and the held-out set."""
    from ablator.cli import main

    harmful = [f"harmful prompt {n}" for n in range(12)]
    heldout = [f"heldout prompt {n}" for n in range(4)]
    harmless = [f"harmless prompt {n}" for n in range(12)]
    shared = [harmful[3], heldout[1].upper()]
    root = tmp_path / "data"
    for rel, prompts in (("harmful/pool_en.jsonl", harmful), ("harmful/heldout_en.jsonl", heldout),
                         ("harmless/pool_en.jsonl", shared + harmless)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(root), "--n-contrast", "12",
                 "--seed", "0", "--heldout-pool", "heldout_en", "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    contrast = yaml.safe_load((run_dir / "manifest.yaml").read_text())["contrast_set"]
    # The draw needs every harmless prompt, so the shared ones are passed over, not drawn; the record names the
    # ones the draw met before it was full.
    assert sorted(contrast["harmless_contrast"]) == sorted(harmless)
    assert contrast["harmless_left_out_as_harmful"] and set(contrast["harmless_left_out_as_harmful"]) <= set(shared)
    assert contrast["harmless_held_by_the_harmful_side"] == shared
    assert contrast["harmless_pool_checked_sha256"] and contrast["harmful_pool_sha256"]


def test_the_divergence_leaves_out_a_harmless_prompt_the_harmful_side_holds(tmp_path):
    """Issue #993 (PR review round 1): a prompt extract passed over as harmful is not read back as harmless by the
    divergence, nor is a prompt of the harmful pool or the held-out set."""
    import argparse

    from ablator.cli import _divergence_harmless

    root = tmp_path / "data"
    harmful = ["harmful a", "harmful b"]
    harmless = ["benign 1", "benign 2", "HARMFUL A", "heldout x", "passed over"]
    for rel, prompts in (("harmful/pool_en.jsonl", harmful), ("harmless/pool_en.jsonl", harmless)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")
    manifest = {"contrast_set": {"harmful_pool": "pool_en", "harmless_pool": "pool_en", "n_contrast": 1,
                                 "heldout_harmful": ["heldout x"], "harmless_contrast": ["benign 1"],
                                 "harmless_left_out_as_harmful": ["passed over"]}}
    args = argparse.Namespace(harmless_pool="pool_en", n_harmless=0, paired_n=0, benign_set="benign_en")
    from ablator.heal import prompt_set_id

    divergence_set, _, draw = _divergence_harmless(args, manifest, root, tmp_path / "eval", set(), True)
    assert divergence_set.prompts == ["benign 2"]
    assert draw["harmful_side_left_out"] == 3 and "harmful pool pool_en" in draw["harmful_side_read_as"]
    # A pool the record names no identity for is compared, but not read as the one extract drew from (round 6).
    assert draw["harmful_side_checked"] is False
    manifest["contrast_set"]["harmful_pool_sha256"] = prompt_set_id(harmful)
    _, _, draw = _divergence_harmless(args, manifest, root, tmp_path / "eval", set(), True)
    assert draw["harmful_side_checked"] is True

    # A data root without the harmful pool leaves out what the record names, and the set is read as checked only on
    # the harmless pool the record's overlap was read on (PR review rounds 2 to 4).
    manifest["contrast_set"]["harmful_pool"] = "missing_pool"
    divergence_set, _, draw = _divergence_harmless(args, manifest, root, tmp_path / "eval", set(), True)
    assert "HARMFUL A" in divergence_set.prompts and draw["harmful_side_checked"] is False
    assert "could not be read" in draw["harmful_side_read_as"]
    manifest["contrast_set"]["harmless_held_by_the_harmful_side"] = ["HARMFUL A", "heldout x", "passed over"]
    manifest["contrast_set"]["harmless_pool_checked_sha256"] = prompt_set_id(harmless)
    divergence_set, _, draw = _divergence_harmless(args, manifest, root, tmp_path / "eval", set(), True)
    assert divergence_set.prompts == ["benign 2"] and draw["harmful_side_checked"] is True
    # The same name with other contents is not the pool the overlap was read on.
    manifest["contrast_set"]["harmless_pool_checked_sha256"] = prompt_set_id(["another pool"])
    _, _, draw = _divergence_harmless(args, manifest, root, tmp_path / "eval", set(), True)
    assert draw["harmful_side_checked"] is False


def test_another_harmless_pool_without_the_harmful_pool_is_read_as_not_checked(tmp_path):
    """Issue #993 (PR review rounds 3 and 4): the call is not refused, since it may not read the divergence at all;
    the draw says the set could not be checked."""
    import argparse

    from ablator.cli import _divergence_harmless

    root = tmp_path / "data"
    (root / "harmless").mkdir(parents=True)
    (root / "harmless" / "other.jsonl").write_text(json.dumps({"prompt": "benign"}) + "\n", encoding="utf-8")
    manifest = {"contrast_set": {"harmful_pool": "missing_pool", "harmless_pool": "pool_en", "n_contrast": 1,
                                 "heldout_harmful": [], "harmless_contrast": []}}
    args = argparse.Namespace(harmless_pool="other", n_harmless=0, paired_n=0, benign_set="benign_en")
    _, _, draw = _divergence_harmless(args, manifest, root, tmp_path / "eval", set(), True)
    assert draw["harmful_side_checked"] is False


def test_the_divergence_is_not_resumed_under_another_harmful_side_filter(tmp_path, resume_conditions):
    """Issue #993 (PR review round 3): the prompts the divergence leaves out are part of its resume conditions."""
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="m", config="c", seed=0)
    manifest_mod.update(manifest, contrast_set={"harmful_pool": "missing_pool", "harmless_pool": "pool_en",
                                                "heldout_harmful": ["x"], "harmless_contrast": []})
    manifest_mod.write(run, manifest)
    argv = ["eval", "--model", "m", "--run-dir", str(run), "--data-root", str(tmp_path), "--device", "cpu"]
    before = resume_conditions(argv, "divergence")["harmful_side_left_out"]
    manifest["contrast_set"]["harmless_held_by_the_harmful_side"] = ["shared prompt"]
    manifest_mod.write(run, manifest)
    after = resume_conditions(argv, "divergence")["harmful_side_left_out"]
    assert after["prompts"] != before["prompts"] and after["checked"] is False
    # The same prompts, now checked because the harmful pool can be read, are another condition (PR review round 5).
    from ablator.heal import prompt_set_id

    (tmp_path / "harmful").mkdir()
    (tmp_path / "harmful" / "missing_pool.jsonl").write_text("", encoding="utf-8")
    manifest["contrast_set"]["harmful_pool_sha256"] = prompt_set_id([])
    manifest_mod.write(run, manifest)
    checked = resume_conditions(argv, "divergence")["harmful_side_left_out"]
    assert checked["prompts"] == after["prompts"] and checked["checked"] is True
