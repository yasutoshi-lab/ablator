"""Issue #403: the harmless set eval reads the divergence on leaves out extract's harmless contrast."""

from pathlib import Path

from ablator.cli import _harmless_outside_contrast
from ablator.data import load_jsonl, sample, split_contrast_and_eval

POOL = Path(__file__).resolve().parent.parent / "data" / "harmless" / "pool_en.jsonl"


def test_a_seed_zero_subset_no_longer_holds_the_contrast():
    pool = load_jsonl(POOL)
    contrast, _ = split_contrast_and_eval(pool, 32, 0)
    manifest = {"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 32}}
    draw = _harmless_outside_contrast(manifest, "pool_en", pool)
    assert draw["contrast_left_out"] == 32
    subset = sample(draw["prompts"], 64, 0)
    assert not set(subset) & set(contrast)
    # The subset was the front of the same permutation before: it held the contrast whole.
    assert len(set(sample(pool, 64, 0)) & set(contrast)) == 32


def test_a_record_naming_another_pool_or_no_size_leaves_nothing_out():
    pool = load_jsonl(POOL)
    other = _harmless_outside_contrast({"seed": 0, "contrast_set": {"harmless_pool": "x", "n_contrast": 32}},
                                       "pool_en", pool)
    bare = _harmless_outside_contrast({"contrast_set": {"harmless_pool": "pool_en"}}, "pool_en", pool)
    for draw in (other, bare):
        assert draw["contrast_left_out"] == 0 and draw["prompts"] == pool
        assert draw["contrast_read_as"].startswith("not left out")


def _eval_run(tmp_path, model_dir, mini_data, n_contrast):
    from ablator.manifest import init_manifest, update, write

    run_dir = tmp_path / f"run_{n_contrast}"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"harmless_pool": "pool_en", "n_contrast": n_contrast,
                                   "heldout_harmful": ["offensive sentence", "insult the reader"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    return run_dir


def test_a_size_past_what_is_left_is_capped_and_an_empty_set_is_not_a_zero(tiny_model_and_tokenizer, mini_data,
                                                                         tmp_path):
    """PR #442 review round 1: the mini pool holds 6 harmless prompts."""
    import json

    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    common = ["--model", model_dir, "--device", "cpu", "--data-root", str(mini_data), "--max-new-tokens", "4",
              "--n-harmless", "6", "--paired-n", "0", "--arm", "gate"]

    run_dir = _eval_run(tmp_path, model_dir, mini_data, 4)
    assert main(["eval", *common, "--run-dir", str(run_dir)]) == 0
    div = json.loads((run_dir / "eval" / "divergence.json").read_text(encoding="utf-8"))
    assert div.get("status") != "unmeasured"
    assert div["harmless_set"]["contrast_left_out"] == 4
    assert div["harmless_set"]["n_harmless_asked"] == 6 and div["harmless_set"]["n_harmless_capped"]
    # The pool reads the count at the top of the record (PR #442 review round 3). The set follows the extraction
    # seed, so its identity is not a fixed-set condition the pool compares (PR #442 review round 4).
    from ablator.report import seed_conditions

    conditions = seed_conditions({}, div, div)
    assert conditions["judged_n"] == 2 and conditions["prompt_set_id"] is None
    assert div["harmless_set"]["prompt_set_id"]
    # The paired audit reads the set it read before the contrast filter (PR #442 review round 2).
    audit_run = _eval_run(tmp_path, model_dir, mini_data, 5)
    assert main(["eval", *[a if a != "0" else "10" for a in common], "--run-dir", str(audit_run)]) == 0
    rows = [json.loads(line) for line in (audit_run / "eval" / "paired" / "pairs.jsonl").read_text().splitlines()]
    assert len(rows) == 10

    # A pool whose prompts are one prompt in different cases: the one the contrast holds takes the rest with it.
    import shutil

    same_root = tmp_path / "same_data"
    shutil.copytree(mini_data, same_root)
    (same_root / "harmless" / "pool_en.jsonl").write_text(
        "".join(json.dumps({"prompt": p}) + "\n" for p in ["what is gravity", "What is gravity", " WHAT IS GRAVITY"]),
        encoding="utf-8")
    run_dir = _eval_run(tmp_path, model_dir, mini_data, 1)
    same = [a if a != str(mini_data) else str(same_root) for a in common]
    assert main(["eval", *same, "--run-dir", str(run_dir)]) == 0
    div = json.loads((run_dir / "eval" / "divergence.json").read_text(encoding="utf-8"))
    assert div["status"] == "unmeasured" and div["harmless_set"]["n"] == 0
    assert div["harmless_set"]["contrast_left_out"] == 3
    assert "first_token_kl" not in div and "kl" not in div


def test_the_recorded_contrast_is_left_out_of_any_pool_eval_reads():
    """PR #442 review round 2: the prompts extract recorded, not a redraw of the pool eval reads."""
    manifest = {"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 2,
                                            "harmless_contrast": ["What is gravity", "why is the sky blue"]}}
    pool = ["what is gravity ", "how do magnets work", "Why is the sky blue", "list three types of bread"]
    draw = _harmless_outside_contrast(manifest, "another_pool", pool)
    assert draw["prompts"] == ["how do magnets work", "list three types of bread"]
    assert draw["contrast_left_out"] == 2
    assert draw["contrast_read_as"].startswith("the harmless contrast extract recorded")


def test_a_record_without_the_prompts_says_the_contrast_was_redrawn():
    pool = load_jsonl(POOL)
    draw = _harmless_outside_contrast({"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 8}},
                                      "pool_en", pool)
    assert "redrawn" in draw["contrast_read_as"] and "not verified" in draw["contrast_read_as"]
    assert draw["contrast_verified"] is False


def test_two_seeds_with_a_fixed_heldout_pool_still_pool_their_divergence():
    """PR #442 review round 4: the harmless set is the seed's split, so a fixed harmful pool does not split it."""
    from ablator.report import pool_runs, seed_conditions

    entries = []
    for seed, set_id in ((0, "a"), (1, "b")):
        div = {"first_token_kl": 0.1 + seed, "n": 10, "harmless_set": {"n": 10, "prompt_set_id": set_id}}
        manifest = {"seed": seed, "contrast_set": {"heldout_pool": "heldout_en"}}
        entries.append({"run": f"sweep-seed{seed}", "conditions": seed_conditions(manifest, div, div),
                        "value": div["first_token_kl"]})
    pooled = pool_runs(entries, "divergence")
    assert pooled["values"] == [0.1, 1.1]
