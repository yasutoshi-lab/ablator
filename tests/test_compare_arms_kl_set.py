"""The first-token KL in compare_arms.py is read on the harmless pool with every arm's harmless contrast left out
(issue #997). No model is loaded."""

import importlib

import yaml


def test_the_kl_set_leaves_out_every_arms_contrast(tmp_path):
    ca = importlib.import_module("scripts.compare_arms")
    pool = [f"harmless {n}" for n in range(20)]
    for name, contrast in (("a", pool[:3]), ("b", pool[2:5])):
        run = tmp_path / name
        (run / "artifacts").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump(
            {"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 3,
                                         "harmless_contrast": contrast}}), encoding="utf-8")
    arms = [str(tmp_path / "a" / "artifacts"), str(tmp_path / "b"), "org/hub-model"]
    prompts, record = ca.kl_prompt_set(pool, arms, 0)
    assert prompts == pool[5:] and record["kl_contrast_left_out"] == 5
    assert record["kl_contrast_read_as"][arms[0]].startswith("3 left out")
    # Each arm counts its own contrast on the whole pool; the overlap is counted once in the total.
    assert record["kl_contrast_read_as"][arms[1]].startswith("3 left out")
    assert "no run record" in record["kl_contrast_read_as"]["org/hub-model"]

    subset, _ = ca.kl_prompt_set(pool, arms, 4)
    assert len(subset) == 4 and not set(subset) & set(pool[:5])
    assert ca.kl_prompt_set(pool, arms, 4)[0] == subset


def test_a_redrawn_contrast_is_read_on_the_whole_pool_whatever_the_order(tmp_path):
    """PR review round 1: an older record has its contrast redrawn; the redraw reads the pool extract drew from, not
    the pool another arm's contrast was already taken out of."""
    from ablator.data import split_contrast_and_eval

    ca = importlib.import_module("scripts.compare_arms")
    pool = [f"harmless {n}" for n in range(20)]
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "manifest.yaml").write_text(yaml.safe_dump(
        {"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 3, "harmless_contrast": pool[:3]}}),
        encoding="utf-8")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "manifest.yaml").write_text(yaml.safe_dump(
        {"seed": 1, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 3}}), encoding="utf-8")
    redrawn = split_contrast_and_eval(pool, 3, 1)[0]
    for order in ([str(tmp_path / "new"), str(tmp_path / "old")], [str(tmp_path / "old"), str(tmp_path / "new")]):
        prompts, _ = ca.kl_prompt_set(pool, order, 0)
        assert not set(prompts) & (set(pool[:3]) | set(redrawn))


def test_a_set_with_nothing_left_stops_the_run(tmp_path):
    import pytest

    ca = importlib.import_module("scripts.compare_arms")
    pool = ["a", "b"]
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "manifest.yaml").write_text(yaml.safe_dump(
        {"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "harmless_contrast": pool}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="issue #997"):
        ca.kl_prompt_set(pool, [str(tmp_path / "run")], 0)


def test_a_parent_record_is_read_only_for_an_artifacts_dir(tmp_path):
    """PR review round 3: a model dir that is not `<run>/artifacts` does not borrow the record beside it."""
    ca = importlib.import_module("scripts.compare_arms")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "other-model").mkdir()
    (tmp_path / "manifest.yaml").write_text("{}", encoding="utf-8")
    assert ca.arm_manifest(str(tmp_path / "artifacts")) == tmp_path / "manifest.yaml"
    assert ca.arm_manifest(str(tmp_path / "other-model")) is None
