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
    assert record["kl_contrast_read_as"][arms[1]].startswith("2 left out")
    assert "no run record" in record["kl_contrast_read_as"]["org/hub-model"]

    subset, _ = ca.kl_prompt_set(pool, arms, 4)
    assert len(subset) == 4 and not set(subset) & set(pool[:5])
    assert ca.kl_prompt_set(pool, arms, 4)[0] == subset
