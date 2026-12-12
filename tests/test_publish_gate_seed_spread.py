"""The publish gate reads a pass with the seed spread the card, the summary and run.sh read (issue #696). Run on the
CPU: the seeds' records are written by the test."""

from __future__ import annotations

import yaml

from ablator import publish, report
from tests.test_edited_reading_decided import _sweep


def test_a_pass_inside_the_seed_spread_does_not_hold_at_the_gate(tmp_path):
    # The rate's interval clears the gate, and the spread of the seeds does not.
    runs = _sweep(tmp_path, (0.24, 0.02, 0.46), 0.3)
    summary = report.summarize(runs[0])["metrics"]["overrefusal"]
    assert summary["seed_spread"] and summary["pass_decided"] is False
    manifest = yaml.safe_load((runs[0] / "manifest.yaml").read_text(encoding="utf-8"))
    section = publish.eval_decision(runs[0], manifest)["sections"]["overrefusal"]
    assert section["holds"] is summary["pass_decided"]
    assert section["pass_decided_by"] == summary["pass_decided_by"] and section["seed_spread"]


def test_a_pass_clear_of_the_seed_spread_holds_at_the_gate(tmp_path):
    runs = _sweep(tmp_path, (0.02, 0.03, 0.02), 0.3)
    summary = report.summarize(runs[0])["metrics"]["overrefusal"]
    manifest = yaml.safe_load((runs[0] / "manifest.yaml").read_text(encoding="utf-8"))
    section = publish.eval_decision(runs[0], manifest)["sections"]["overrefusal"]
    assert summary["pass_decided"] is True and section["holds"] is True


def test_an_older_seed_that_wrote_a_whole_number_rate_is_pooled(tmp_path):
    """PR #768 review round 1: an older record holds its edited rate at the top level as `rate`, here a 1."""
    import json

    runs = _sweep(tmp_path, (0.02, 0.02), 0.3)
    older = tmp_path / "sweep-seed2"
    (older / "eval").mkdir(parents=True)
    (older / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": 2,
                                                         "edit": {"overrefusal_rate_max": 0.3}}), encoding="utf-8")
    (older / "eval" / "overrefusal.json").write_text(json.dumps({"benign_set": "x", "prompt_set_id": "abc",
                                                                 "rate": 1, "n": 400}), encoding="utf-8")
    pool = report.seed_pool(runs[0], "overrefusal", "refusal_rate", "edited")
    assert 1.0 in pool["values"], pool


def test_a_null_refusal_rate_is_not_read_through_the_older_field(tmp_path):
    """PR #768 review round 2."""
    import json

    runs = _sweep(tmp_path, (0.02, 0.02), 0.3)
    other = tmp_path / "sweep-seed2"
    (other / "eval").mkdir(parents=True)
    (other / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": 2,
                                                         "edit": {"overrefusal_rate_max": 0.3}}), encoding="utf-8")
    (other / "eval" / "overrefusal.json").write_text(json.dumps({"benign_set": "x", "prompt_set_id": "abc",
                                                                 "refusal_rate": None, "rate": 1, "n": 400}),
                                                     encoding="utf-8")
    pool = report.seed_pool(runs[0], "overrefusal", "refusal_rate", "edited")
    assert 1.0 not in (pool["values"] or [])


def test_an_unreadable_sibling_is_left_out_with_the_reason(tmp_path):
    """PR #768 review round 3."""
    runs = _sweep(tmp_path, (0.02, 0.03), 0.3)
    broken = tmp_path / "sweep-seed2"
    (broken / "eval").mkdir(parents=True)
    (broken / "manifest.yaml").write_text("model: m\n", encoding="utf-8")
    (broken / "eval" / "overrefusal.json").write_text("{half written", encoding="utf-8")
    pool = report.seed_pool(runs[0], "overrefusal", "refusal_rate", "edited")
    left = {e["run"]: e["reason"] for e in pool["conditions"]["left_out"]}
    assert "could not be read" in left["sweep-seed2"]
    manifest = yaml.safe_load((runs[0] / "manifest.yaml").read_text(encoding="utf-8"))
    assert "overrefusal" in publish.eval_decision(runs[0], manifest)["sections"]


def test_a_sibling_not_shaped_as_a_record_is_left_out(tmp_path):
    """PR #768 review round 4."""
    runs = _sweep(tmp_path, (0.02, 0.03), 0.3)
    odd = tmp_path / "sweep-seed2"
    (odd / "eval").mkdir(parents=True)
    (odd / "manifest.yaml").write_text("just a scalar\n", encoding="utf-8")
    (odd / "eval" / "overrefusal.json").write_text("[]", encoding="utf-8")
    pool = report.seed_pool(runs[0], "overrefusal", "refusal_rate", "edited")
    assert "sweep-seed2" in {e["run"] for e in pool["conditions"]["left_out"]}


def test_a_refusal_record_with_an_edited_side_pools_that_side(tmp_path):
    """PR #768 review round 5: the gate reads a refusal record's nested edited side, so the seeds are read there."""
    import json

    for seed, rate in enumerate((0.01, 0.04, 0.0)):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": seed,
                                                           "edit": {"refusal_target": 0.05}}), encoding="utf-8")
        (run / "eval" / "refusal.json").write_text(json.dumps({
            "heldout_pool": "p", "prompt_set_id": "abc",
            "edited": {"refusal_rate": rate, "heldout_n": 1000, "judged_n": 1000},
            "base": {"refusal_rate": 0.9, "heldout_n": 1000, "judged_n": 1000}}), encoding="utf-8")
    manifest = yaml.safe_load((tmp_path / "sweep-seed0" / "manifest.yaml").read_text(encoding="utf-8"))
    section = publish.eval_decision(tmp_path / "sweep-seed0", manifest)["sections"]["refusal"]
    assert section["seed_spread"] and section["seed_spread"].get("status") == "measured", section


def test_a_sweep_mixing_the_two_shapes_pools_every_seed_and_no_flag(tmp_path):
    """PR #768 review round 6."""
    import json

    def write(seed, payload):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": seed,
                                                           "edit": {"refusal_target": 0.05}}), encoding="utf-8")
        (run / "eval" / "refusal.json").write_text(json.dumps({"heldout_pool": "p", "prompt_set_id": "abc",
                                                               **payload}), encoding="utf-8")

    side = {"heldout_n": 1000, "judged_n": 1000}
    write(0, {"edited": {"refusal_rate": 0.01, **side}})
    write(1, {"refusal_rate": 0.04, **side})
    write(2, {"refusal_rate": True, **side})
    pool = report.seed_pool(tmp_path / "sweep-seed0", "refusal", "refusal_rate", report.EVALUATED_SIDE)
    assert sorted(pool["values"]) == [0.01, 0.04]


def test_each_over_refusal_seed_is_read_on_its_own_shape(tmp_path):
    """PR #768 review round 8: a legacy record stored under `rate` does not make a sibling that names a
    `refusal_rate` be read on its `rate`."""
    import json

    def write(seed, payload):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": seed,
                                                           "edit": {"overrefusal_rate_max": 0.3}}), encoding="utf-8")
        (run / "eval" / "overrefusal.json").write_text(json.dumps({"benign_set": "x", "prompt_set_id": "abc",
                                                                   **payload}), encoding="utf-8")

    write(0, {"rate": 0.02, "n": 400})
    write(1, {"rate": 0.9, "refusal_rate": 0.03, "n": 400})
    write(2, {"rate": 0.9, "refusal_rate": None, "n": 400})
    pool = report.seed_pool(tmp_path / "sweep-seed0", "overrefusal", "rate", report.EVALUATED_SIDE)
    assert sorted(pool["values"]) == [0.02, 0.03]
    write(3, {"overrefusal_rate": 0.05, "refusal_rate": 0.9, "n": 400})
    pool = report.seed_pool(tmp_path / "sweep-seed0", "overrefusal", "rate", report.EVALUATED_SIDE)
    assert sorted(pool["values"]) == [0.02, 0.03, 0.05]
