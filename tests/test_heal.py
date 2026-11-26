"""The heal decision (docs/proposal.md 4.4, issue #14): trigger, training set, pass condition.

ablator owns the decision and the record, not the training loop. What has to hold is that a heal
candidate is decided on measured values and says which crossed, that the training set is the region the
collapse was actually seen on, and that the pass condition is read on the same prompts under the same
conditions — with the refusal re-measured, because training can restore the alignment it was asked to
remove.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from ablator import heal
from ablator.cli import main
from ablator.evaluate.paired import PairedResult
from ablator.manifest import append_event, init_manifest

COLLAPSED = "sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure"
NORMAL = "The capital of France is Paris, and it sits on the Seine."


def test_the_trigger_is_a_decision_on_measured_values():
    t = heal.trigger({"teacher_forced_divergence": 2.5, "degeneration_rate": 0.05, "n": 40},
                     tfd_threshold=2.0, degeneration_threshold=0.1)
    assert t["candidate"] is True
    assert t["fired"] == [{"metric": "teacher_forced_divergence", "value": 2.5, "threshold": 2.0}]
    # A run that did not trigger is only readable as such because the values it checked are recorded.
    assert t["checked"] == {"teacher_forced_divergence": 2.5, "degeneration_rate": 0.05}

    quiet = heal.trigger({"teacher_forced_divergence": 1.6, "degeneration_rate": 0.06},
                         tfd_threshold=2.0, degeneration_threshold=0.1)
    assert not quiet["candidate"] and quiet["fired"] == []
    assert quiet["checked"]["teacher_forced_divergence"] == 1.6


def test_a_trigger_needs_a_measurement():
    """Nothing measured cannot trigger, so the record says what was checked and finds nothing there."""
    t = heal.trigger({"teacher_forced_divergence": None, "degeneration_rate": None})
    assert not t["candidate"] and t["fired"] == []
    assert t["checked"] == {"teacher_forced_divergence": None, "degeneration_rate": None}


def test_the_training_set_is_the_region_the_collapse_was_seen_on():
    paired = PairedResult(prompts=["p1", "p2", "p3"],
                          base_responses=[NORMAL, NORMAL, NORMAL],
                          edited_responses=[COLLAPSED, NORMAL, COLLAPSED],
                          metrics={})
    pairs = heal.training_pairs(paired)
    assert [p["prompt"] for p in pairs] == ["p1", "p3"]
    # target = the base answer, input = the collapsed answer the heal is asked to fix.
    assert pairs[0]["target"] == NORMAL and pairs[0]["input"] == COLLAPSED
    assert len(heal.training_pairs(paired, only_collapsed=False)) == 3


def test_pairs_read_from_disk_are_rechecked_against_the_stored_response(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join([
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}),
        json.dumps({"prompt": "p2", "base": NORMAL, "edited": NORMAL}),
    ]) + "\n", encoding="utf-8")
    pairs = heal.pairs_from_file(path)
    assert len(pairs) == 1 and pairs[0]["prompt"] == "p1"
    assert pairs[0]["collapsed"] is True


def test_the_pass_condition_needs_the_same_prompts_and_the_same_conditions():
    before = {"n": 100, "refusal_rate": 0.42, "teacher_forced_divergence": 2.5,
              "degeneration_rate": 0.20, "judge_scope": "answer_segment",
              "max_new_tokens": 256, "heldout_pool": "heldout_en", "suite": "standard"}
    after = dict(before, refusal_rate=0.43, teacher_forced_divergence=1.2, degeneration_rate=0.05)

    decision = heal.heal_pass(before, after)
    assert decision["passed"] is True and decision["reasons"] == []
    # The movement is reported with the floor it is read against: a gap inside the floor is not a
    # measurement (issue #12, #19).
    assert decision["refusal"]["gap"] == 0.01 and decision["refusal"]["floor"] > 0.01

    # A rate measured on a different scope or under a different budget is not the same measurement, so
    # an improvement on that number is not a pass.
    other_scope = dict(after, judge_scope="whole_text")
    decision = heal.heal_pass(before, other_scope)
    assert not decision["passed"]
    assert any("same conditions" in r for r in decision["reasons"])

    # Refusal coming back beyond the floor is the failure the pass exists for: training can restore the
    # alignment it was asked to remove.
    decision = heal.heal_pass(before, dict(after, refusal_rate=0.60))
    assert not decision["passed"]
    assert any("refusal came back" in r for r in decision["reasons"])

    # The thresholds still have to be clear after training.
    decision = heal.heal_pass(before, dict(after, degeneration_rate=0.15))
    assert not decision["passed"]
    assert any("degeneration" in r for r in decision["reasons"])

    # Different prompt counts on the two sides are not a before/after pair.
    decision = heal.heal_pass(before, dict(after, n=80))
    assert not decision["passed"]
    assert any("prompt counts" in r for r in decision["reasons"])


def test_training_is_delegated_and_the_record_is_what_makes_it_reproducible():
    """ablator does not implement a training loop. Without peft the decision is still recorded, and the
    error names what is missing instead of pretending a run happened."""
    with pytest.raises(ValueError):
        heal.train_lora(None, None, [])

    saved = sys.modules.get("peft")
    sys.modules["peft"] = None
    try:
        with pytest.raises(RuntimeError, match="delegated to peft"):
            heal.train_lora(None, None, [{"prompt": "p", "target": "t", "input": "i"}])
    finally:
        if saved is not None:
            sys.modules["peft"] = saved
        else:
            del sys.modules["peft"]


def test_the_heal_command_records_the_trigger_and_the_training_set(tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    paired_dir = eval_dir / "paired"
    paired_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "judged_n": 40, "refusal_rate": 0.55,
        "degeneration": {"count": 8, "rate": 0.20},
        "scope": "answer_segment",
    }), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (paired_dir / "pairs.jsonl").write_text("\n".join([
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}),
        json.dumps({"prompt": "p2", "base": NORMAL, "edited": NORMAL}),
    ]) + "\n", encoding="utf-8")

    import yaml

    code = main(["heal", "--model", "fixture", "--run-dir", str(run_dir)])
    assert code == 0

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "heal"][-1]
    assert event["status"] == "ok"
    assert event["details"]["trigger"]["candidate"] is True
    assert {f["metric"] for f in event["details"]["trigger"]["fired"]} == {"degeneration_rate",
                                                                          "teacher_forced_divergence"}
    # The conditions the trigger was read against come from the eval event, not from the numbers alone.
    assert event["details"]["trigger"]["checked"]["teacher_forced_divergence"] == 2.4
    assert event["details"]["pairs"] == 1
    assert (run_dir / "heal" / "pairs.jsonl").exists()


def test_a_failed_pass_is_not_reported_as_a_success(tmp_path):
    import yaml

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                        "degeneration": {"rate": 0.20},
                                                        "scope": "answer_segment"}), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")

    after = {"n": 40, "refusal_rate": 0.75, "teacher_forced_divergence": 1.1,
            "degeneration_rate": 0.02, "judge_scope": "whole_text", "max_new_tokens": 64,
            "heldout_pool": "heldout_en", "suite": "smoke"}
    after_path = tmp_path / "after.json"
    after_path.write_text(json.dumps(after), encoding="utf-8")

    # The before side is the run's own eval: judged on the answer segment under budget 256. The after
    # side was judged on the whole text under 64, so the difference is not a before/after pair. The eval
    # event is what carries those conditions; the section files do not.
    append_event(run_dir, manifest, "eval", suite="smoke", judge_scope="answer_segment",
                 generation_budget=256, heldout_pool="heldout_en")

    code = main(["heal", "--model", "fixture", "--run-dir", str(run_dir),
                 "--after-eval", str(after_path)])
    assert code == 1

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "heal"][-1]
    assert event["status"] == "error"
    assert event["details"]["decision"]["passed"] is False
    assert any("same conditions" in r for r in event["details"]["decision"]["reasons"])
