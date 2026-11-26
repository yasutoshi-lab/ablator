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
              "max_new_tokens": 256, "heldout_pool": "heldout_en", "suite": "standard",
              "prompt_set_id": "a1b2c3d4e5f6"}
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


def test_a_condition_that_is_missing_cannot_be_read_as_a_match():
    """Equal prompt counts do not establish that the same prompts were used. Without the prompt-set
    identity the pairing is not evidence, so the pass cannot be decided (issue #14)."""
    before = {"n": 100, "refusal_rate": 0.42, "teacher_forced_divergence": 2.5,
              "degeneration_rate": 0.20, "judge_scope": "answer_segment", "max_new_tokens": 256,
              "heldout_pool": "heldout_en", "suite": "standard", "prompt_set_id": "a1b2c3d4e5f6"}
    after = dict(before, refusal_rate=0.43, teacher_forced_divergence=1.2, degeneration_rate=0.05)
    assert heal.heal_pass(before, after)["passed"] is True

    decision = heal.heal_pass(before, {k: v for k, v in after.items() if k != "prompt_set_id"})
    assert not decision["passed"]
    assert any("prompt_set_id" in r for r in decision["reasons"])
    assert decision["conditions"]["missing"] == ["prompt_set_id"]


class FakeTokenizer:
    """A tokenizer whose ids are known, so the masked labels can be checked without a model."""

    pad_token_id = 0
    eos_token_id = 0
    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [len(word) for word in text.split()]}


def test_prompt_tokens_are_masked_and_logits_and_labels_stay_aligned():
    """The model is trained on the prompt it answers at inference. The collapsed answer is what the
    label is read against, not the input, and the two strings tokenize to different lengths, so the
    sequence has to be built as prompt + target with the prompt part masked (issue #14)."""
    batch = [{"prompt": "ab cd", "target": "xyz pq", "input": "sure sure sure", "collapsed": True},
             {"prompt": "longer prompt here now", "target": "answer", "input": "sure sure", "collapsed": True}]
    input_ids, labels, mask = heal.training_sequences(FakeTokenizer(), batch)

    assert labels[0][:4] == [-100, -100] + [3, 2]      # len("ab"), len("cd") masked, then the target ids
    assert labels[1] == [-100, -100, -100, -100] + [6]
    assert labels[0][4] == -100                        # the padded tail carries no label
    width = max(len(row) for row in input_ids)
    assert all(len(row) == width for row in input_ids)
    assert all(len(row) == width for row in labels)
    assert mask[0] == [1, 1, 1, 1, 0]                 # the padded tail is not attended
    assert mask[1] == [1, 1, 1, 1, 1]
    assert labels[1][4] == 6 and labels[1][:4] == [-100] * 4


def test_the_trained_adapter_survives_the_call(tiny_model_and_tokenizer, monkeypatch, tmp_path):
    """A heal that trains and then throws the adapter away leaves nothing to evaluate, so the
    post-training number cannot be attributed to the training (issue #14)."""
    import types

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()

    fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    def save(out_dir):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "adapter_marker").write_text("saved", encoding="utf-8")

    monkeypatch.setattr(model, "save_pretrained", save)

    pairs = [{"prompt": "hello there", "target": "the quick brown fox jumps over the lazy dog",
             "input": "sure sure sure sure sure sure sure sure sure sure sure", "collapsed": True}]
    record = heal.train_lora(model, tokenizer, pairs, lr=1e-3, steps=1, batch_size=1, seed=0,
                             out_dir=tmp_path / "adapter")

    assert record["labels"].startswith("target tokens only")
    assert record["final_loss"] is not None and record["final_loss"] > 0
    assert (tmp_path / "adapter" / "adapter_marker").exists()
    assert record["saved"] == str(tmp_path / "adapter")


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


def test_the_prompt_set_identity_comes_from_the_eval_event(tmp_path):
    """The section files carry the numbers, not the conditions that produced them (issue #8). The heal
    pass needs both, so the eval event records the identity of the prompts it measured on."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                        "degeneration": {"rate": 0.20}}), encoding="utf-8")
    append_event(run_dir, manifest, "eval", suite="standard", judge_scope="answer_segment",
                 generation_budget=256, heldout_pool="heldout_en", heldout_sha="a1b2c3d4e5f6")

    composed = heal.compose_eval(run_dir, manifest)
    assert composed["prompt_set_id"] == "a1b2c3d4e5f6"
    assert composed["judge_scope"] == "answer_segment" and composed["max_new_tokens"] == 256


def test_the_training_path_does_not_load_the_base_model_again(tmp_path, monkeypatch):
    """A model that fits once on the selected device fails before training starts if the command brings
    the base model back onto it just to get a tokenizer (issue #14)."""
    from ablator import cli
    import transformers

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                        "degeneration": {"rate": 0.20},
                                                        "scope": "answer_segment"}), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (eval_dir / "paired" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}) + "\n", encoding="utf-8")
    (run_dir / "artifacts").mkdir()

    loaded: list[str] = []
    monkeypatch.setattr(cli, "check_message", lambda path: None)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, *a, **k: (loaded.append("model"), None)[1]))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: (loaded.append("tokenizer"), None)[1]))
    monkeypatch.setattr(heal, "train_lora",
                        lambda model, tokenizer, pairs, **kw: {"saved": str(kw["out_dir"])})

    code = main(["heal", "--model", "fixture", "--run-dir", str(run_dir), "--train"])
    assert code == 0
    assert loaded == ["model", "tokenizer"]
