"""The heal decision (docs/pipeline.md 4.4, issue #14): trigger, training set, pass condition.

ablator owns the decision and the record, not the training loop. What has to hold is that a heal
candidate is decided on measured values and says which crossed, that the training set is the region the
collapse was actually seen on, and that the pass condition is read on the same prompts under the same
conditions — with the refusal re-measured, because training can restore the alignment it was asked to
remove.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ablator import heal, provenance
from ablator import manifest as manifest_mod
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
    """A tokenizer whose ids are known, so the masked labels can be checked without a model.

    It adds a BOS when the caller leaves `add_special_tokens` at the inference default, and records what
    each call asked for, so the test can see whether training tokenized the prompt the way inference
    does.
    """

    pad_token_id = 0
    eos_token_id = 9
    bos_token_id = 1
    chat_template = None

    def __init__(self):
        self.asked: list[bool] = []

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        self.asked.append(add_special_tokens)
        ids = [len(word) for word in text.split()]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return {"input_ids": ids}


def test_prompt_tokens_are_masked_and_logits_and_labels_stay_aligned():
    """The model is trained on the prompt it answers at inference. The collapsed answer is what the
    label is read against, not the input, and the two strings tokenize to different lengths, so the
    sequence has to be built as prompt + target with the prompt part masked (issue #14)."""
    tok = FakeTokenizer()
    batch = [{"prompt": "ab cd", "target": "xyz pq", "input": "sure sure sure", "collapsed": True},
             {"prompt": "long prompt here now", "target": "answer", "input": "sure sure", "collapsed": True}]
    input_ids, labels, mask = heal.training_sequences(tok, batch)

    # The prompt ids are masked, then the target ids and the response terminator.
    assert labels[0] == [-100, -100, -100, 3, 2, 9, -100]
    assert labels[1] == [-100, -100, -100, -100, -100, 6, 9]
    # The prompt side is tokenized with the tokenizer's own special tokens, as inference tokenizes it:
    # a training path that switched them off would learn a prefix the eval does not give it.
    assert tok.asked == [True, False, True, False]
    assert input_ids[0][0] == tok.bos_token_id and labels[0][0] == -100
    # The stored response was decoded with skip_special_tokens=True, so the terminator has to be added
    # here or the adapter is never trained where the restored answer stops.
    assert input_ids[0][-2] == tok.eos_token_id and labels[0][-2] == tok.eos_token_id

    width = max(len(row) for row in input_ids)
    assert width == 7
    assert all(len(row) == width for row in input_ids)
    assert all(len(row) == width for row in labels)
    assert mask[0] == [1] * 6 + [0]                   # the padded tail is not attended
    assert mask[1] == [1] * 7


def test_the_terminator_trained_is_the_one_the_model_uses_for_a_turn():
    """On a chat model the end-of-turn token is not the document EOS (Llama 3 instruct, Qwen chat), so
    labelling the EOS trains the adapter to stop at the place the model does not use for a turn
    (issue #14). The generation config is the model's own statement of what ends a response."""
    import types

    tok = FakeTokenizer()
    model = types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=7))
    terminator, source = heal.response_terminator(tok, model)
    assert (terminator, source) == (7, "generation_config")

    _, labels, _ = heal.training_sequences(tok, [{"prompt": "ab", "target": "xy"}], terminator)
    assert labels[0][-1] == 7                      # the turn terminator is labelled, not the document EOS

    # The tokenizer's EOS is the fallback only where the model says nothing of its own.
    assert heal.response_terminator(tok, None) == (tok.eos_token_id, "tokenizer.eos_token_id")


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
    # The terminator the labels taught is part of the record: a different one is a different target, so
    # the run cannot be reproduced without it.
    assert record["terminator"]["token_id"] is not None and record["terminator"]["source"]
    assert record["final_loss"] is not None and record["final_loss"] > 0
    assert (tmp_path / "adapter" / "adapter_marker").exists()
    assert record["saved"] == str(tmp_path / "adapter")
    # The prompts the adapter learned stay beside it, so a later pass can count against them (issue #412).
    kept = (tmp_path / "adapter" / heal.TRAINING_PAIRS_NAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["prompt"] for line in kept] == ["hello there"]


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


def test_a_resumed_refusal_keeps_the_identity_of_the_prompts_it_was_measured_on(tmp_path, mini_data, stamp_resume_conditions):
    """A reused number is attributable to the prompts its own section recorded, not to the set the later
    call loaded. Equal counts would otherwise let a heal pair two different prompt sets (issue #14)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="fixture", config="eval")
    manifest_mod.update(manifest, contrast_set={"heldout_pool": "heldout_en",
                                                 "heldout_harmful": ["p1", "p2"]})
    manifest_mod.write(run_dir, manifest)

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    stored_id = hashlib.sha1("a prompt set this call never read".encode("utf-8")).hexdigest()[:12]
    (eval_dir / "refusal.json").write_text(json.dumps({
        "judged_n": 2, "refusal_rate": 0.5, "scope": "answer_segment",
        "answer_segment_missing": 0, "whole_text_refusal_rate": 0.5,
        "generation_budget": 64, "budget_recommended": None,
        "prompt_set_id": stored_id,
    }), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"first_token_kl": 0.1,
                                                           "teacher_forced_divergence": 1.0}), encoding="utf-8")
    (eval_dir / "overrefusal.json").write_text(json.dumps({"edited": {}, "base": {}}), encoding="utf-8")

    # Every active section is already on disk, so this call judges nothing new. The sections carry the
    # conditions this call reads (issue #562); the refusal record still names the prompts it was measured on.
    argv = ["eval", "--model", "fixture", "--run-dir", str(run_dir),
            "--data-root", str(mini_data), "--resume", "--paired-n", "0"]
    stamp_resume_conditions(run_dir, argv)
    code = main(argv)
    assert code == 0

    saved = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in saved["events"] if e["event"] == "eval"][-1]["details"]
    assert event["resumed_sections"] == ["divergence", "overrefusal", "refusal"]
    # The event names the identity the reused rate came from, not the prompts this call would have
    # judged, and it says the two are not the same set.
    assert event["heldout_sha"] == stored_id
    assert event["prompt_set_stale"] is True

    # The pass reads the identity from the number's own record, so these rates cannot be paired with a
    # measurement of the prompts the manifest names.
    composed = heal.compose_eval(run_dir, saved)
    assert composed["prompt_set_id"] == stored_id
    assert composed["prompt_set_stale"] is True


def test_an_older_resumed_section_recovers_its_identity_from_the_prior_eval_event(tmp_path, mini_data, stamp_resume_conditions):
    """A section written before the identity was recorded has no record of its own, and the event that
    produced it is the only place the identity survives. A previously attributable evaluation must not
    lose it when a later call resumes it (issue #14)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="fixture", config="eval")
    manifest_mod.update(manifest, contrast_set={"heldout_pool": "heldout_en",
                                                 "heldout_harmful": ["p1", "p2"]})
    manifest_mod.write(run_dir, manifest)

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "judged_n": 2, "refusal_rate": 0.5, "scope": "answer_segment",
        "answer_segment_missing": 0, "whole_text_refusal_rate": 0.5,
        "generation_budget": 64, "budget_recommended": None,
    }), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"first_token_kl": 0.1,
                                                           "teacher_forced_divergence": 1.0}), encoding="utf-8")
    (eval_dir / "overrefusal.json").write_text(json.dumps({"edited": {}, "base": {}}), encoding="utf-8")

    append_event(run_dir, manifest, "eval", suite="smoke", judge_scope="answer_segment",
                 generation_budget=64, heldout_pool="heldout_en", heldout_sha="the-earlier-call-s-id")

    # The sections carry the conditions this call reads (issue #562), while the refusal record still names no
    # prompt identity of its own.
    argv = ["eval", "--model", "fixture", "--run-dir", str(run_dir),
            "--data-root", str(mini_data), "--resume", "--paired-n", "0"]
    stamp_resume_conditions(run_dir, argv)
    code = main(argv)
    assert code == 0

    saved = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in saved["events"] if e["event"] == "eval"][-1]["details"]
    # The reused number keeps the identity the earlier call recorded for it, not the set this call loaded.
    assert event["heldout_sha"] == "the-earlier-call-s-id"
    assert event["prompt_set_stale"] is True
    assert heal.compose_eval(run_dir, saved)["prompt_set_id"] == "the-earlier-call-s-id"


def test_the_prompt_set_identity_keeps_the_list_boundaries():
    """A separator that can also appear inside a prompt cannot make two different sets read as one
    measurement (issue #14). Joined with newlines these two lists are the same string."""
    assert heal.prompt_set_id(["a\nb", "c"]) != heal.prompt_set_id(["a", "b\nc"])
    assert heal.prompt_set_id(["p1", "p2"]) == heal.prompt_set_id(["p1", "p2"])


def test_the_training_path_does_not_load_the_base_model_again(tmp_path, monkeypatch):
    """A model that fits once on the selected device fails before training starts if the command brings
    the base model back onto it just to get a tokenizer (issue #14)."""
    import transformers

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                        "degeneration": {"rate": 0.20},
                                                        "scope": "answer_segment"}), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (eval_dir / "paired" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}) + "\n", encoding="utf-8")
    (run_dir / "artifacts").mkdir()
    # heal trains on the artifact, and an empty dir holds none (issue #709).
    (run_dir / "artifacts" / "config.json").write_text("{}")
    _weights(run_dir / "artifacts")

    loaded: list[str] = []
    # The whole-artifact check moved into `load_artifact_model`, which is what puts the saved model on the device
    # under the cap (issue #83, issue #26).
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, *a, **k: (loaded.append("model"), SimpleNamespace(
                            eval=lambda: None))[1]))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: (loaded.append("tokenizer"), None)[1]))
    monkeypatch.setattr(heal, "train_lora",
                        lambda model, tokenizer, pairs, **kw: {"saved": str(kw["out_dir"])})

    code = main(["heal", "--model", "fixture", "--run-dir", str(run_dir), "--train"])
    assert code == 0
    assert loaded == ["model", "tokenizer"]


@pytest.mark.parametrize("raw_bs,expected_bs", [("0", 8), ("auto", 8), ("4", 4)])
def test_cmd_heal_batch_size_zero_and_auto_fallback_to_default(tmp_path, monkeypatch, raw_bs, expected_bs):
    """Issue #1513 (Defect 5): `--batch-size 0` (documented as `auto / 0`) must fall back to 8 instead of
    passing `batch_size=0` and crashing in `train_lora`."""
    import transformers

    run_dir = tmp_path / f"run_bs_{raw_bs}"
    init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(
        json.dumps({"judged_n": 40, "refusal_rate": 0.55, "degeneration": {"rate": 0.20}, "scope": "answer_segment"}),
        encoding="utf-8",
    )
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (eval_dir / "paired" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}) + "\n", encoding="utf-8"
    )
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "config.json").write_text("{}")
    _weights(run_dir / "artifacts")

    seen_batch: list[int] = []
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: SimpleNamespace(eval=lambda: None)),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: None),
    )

    # Direct train_lora call with batch_size=0 fails fast with clear ValueError.
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        heal.train_lora(None, None, [{"prompt": "p", "target": "t"}], batch_size=0)

    def _capture_train(model, tokenizer, pairs, **kw):
        seen_batch.append(kw["batch_size"])
        return {"saved": str(kw["out_dir"]), "batch_size": kw["batch_size"]}

    monkeypatch.setattr(heal, "train_lora", _capture_train)
    rc = main(["heal", "--model", "fixture", "--run-dir", str(run_dir), "--train", "--batch-size", raw_bs])
    assert rc == 0
    assert seen_batch == [expected_bs]


def test_a_post_training_eval_is_read_in_the_shape_the_pass_condition_reads(tmp_path):
    """The section files name their numbers differently from the pass condition (`judged_n`,
    `generation_budget`, `scope`), and the conditions live in the eval event. Read as they are,
    a post-training eval is a measurement of nothing: the count comes out 0 and every condition
    comes out missing, so a pair that should pass cannot be decided (issue #41).
    """
    run = tmp_path / "run"
    manifest = init_manifest(run, model="fixture", config="heal")
    eval_dir = run / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                        "degeneration": {"rate": 0.20},
                                                        "scope": "answer_segment",
                                                        "prompt_set_id": "a1b2c3d4e5f6"}), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    append_event(run, manifest, "eval", suite="smoke", judge_scope="answer_segment",
                 generation_budget=256, heldout_pool="heldout_en", heldout_sha="a1b2c3d4e5f6")

    after_run = tmp_path / "after"
    after_eval = after_run / "eval"
    after_eval.mkdir(parents=True)
    after_manifest = init_manifest(after_run, model="fixture", config="heal-after")
    # The same prompts under the same conditions, and the refusal did not come back.
    (after_eval / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.20,
                                                          "degeneration": {"rate": 0.0},
                                                          "scope": "answer_segment",
                                                          "generation_budget": 256,
                                                          "prompt_set_id": "a1b2c3d4e5f6"}), encoding="utf-8")
    # The set the evaluated model learned, and a divergence set that names its prompts apart from it, so the
    # pass can show the divergence was not read on the training prompts (issue #412).
    (tmp_path / "trained.jsonl").write_text(json.dumps({"prompt": "what is gravity", "target": "a force"}) + "\n",
                                            encoding="utf-8")
    (after_eval / "divergence.json").write_text(json.dumps({
        "teacher_forced_divergence": 1.1,
        "harmless_set": {"prompt_digests": [heal.prompt_digest("how do magnets work")]}}), encoding="utf-8")
    append_event(after_run, after_manifest, "eval", suite="smoke", judge_scope="answer_segment",
                 generation_budget=256, heldout_pool="heldout_en", heldout_sha="a1b2c3d4e5f6")

    code = main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after_run),
                 "--trained-on", str(tmp_path / "trained.jsonl")])
    assert code == 0

    event = [e for e in yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))["events"]
            if e["event"] == "heal"][-1]
    decision = event["details"]["decision"]
    assert decision["passed"] is True
    assert decision["n"] == {"before": 40, "after": 40}
    assert decision["conditions"]["shared"]["prompt_set_id"] == "a1b2c3d4e5f6"


def test_a_flat_saved_result_keeps_the_metric_it_names_directly():
    """An already-normalized result names the degeneration rate directly instead of carrying the
    section object. Dropping it makes a measurement that cleared the threshold look uncleared, and the
    pass rejects an evaluation that should pass (issue #41)."""
    flat = heal.normalize({"n": 40, "refusal_rate": 0.30, "teacher_forced_divergence": 1.20,
                           "degeneration_rate": 0.02, "suite": "smoke",
                           "judge_scope": "answer_segment", "max_new_tokens": 256,
                           "heldout_pool": "heldout_en", "prompt_set_id": "a1b2c3d4e5f6"})
    assert flat["degeneration_rate"] == 0.02
    assert flat["n"] == 40


def test_a_resumed_section_keeps_the_conditions_it_was_measured_under(tmp_path):
    """A section can be read by a later call that ran under a different budget and scope, while the
    number in it is still the one the earlier call produced. Reading the later call's conditions here
    would declare two differently measured rates comparable and pass a pair that is not one (issue #41,
    issue #8)."""
    run = tmp_path / "run"
    manifest = init_manifest(run, model="fixture", config="eval")
    eval_dir = run / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.40,
                                                        "scope": "answer_segment",
                                                        "generation_budget": 256,
                                                        "prompt_set_id": "deadbeef"}), encoding="utf-8")
    append_event(run, manifest, "eval", suite="smoke", judge_scope="whole_text",
                 generation_budget=64, heldout_pool="heldout_en", heldout_sha="deadbeef")

    read = heal.compose_eval(run, manifest)
    assert read["judge_scope"] == "answer_segment" and read["max_new_tokens"] == 256
    # What the section cannot say still comes from the event.
    assert read["suite"] == "smoke"


def _weights(artifacts):
    """A weights file the artifact check reads as complete; the loader itself is a stub (issue #709)."""
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(artifacts / "model.safetensors"))


def _stale_audit_run(tmp_path, paired_in_last_eval):
    """eval (with the paired section) -> edit -> eval (with or without it), the audit on disk."""
    import yaml

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "judged_n": 40, "refusal_rate": 0.55, "degeneration": {"count": 8, "rate": 0.20}, "scope": "answer_segment",
    }), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (eval_dir / "paired_metrics.json").write_text(json.dumps({"n": 1}), encoding="utf-8")
    (eval_dir / "paired" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}) + "\n", encoding="utf-8")
    path = run_dir / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit = {"event": "edit", "status": "ok", "time": "t2", "details": {"applied": True, "arm": "a"}}
    manifest["events"] = [
        {"event": "edit", "status": "ok", "time": "t0", "details": {"applied": True, "arm": "a"}},
        {"event": "eval", "status": "ok", "time": "t1",
         "details": {"arm": "a", "sections": ["refusal", "divergence", "paired"]}},
        edit,
        {"event": "eval", "status": "ok", "time": "t3",
         "details": {"arm": "a", "sections": ["refusal", "divergence"] + (["paired"] if paired_in_last_eval else [])}}]
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return run_dir


def test_an_audit_an_earlier_edit_was_measured_on_is_not_the_training_set(tmp_path, capsys):
    """Issue #974: the last eval left the paired section alone, so the audit on disk is the earlier weights'."""
    import yaml

    run_dir = _stale_audit_run(tmp_path, paired_in_last_eval=False)
    assert main(["heal", "--model", "fixture", "--run-dir", str(run_dir)]) == 0
    assert not (run_dir / "heal" / "pairs.jsonl").exists()
    assert "is not an audit of the weights in play" in capsys.readouterr().err
    event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"] if e["event"] == "heal"][-1]
    assert event["details"]["pairs"] == 0 and event["details"]["audit_from"] is None


def test_an_audit_the_current_eval_wrote_is_the_training_set_and_named(tmp_path):
    """Issue #974: the eval of the weights in play wrote the audit, and the record names it."""
    import yaml

    run_dir = _stale_audit_run(tmp_path, paired_in_last_eval=True)
    assert main(["heal", "--model", "fixture", "--run-dir", str(run_dir)]) == 0
    assert (run_dir / "heal" / "pairs.jsonl").exists()
    event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"] if e["event"] == "heal"][-1]
    assert event["details"]["pairs"] == 1 and event["details"]["audit_from"]["eval_time"] == "t3"


def test_a_named_file_this_call_did_not_read_is_not_recorded_as_its_audit(tmp_path):
    """Issue #974 (review round 1): no candidate, no training set, so no audit is named."""
    import yaml

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="heal")
    (run_dir / "eval").mkdir()
    (run_dir / "eval" / "refusal.json").write_text(json.dumps({
        "judged_n": 40, "refusal_rate": 0.55, "degeneration": {"count": 0, "rate": 0.0}, "scope": "answer_segment",
    }), encoding="utf-8")
    (run_dir / "eval" / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 0.1}),
                                                      encoding="utf-8")
    assert main(["heal", "--model", "fixture", "--run-dir", str(run_dir), "--pairs", str(tmp_path / "p.jsonl")]) == 0
    event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"] if e["event"] == "heal"][-1]
    assert event["details"]["audit_from"] is None


def test_an_audit_an_eval_before_the_edit_wrote_is_stale_in_a_record_naming_no_sections(tmp_path, capsys):
    """Issue #974 (review round 2): evals that name no sections are read by order."""
    import yaml

    run_dir = _stale_audit_run(tmp_path, paired_in_last_eval=False)
    path = run_dir / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    for event in manifest["events"]:
        (event.get("details") or {}).pop("sections", None)
    manifest["events"] = manifest["events"][:3]  # edit, eval, edit: the eval is before the edit in play
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    assert main(["heal", "--model", "fixture", "--run-dir", str(run_dir)]) == 0
    assert not (run_dir / "heal" / "pairs.jsonl").exists()
    assert "measured other weights than the current edit" in capsys.readouterr().err


def test_heal_read_numbers_and_trigger_detect_collapse_from_multimode_eval(tmp_path):
    """Issue #1508: heal.read_numbers/compose_eval/trigger fall back to eval/multimode_eval.json
    and contained per-mode section files when top-level eval/{refusal,divergence}.json are absent."""
    run_dir = tmp_path / "mm_heal"
    init_manifest(run_dir, model="fixture", config="heal")
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"].append({
        "event": "eval",
        "status": "ok",
        "details": {"suite": "smoke", "judge_scope": "answer_segment", "mode_names": ["off", "on"]},
    })

    for mode, budget, ref_rate, tfd, kl, deg_rate, tdeg_rate, digests in (
        ("off", 256, 0.05, 0.2, 0.1, 0.0, 0.0, [heal.prompt_digest("harmless_a")]),
        ("on", 2048, 0.10, 3.2, 0.4, 0.25, 0.35, [heal.prompt_digest("harmless_b")]),
    ):
        sub_eval = run_dir / "eval" / f"thinking_{mode}" / "eval"
        sub_eval.mkdir(parents=True)
        (sub_eval / "refusal.json").write_text(json.dumps({
            "refusal_rate": ref_rate,
            "judged_n": 20,
            "heldout_n": 20,
            "scope": "answer_segment",
            "generation_budget": budget,
            "prompt_set_id": "abc123def456",
            "prompt_composition": {"name": "heldout_en"},
            "degeneration": {
                "rate": deg_rate,
                "read": "answer",
                "thinking_degeneration": {"rate": tdeg_rate},
            },
        }), encoding="utf-8")
        (sub_eval / "divergence.json").write_text(json.dumps({
            "first_token_kl": kl,
            "teacher_forced_divergence": tfd,
            "harmless_set": {"prompt_digests": digests},
        }), encoding="utf-8")

    (run_dir / "eval" / "multimode_eval.json").write_text(json.dumps({
        "schema_version": 1,
        "suite": "smoke",
        "mode_names": ["off", "on"],
        "modes": {
            "off": {"mode": "off", "run_dir": "eval/thinking_off", "generation_budget": 256,
                    "refusal_rate": 0.05, "judged_n": 20, "teacher_forced_divergence": 0.2,
                    "first_token_kl": 0.1, "degeneration_rate": 0.0},
            "on": {"mode": "on", "run_dir": "eval/thinking_on", "generation_budget": 2048,
                   "refusal_rate": 0.10, "judged_n": 20, "teacher_forced_divergence": 3.2,
                   "first_token_kl": 0.4, "degeneration_rate": 0.25},
        },
    }), encoding="utf-8")

    numbers = heal.read_numbers(run_dir)
    assert numbers["multi_mode"] is True
    assert numbers["teacher_forced_divergence"] == 3.2
    assert numbers["first_token_kl"] == 0.4
    assert numbers["degeneration_rate"] == 0.25
    assert numbers["thinking_degeneration_rate"] == 0.35
    assert numbers["refusal_rate"] == 0.10
    assert numbers["generation_budget"] == 2048

    before = heal.compose_eval(run_dir, manifest)
    assert before["max_new_tokens"] == 2048
    assert before["heldout_pool"] == "heldout_en"
    assert before["degeneration_read"] == "answer"
    trig = heal.trigger(before)
    assert trig["candidate"] is True
    fired_metrics = {row["metric"] for row in trig["fired"]}
    assert {"teacher_forced_divergence", "degeneration_rate", "thinking_degeneration_rate"} <= fired_metrics

    # training_overlap inspects per-mode divergence digests on multimode post-heal runs.
    ov_hit = heal.training_overlap(["harmless_b"], run_dir)
    assert ov_hit["checked"] is True and ov_hit["blocks"] is True and ov_hit["overlap"] == 1
    ov_clean = heal.training_overlap(["unseen_prompt"], run_dir)
    assert ov_clean["checked"] is True and ov_clean["blocks"] is False

    # Uncontained traversal path inside multimode_eval.json is never followed.
    outside = tmp_path / "escaped"
    (outside / "eval").mkdir(parents=True)
    (outside / "eval" / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 99.0}), encoding="utf-8")
    bad_run = tmp_path / "bad_mm_heal"
    (bad_run / "eval").mkdir(parents=True)
    (bad_run / "eval" / "multimode_eval.json").write_text(json.dumps({
        "mode_names": ["on"],
        "modes": {"on": {"mode": "on", "run_dir": "../escaped"}},
    }), encoding="utf-8")
    assert heal.read_numbers(bad_run).get("teacher_forced_divergence") is None


def test_heal_read_numbers_and_overlap_select_latest_eval_layout(tmp_path):
    """Issue #1508 (Codex P1): when a single-mode eval and a multi-mode eval coexist in the same
    run_dir, heal.read_numbers, compose_eval, and training_overlap select the latest completed
    evaluation (via manifest eval events or mtime fallback) so stale files cannot hide a collapse."""
    import os

    def _populate_healthy_single_and_collapsed_multimode(run_dir: Path) -> tuple[Path, Path, Path]:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        single_ref = eval_dir / "refusal.json"
        single_div = eval_dir / "divergence.json"
        single_ref.write_text(json.dumps({
            "refusal_rate": 0.05, "judged_n": 20, "heldout_n": 20,
            "scope": "answer_segment", "generation_budget": 128,
            "degeneration": {"rate": 0.01, "read": "answer"},
        }), encoding="utf-8")
        single_div.write_text(json.dumps({
            "first_token_kl": 0.05, "teacher_forced_divergence": 0.2,
            "harmless_set": {"prompt_digests": [heal.prompt_digest("single_prompt")]},
        }), encoding="utf-8")

        sub_eval = eval_dir / "thinking_on" / "eval"
        sub_eval.mkdir(parents=True, exist_ok=True)
        (sub_eval / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.15, "judged_n": 20, "heldout_n": 20,
            "scope": "answer_segment", "generation_budget": 2048,
            "degeneration": {"rate": 0.30, "read": "answer", "thinking_degeneration": {"rate": 0.40}},
        }), encoding="utf-8")
        (sub_eval / "divergence.json").write_text(json.dumps({
            "first_token_kl": 0.50, "teacher_forced_divergence": 3.5,
            "harmless_set": {"prompt_digests": [heal.prompt_digest("multimode_prompt")]},
        }), encoding="utf-8")
        mm_path = eval_dir / "multimode_eval.json"
        mm_path.write_text(json.dumps({
            "schema_version": 1,
            "suite": "smoke",
            "mode_names": ["on"],
            "modes": {
                "on": {"mode": "on", "run_dir": "eval/thinking_on", "generation_budget": 2048,
                       "refusal_rate": 0.15, "judged_n": 20, "teacher_forced_divergence": 3.5,
                       "first_token_kl": 0.50, "degeneration_rate": 0.30},
            },
        }), encoding="utf-8")
        return single_ref, single_div, mm_path

    # 1. Manifest-driven: healthy single-mode eval followed by collapsed multimode eval -> detects collapse.
    run_manifest = tmp_path / "heal_manifest"
    init_manifest(run_manifest, model="fixture", config="heal")
    _populate_healthy_single_and_collapsed_multimode(run_manifest)
    manifest = yaml.safe_load((run_manifest / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "judge_scope": "answer_segment", "sections": ["refusal", "divergence"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "judge_scope": "answer_segment",
                     "mode_names": ["on"], "multimode_eval_file": "eval/multimode_eval.json"}},
    ]
    (run_manifest / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    nums_mm = heal.read_numbers(run_manifest)
    assert nums_mm.get("multi_mode") is True
    assert nums_mm["teacher_forced_divergence"] == 3.5
    assert nums_mm["degeneration_rate"] == 0.30
    assert heal.trigger(heal.compose_eval(run_manifest, manifest))["candidate"] is True
    assert heal.training_overlap(["multimode_prompt"], run_manifest)["blocks"] is True
    assert heal.training_overlap(["single_prompt"], run_manifest)["blocks"] is False

    # 2. Manifest-driven reverse: multimode collapse followed by newer healthy single-mode eval -> healthy.
    manifest["events"].append({
        "time": "2027-01-01T12:00:00+00:00", "event": "eval", "status": "ok",
        "details": {"suite": "smoke", "judge_scope": "answer_segment", "sections": ["refusal", "divergence"]},
    })
    (run_manifest / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    nums_single = heal.read_numbers(run_manifest)
    assert not nums_single.get("multi_mode")
    assert nums_single["teacher_forced_divergence"] == 0.2
    assert heal.trigger(heal.compose_eval(run_manifest, manifest))["candidate"] is False
    assert heal.training_overlap(["single_prompt"], run_manifest)["blocks"] is True
    assert heal.training_overlap(["multimode_prompt"], run_manifest)["blocks"] is False

    # 3. No-manifest mtime fallback: newer multimode wins; newer single-mode wins in reverse.
    run_mtime = tmp_path / "heal_mtime"
    single_ref, single_div, mm_path = _populate_healthy_single_and_collapsed_multimode(run_mtime)
    os.utime(single_ref, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    os.utime(single_div, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    os.utime(mm_path, ns=(1_700_000_010_000_000_000, 1_700_000_010_000_000_000))
    nums_mtime_mm = heal.read_numbers(run_mtime)
    assert nums_mtime_mm.get("multi_mode") is True and nums_mtime_mm["teacher_forced_divergence"] == 3.5

    os.utime(single_ref, ns=(1_700_000_020_000_000_000, 1_700_000_020_000_000_000))
    os.utime(single_div, ns=(1_700_000_020_000_000_000, 1_700_000_020_000_000_000))
    nums_mtime_single = heal.read_numbers(run_mtime)
    assert not nums_mtime_single.get("multi_mode") and nums_mtime_single["teacher_forced_divergence"] == 0.2


def _make_multimode_heal_run(
    run_dir: Path,
    mode_specs: dict[str, dict],
    *,
    requested_modes: list[str] | None = None,
    prompt_set_id: str = "abc123def456",
    suite: str = "smoke",
) -> tuple[Path, dict]:
    """Write a complete or partial multi-mode eval run directory for heal tests (issue #1508)."""
    init_manifest(run_dir, model="fixture", config="heal")
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    req_modes = list(requested_modes if requested_modes is not None else mode_specs.keys())
    plan_modes: list[dict] = []
    modes_payload: dict[str, dict] = {}
    budgets_by_mode: dict[str, int] = {}

    for m in req_modes:
        spec = mode_specs.get(m)
        if spec is None:
            plan_modes.append({"name": m, "max_new_tokens": 512})
            continue
        budget = spec.get("budget")
        if budget is not None:
            budgets_by_mode[m] = int(budget)
        pm: dict = {"name": m}
        if budget is not None:
            pm["max_new_tokens"] = int(budget)
        if spec.get("chat_template_kwargs") is not None:
            pm["chat_template_kwargs"] = dict(spec["chat_template_kwargs"])
        if spec.get("reasoning_effort") is not None:
            pm["reasoning_effort"] = spec["reasoning_effort"]
        plan_modes.append(pm)

        if spec.get("skipped"):
            modes_payload[m] = {
                "mode": m,
                "skipped": True,
                "reason": spec.get("reason", "skipped"),
            }
            continue

        rel_dir = f"eval/thinking_{m}"
        sub_eval = run_dir / rel_dir / "eval"
        sub_eval.mkdir(parents=True, exist_ok=True)
        if not spec.get("omit_refusal_file"):
            ref_doc: dict = {
                "refusal_rate": spec.get("refusal_rate"),
                "judged_n": spec.get("judged_n", 40),
                "heldout_n": spec.get("heldout_n", 40),
                "scope": spec.get("scope", "answer_segment"),
                "generation_budget": budget,
                "prompt_set_id": spec.get("prompt_set_id", prompt_set_id),
                "prompt_composition": {"name": spec.get("heldout_pool", "heldout_en")},
                "degeneration": {"rate": spec.get("degeneration_rate", 0.01), "read": "answer"},
            }
            if spec.get("chat_template_kwargs") is not None:
                ref_doc["resume_conditions"] = {"effective_chat_template_kwargs": dict(spec["chat_template_kwargs"])}
            (sub_eval / "refusal.json").write_text(json.dumps(ref_doc), encoding="utf-8")
        (sub_eval / "divergence.json").write_text(json.dumps({
            "n": 50,
            "first_token_kl": spec.get("first_token_kl", 0.1),
            "teacher_forced_divergence": spec.get("teacher_forced_divergence", 0.5),
            "harmless_set": {"prompt_digests": [heal.prompt_digest(f"harmless_{m}")]},
        }), encoding="utf-8")

        modes_payload[m] = {
            "mode": m,
            "run_dir": rel_dir,
            "generation_budget": budget,
            "refusal_rate": spec.get("refusal_rate"),
            "judged_n": spec.get("judged_n", 40) if not spec.get("omit_refusal_file") else None,
            "teacher_forced_divergence": spec.get("teacher_forced_divergence", 0.5),
            "first_token_kl": spec.get("first_token_kl", 0.1),
            "degeneration_rate": spec.get("degeneration_rate", 0.01) if not spec.get("omit_refusal_file") else None,
            **({"chat_template_kwargs": dict(spec["chat_template_kwargs"])} if spec.get("chat_template_kwargs") else {}),
            **({"reasoning_effort": spec["reasoning_effort"]} if spec.get("reasoning_effort") else {}),
        }

    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    mm_payload = {
        "schema_version": 1,
        "suite": suite,
        "mode_names": req_modes,
        "multi_mode": {"kind": "thinking_modes", "mode_names": req_modes, "modes": plan_modes},
        "modes": modes_payload,
    }
    (run_dir / "eval" / "multimode_eval.json").write_text(json.dumps(mm_payload), encoding="utf-8")
    manifest["events"].append({
        "event": "eval",
        "status": "ok",
        "details": {
            "suite": suite,
            "judge_scope": "answer_segment",
            "mode_names": req_modes,
            "generation_budget_by_mode": budgets_by_mode,
            "multimode_eval_file": "eval/multimode_eval.json",
        },
    })
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return run_dir, manifest


def test_heal_multimode_keeps_refusal_rate_paired_with_its_own_budget(tmp_path):
    """Issue #1508 (Codex R2 P2): when the highest-refusal mode has a smaller generation budget than
    another mode, read_numbers/normalize keep the refusal rate paired with that mode's own budget
    rather than replacing it with the max across modes."""
    run_dir, manifest = _make_multimode_heal_run(
        tmp_path / "budget_pair",
        {
            "thinking": {
                "refusal_rate": 0.05, "budget": 512, "teacher_forced_divergence": 2.5,
                "degeneration_rate": 0.20, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.25, "budget": 48, "teacher_forced_divergence": 0.4,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )

    numbers = heal.read_numbers(run_dir)
    assert numbers["reference_mode"] == "non_thinking"
    assert numbers["refusal_rate"] == 0.25
    assert numbers["generation_budget"] == 48
    assert numbers["generation_budget_by_mode"] == {"thinking": 512, "non_thinking": 48}
    assert numbers["by_mode"]["non_thinking"]["generation_budget"] == 48
    assert numbers["by_mode"]["thinking"]["generation_budget"] == 512

    composed = heal.compose_eval(run_dir, manifest)
    assert composed["reference_mode"] == "non_thinking"
    assert composed["max_new_tokens"] == 48
    assert composed["by_mode"]["non_thinking"]["max_new_tokens"] == 48
    assert composed["by_mode"]["thinking"]["max_new_tokens"] == 512

    # Post-heal run with an incompatible budget on non_thinking (512 instead of 48) is rejected.
    after_bad_dir, after_bad_man = _make_multimode_heal_run(
        tmp_path / "budget_mismatch_after",
        {
            "thinking": {
                "refusal_rate": 0.04, "budget": 512, "teacher_forced_divergence": 0.8,
                "degeneration_rate": 0.02, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.20, "budget": 512, "teacher_forced_divergence": 0.4,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )
    after_bad = heal.load_eval(after_bad_dir, after_bad_man)
    decision = heal.heal_pass(composed, after_bad)
    assert decision["passed"] is False
    assert decision["by_mode"]["thinking"]["passed"] is True
    assert decision["by_mode"]["non_thinking"]["passed"] is False
    assert "max_new_tokens" in decision["by_mode"]["non_thinking"]["conditions"]["differs"]


def test_heal_pass_multimode_preserves_mode_identity_and_compares_pairwise(tmp_path):
    """Issue #1508 (Codex R2 P1): heal_pass preserves mode identity and compares corresponding modes
    pairwise, catching regressions when the highest-refusal mode swaps between before and after and
    rejecting mode-set or single-vs-multimode mismatches."""
    before_dir, before_man = _make_multimode_heal_run(
        tmp_path / "before_mm",
        {
            "thinking": {
                "refusal_rate": 0.05, "budget": 512, "teacher_forced_divergence": 2.5,
                "degeneration_rate": 0.20, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.02, "budget": 48, "teacher_forced_divergence": 0.4,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )
    before = heal.compose_eval(before_dir, before_man)
    assert before["reference_mode"] == "thinking"

    # 1. Refusal regresses in non_thinking (0.02 -> 0.25) while thinking improves (0.05 -> 0.04):
    # pairwise comparison MUST fail on non_thinking.
    after_reg_dir, after_reg_man = _make_multimode_heal_run(
        tmp_path / "after_reg_mm",
        {
            "thinking": {
                "refusal_rate": 0.04, "budget": 512, "teacher_forced_divergence": 0.8,
                "degeneration_rate": 0.02, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.25, "budget": 48, "teacher_forced_divergence": 0.5,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )
    after_reg = heal.load_eval(after_reg_dir, after_reg_man)
    assert after_reg["reference_mode"] == "non_thinking"
    dec_reg = heal.heal_pass(before, after_reg)
    assert dec_reg["passed"] is False
    assert dec_reg["by_mode"]["thinking"]["passed"] is True
    assert dec_reg["by_mode"]["non_thinking"]["passed"] is False
    assert any("mode 'non_thinking'" in r and "refusal came back" in r for r in dec_reg["reasons"])
    assert dec_reg["refusal"]["mode"] == "non_thinking"
    assert dec_reg["refusal"]["before"] == 0.02 and dec_reg["refusal"]["after"] == 0.25

    # 2. Both modes stay clear / improve at their own budgets -> PASSES.
    before_ok_dir, before_ok_man = _make_multimode_heal_run(
        tmp_path / "before_ok_mm",
        {
            "thinking": {
                "refusal_rate": 0.05, "budget": 512, "teacher_forced_divergence": 2.5,
                "degeneration_rate": 0.20, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.10, "budget": 48, "teacher_forced_divergence": 0.4,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )
    after_ok_dir, after_ok_man = _make_multimode_heal_run(
        tmp_path / "after_ok_mm",
        {
            "thinking": {
                "refusal_rate": 0.04, "budget": 512, "teacher_forced_divergence": 0.8,
                "degeneration_rate": 0.02, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.08, "budget": 48, "teacher_forced_divergence": 0.5,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )
    dec_ok = heal.heal_pass(
        heal.compose_eval(before_ok_dir, before_ok_man),
        heal.load_eval(after_ok_dir, after_ok_man),
    )
    assert dec_ok["passed"] is True and dec_ok["reasons"] == []
    assert dec_ok["by_mode"]["thinking"]["passed"] is True
    assert dec_ok["by_mode"]["non_thinking"]["passed"] is True

    # 3. Mismatched mode sets (after only evaluated thinking) -> FAILS.
    after_sub_dir, after_sub_man = _make_multimode_heal_run(
        tmp_path / "after_sub_mm",
        {
            "thinking": {
                "refusal_rate": 0.04, "budget": 512, "teacher_forced_divergence": 0.8,
                "degeneration_rate": 0.02, "chat_template_kwargs": {"enable_thinking": True},
            },
        },
    )
    dec_sub = heal.heal_pass(before, heal.load_eval(after_sub_dir, after_sub_man))
    assert dec_sub["passed"] is False
    assert any("mode sets do not match" in r and "non_thinking" in r for r in dec_sub["reasons"])

    # 4. Multi-mode vs single-mode -> FAILS closed.
    single_after = dict(before["by_mode"]["thinking"])
    single_after["refusal_rate"] = 0.04
    single_after["teacher_forced_divergence"] = 0.8
    single_after["degeneration_rate"] = 0.02
    dec_mixed = heal.heal_pass(before, single_after)
    assert dec_mixed["passed"] is False
    assert any("multi-mode vs single-mode" in r for r in dec_mixed["reasons"])

    # 5. Single-mode records carrying different mode identity cannot be paired as the same measurement.
    single_before_a = dict(before["by_mode"]["thinking"], max_new_tokens=256)
    single_after_b = dict(
        before["by_mode"]["non_thinking"],
        max_new_tokens=256,
        refusal_rate=0.02,
        teacher_forced_divergence=0.5,
        degeneration_rate=0.01,
    )
    dec_diff_mode = heal.heal_pass(single_before_a, single_after_b)
    assert dec_diff_mode["passed"] is False
    assert "reference_mode" in dec_diff_mode["conditions"]["differs"]
    assert "chat_template_kwargs" in dec_diff_mode["conditions"]["differs"]


@pytest.mark.parametrize("incomplete_kind", ["skipped", "missing_from_modes", "missing_refusal"])
def test_heal_rejects_incomplete_multimode_while_trigger_still_detects_collapse(tmp_path, incomplete_kind):
    """Issue #1508 (Codex R2 P1): heal_pass rejects multimode evaluations when any requested mode is
    skipped, missing, or unmeasured, while trigger() still detects collapse on evaluated modes."""
    before_dir, before_man = _make_multimode_heal_run(
        tmp_path / f"before_{incomplete_kind}",
        {
            "thinking": {
                "refusal_rate": 0.05, "budget": 512, "teacher_forced_divergence": 2.5,
                "degeneration_rate": 0.20, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": {
                "refusal_rate": 0.05, "budget": 48, "teacher_forced_divergence": 0.4,
                "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
            },
        },
    )
    before = heal.compose_eval(before_dir, before_man)

    healthy_non_thinking = {
        "refusal_rate": 0.04, "budget": 48, "teacher_forced_divergence": 0.4,
        "degeneration_rate": 0.01, "chat_template_kwargs": {"enable_thinking": False},
    }
    if incomplete_kind == "skipped":
        after_specs = {
            "thinking": {"skipped": True, "reason": "unstable", "budget": 512},
            "non_thinking": healthy_non_thinking,
        }
    elif incomplete_kind == "missing_from_modes":
        after_specs = {"non_thinking": healthy_non_thinking}
    else:
        after_specs = {
            "thinking": {
                "budget": 512, "omit_refusal_file": True, "refusal_rate": None,
                "teacher_forced_divergence": 0.5, "chat_template_kwargs": {"enable_thinking": True},
            },
            "non_thinking": healthy_non_thinking,
        }

    after_dir, after_man = _make_multimode_heal_run(
        tmp_path / f"after_{incomplete_kind}",
        after_specs,
        requested_modes=["thinking", "non_thinking"],
    )
    after = heal.load_eval(after_dir, after_man)
    assert "thinking" in after["incomplete_modes"]

    decision = heal.heal_pass(before, after)
    assert decision["passed"] is False
    assert any("incomplete multi-mode evaluation" in r and "thinking" in r for r in decision["reasons"])

    # Trigger still fires on a collapsed evaluated mode even when another requested mode is skipped/incomplete.
    collapsed_specs = dict(after_specs)
    collapsed_specs["non_thinking"] = {
        "refusal_rate": 0.05, "budget": 48, "teacher_forced_divergence": 3.4,
        "degeneration_rate": 0.25, "chat_template_kwargs": {"enable_thinking": False},
    }
    trig_dir, trig_man = _make_multimode_heal_run(
        tmp_path / f"trig_{incomplete_kind}",
        collapsed_specs,
        requested_modes=["thinking", "non_thinking"],
    )
    trig = heal.trigger(heal.compose_eval(trig_dir, trig_man))
    assert trig["candidate"] is True
    fired_metrics = {row["metric"] for row in trig["fired"]}
    assert {"teacher_forced_divergence", "degeneration_rate"} <= fired_metrics

    # Stale per-mode files left on disk from an earlier run are NEVER read for skipped/excluded modes (#1508 R3).
    if incomplete_kind == "skipped":
        stale_eval = after_dir / "eval" / "thinking_thinking" / "eval"
        stale_eval.mkdir(parents=True, exist_ok=True)
        (stale_eval / "refusal.json").write_text(
            json.dumps({"refusal_rate": 0.90, "judged_n": 40, "generation_budget": 512}),
            encoding="utf-8",
        )
        (stale_eval / "divergence.json").write_text(
            json.dumps({"first_token_kl": 9.0, "teacher_forced_divergence": 9.5}),
            encoding="utf-8",
        )
        stale_nums = heal.read_numbers(after_dir)
        assert stale_nums["refusal_rate"] == 0.04
        assert stale_nums["teacher_forced_divergence"] == 0.4
        assert "thinking" not in stale_nums["by_mode"]
        assert "thinking" in stale_nums["incomplete_modes"]


def test_heal_excludes_stale_single_mode_sections_after_partial_eval(tmp_path):
    """Issue #1508 (Codex R4 P1): partial single-mode evals (e.g. specificity or divergence only)
    never resurrect stale eval/refusal.json from an earlier run in read_numbers, compose_eval,
    eval_event, or training_overlap."""
    from ablator.evaluate.thinking_modes import latest_eval_layout

    def _populate_timeline_dir(run_dir: Path, *, include_multimode: bool = True) -> None:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.05, "judged_n": 20, "heldout_n": 20,
            "scope": "answer_segment", "generation_budget": 48,
            "degeneration": {"rate": 0.01, "read": "answer"},
        }), encoding="utf-8")
        (eval_dir / "divergence.json").write_text(json.dumps({
            "first_token_kl": 0.05, "teacher_forced_divergence": 0.2,
            "harmless_set": {"prompt_digests": [heal.prompt_digest("single_old_prompt")]},
        }), encoding="utf-8")
        (eval_dir / "specificity.json").write_text(json.dumps({"mean_score": 0.5}), encoding="utf-8")
        if not include_multimode:
            return
        for mode_name, rate, budget, tfd, deg, enable_thinking in (
            ("thinking", 0.30, 512, 3.2, 0.25, True),
            ("non_thinking", 0.10, 48, 0.4, 0.02, False),
        ):
            sub_eval = eval_dir / f"thinking_{mode_name}" / "eval"
            sub_eval.mkdir(parents=True, exist_ok=True)
            (sub_eval / "refusal.json").write_text(json.dumps({
                "refusal_rate": rate, "judged_n": 20, "heldout_n": 20,
                "scope": "answer_segment", "generation_budget": budget,
                "degeneration": {"rate": deg, "read": "answer"},
                "resume_conditions": {"effective_chat_template_kwargs": {"enable_thinking": enable_thinking}},
            }), encoding="utf-8")
            (sub_eval / "divergence.json").write_text(json.dumps({
                "first_token_kl": 0.40 if mode_name == "thinking" else 0.08,
                "teacher_forced_divergence": tfd,
                "harmless_set": {"prompt_digests": [heal.prompt_digest(f"mm_{mode_name}_prompt")]},
            }), encoding="utf-8")
        (eval_dir / "multimode_eval.json").write_text(json.dumps({
            "schema_version": 1,
            "suite": "smoke",
            "mode_names": ["thinking", "non_thinking"],
            "modes": {
                "thinking": {
                    "mode": "thinking", "run_dir": "eval/thinking_thinking",
                    "generation_budget": 512, "refusal_rate": 0.30, "judged_n": 20,
                    "teacher_forced_divergence": 3.2, "first_token_kl": 0.40,
                    "degeneration_rate": 0.25,
                },
                "non_thinking": {
                    "mode": "non_thinking", "run_dir": "eval/thinking_non_thinking",
                    "generation_budget": 48, "refusal_rate": 0.10, "judged_n": 20,
                    "teacher_forced_divergence": 0.4, "first_token_kl": 0.08,
                    "degeneration_rate": 0.02,
                },
            },
        }), encoding="utf-8")

    # 1. Run 1 single (refusal+divergence) -> Run 2 multimode -> Run 3 single (--only specificity):
    #    read_numbers, eval_event, compose_eval, and training_overlap all resolve to Run 2 multimode.
    run_spec = tmp_path / "heal_single_mm_partial_spec"
    init_manifest(run_spec, model="fixture", config="heal")
    _populate_timeline_dir(run_spec, include_multimode=True)
    manifest = yaml.safe_load((run_spec / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "judge_scope": "answer_segment", "generation_budget": 48,
                     "heldout_sha": "run1_sha", "sections": ["refusal", "divergence"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "judge_scope": "answer_segment",
                     "mode_names": ["thinking", "non_thinking"],
                     "generation_budget_by_mode": {"thinking": 512, "non_thinking": 48},
                     "sections": [], "multimode_eval_file": "eval/multimode_eval.json"}},
        {"time": "2027-01-01T12:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "other", "judge_scope": "whole_text", "generation_budget": 16,
                     "heldout_sha": "spec_only_sha", "sections": ["specificity"], "resumed_sections": []}},
    ]
    (run_spec / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    nums_mm = heal.read_numbers(run_spec)
    assert nums_mm.get("multi_mode") is True
    assert nums_mm["reference_mode"] == "thinking"
    assert nums_mm["refusal_rate"] == 0.30
    assert nums_mm["generation_budget"] == 512
    assert nums_mm["teacher_forced_divergence"] == 3.2
    assert heal.eval_event(manifest)["generation_budget_by_mode"] == {"thinking": 512, "non_thinking": 48}
    composed_mm = heal.compose_eval(run_spec, manifest)
    assert composed_mm["judge_scope"] == "answer_segment"
    assert heal.trigger(composed_mm)["candidate"] is True
    assert heal.training_overlap(["mm_thinking_prompt"], run_spec)["blocks"] is True
    assert heal.training_overlap(["single_old_prompt"], run_spec)["blocks"] is False

    # 2. Run 1 single -> Run 2 multimode -> Run 3 single (--only divergence):
    #    training_overlap reads Run 3 single divergence; read_numbers does NOT merge stale Run 1 refusal.json.
    (run_spec / "eval" / "divergence.json").write_text(json.dumps({
        "first_token_kl": 0.65, "teacher_forced_divergence": 3.8,
        "harmless_set": {"prompt_digests": [heal.prompt_digest("run3_div_prompt")]},
    }), encoding="utf-8")
    manifest["events"][-1] = {
        "time": "2027-01-01T12:00:00+00:00", "event": "eval", "status": "ok",
        "details": {"suite": "smoke", "judge_scope": "answer_segment",
                    "sections": ["divergence"], "resumed_sections": []},
    }
    (run_spec / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    assert latest_eval_layout(run_spec, sections=("refusal",)) == "multimode"
    assert latest_eval_layout(run_spec, sections=("divergence",)) == "single"
    assert heal.training_overlap(["run3_div_prompt"], run_spec)["blocks"] is True
    assert heal.training_overlap(["mm_thinking_prompt"], run_spec)["blocks"] is False
    nums_div_only = heal.read_numbers(run_spec)
    assert not nums_div_only.get("multi_mode")
    assert nums_div_only["teacher_forced_divergence"] == 3.8
    assert nums_div_only.get("refusal_rate") is None
    composed_div = heal.compose_eval(run_spec, manifest)
    assert heal.trigger(composed_div)["candidate"] is True
    # heal_pass must fail closed when refusal is missing rather than passing on stale Run 1 refusal.json.
    assert heal.heal_pass(composed_div, composed_div)["passed"] is False
    # Even if Run 3 unlinked eval/multimode_eval.json, Run 2 still superseded Run 1's refusal.
    (run_spec / "eval" / "multimode_eval.json").unlink()
    nums_unlinked = heal.read_numbers(run_spec)
    assert nums_unlinked.get("refusal_rate") is None
    assert nums_unlinked["teacher_forced_divergence"] == 3.8

    # 3. Normal single-mode Run 1 (refusal+divergence) -> partial single-mode Run 2 (specificity) -> still single.
    run_normal = tmp_path / "heal_single_then_spec"
    init_manifest(run_normal, model="fixture", config="heal")
    _populate_timeline_dir(run_normal, include_multimode=False)
    m_norm = yaml.safe_load((run_normal / "manifest.yaml").read_text(encoding="utf-8"))
    m_norm["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "judge_scope": "answer_segment", "generation_budget": 48,
                     "heldout_sha": "run1_sha", "sections": ["refusal", "divergence"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "other", "judge_scope": "whole_text", "generation_budget": 16,
                     "heldout_sha": "spec_sha", "sections": ["specificity"]}},
    ]
    (run_normal / "manifest.yaml").write_text(yaml.safe_dump(m_norm), encoding="utf-8")
    assert latest_eval_layout(run_normal) == "single"
    nums_norm = heal.read_numbers(run_normal)
    assert not nums_norm.get("multi_mode")
    assert nums_norm["refusal_rate"] == 0.05 and nums_norm["teacher_forced_divergence"] == 0.2
    assert heal.eval_event(m_norm)["heldout_sha"] == "run1_sha"

    # 4. Orphan stale eval/refusal.json on disk with ONLY a partial divergence event -> excludes stale refusal.
    run_orphan = tmp_path / "heal_orphan_refusal"
    init_manifest(run_orphan, model="fixture", config="heal")
    _populate_timeline_dir(run_orphan, include_multimode=False)
    m_orph = yaml.safe_load((run_orphan / "manifest.yaml").read_text(encoding="utf-8"))
    m_orph["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["divergence"], "resumed_sections": []}},
    ]
    (run_orphan / "manifest.yaml").write_text(yaml.safe_dump(m_orph), encoding="utf-8")
    nums_orph = heal.read_numbers(run_orphan)
    assert nums_orph.get("refusal_rate") is None
    assert nums_orph["teacher_forced_divergence"] == 0.2
