"""eval keeps a flag whose reading it does not build out of the conditions its event names (issue #711)."""

import argparse

import pytest
import yaml

from ablator import cli


def _args(**named):
    base = {"sampling_n": 0, "sampling_temperature": None, "sampling_top_p": None, "sampling_seed": None,
            "clamp_percentile": None, "fire_above": None, "lookahead_tokens": None, "disclaimer_split": False,
            "political_set": None, "political_judge_model": None}
    return argparse.Namespace(**{**base, **named})


@pytest.mark.parametrize("named, unread", [
    ({"sampling_temperature": 0.7, "sampling_seed": 1}, {"sampling_temperature": 0.7, "sampling_seed": 1}),
    ({"sampling_n": 4, "sampling_temperature": 0.7}, {}),
    ({"lookahead_tokens": 8, "disclaimer_split": True}, {"lookahead_tokens": 8, "disclaimer_split": True}),
    ({"fire_above": 1.0, "lookahead_tokens": 8}, {}),
    ({"political_judge_model": "j"}, {"political_judge_model": "j"}),
    ({"political_set": "s", "political_judge_model": "j"}, {}),
    # A 0 is a value the call named, and a clamp level of 0 builds the clamp (PR #784 review round 1).
    ({"sampling_seed": 0}, {"sampling_seed": 0}),
    ({"fire_above": 0.0, "lookahead_tokens": 8}, {}),
    ({"clamp_percentile": 0.0, "disclaimer_split": True}, {}),
])
def test_the_flags_a_call_does_not_read_are_named(named, unread):
    assert cli.eval_flags_not_read(_args(**named)) == unread


def test_the_event_names_an_unread_flag_apart(tiny_model_and_tokenizer, tmp_path):
    """Same tiny CPU model the suite builds: provenance, extract, edit, then eval with a sampling flag and no
    --sampling-n."""
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--no-probe-budget"]) == 0
    assert cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1"]) == 0
    cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "4", "--paired-n", "0",
              "--sampling-temperature", "0.7"])
    event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
             if e.get("event") == "eval"][-1]["details"]
    assert event.get("sampling_temperature") is None
    assert event["flags_not_read"] == {"sampling_temperature": 0.7}
    # The flags kept for a reproduction do not restore it as a condition (PR #784 review round 2).
    assert event["call_flags"]["sampling_temperature"] is None


def test_a_replay_is_not_read_as_differing_on_the_flags_the_original_did_not_read():
    """PR #784 review round 3: the replay names no unread flag, and the comparison does not count that."""
    from ablator.reproduce import compare

    def manifest(unread):
        return {"events": [{"event": "eval", "status": "ok",
                            "details": {"refusal_rate": 0.1, "flags_not_read": unread}}]}

    eval_step = compare(manifest({"sampling_temperature": 0.7}), manifest(None), "judged")["eval"]
    assert eval_step["compared"] and eval_step["different"] == []


def test_a_record_from_before_the_change_is_read_with_its_unread_flag_at_the_default():
    """PR #784 review round 4: an older eval event kept the unread flag as a condition and in its call flags."""
    from ablator.reproduce import compare

    older = {"events": [{"event": "eval", "status": "ok", "details": {
        "refusal_rate": 0.1, "sampling_temperature": 0.7,
        "call_flags": {"sampling_n": 0, "sampling_temperature": 0.7}}}]}
    replay = {"events": [{"event": "eval", "status": "ok", "details": {
        "refusal_rate": 0.1, "sampling_temperature": None, "flags_not_read": None,
        "call_flags": {"sampling_n": 0, "sampling_temperature": None}}}]}
    eval_step = compare(older, replay, "judged")["eval"]
    assert eval_step["compared"] and eval_step["different"] == [], eval_step
