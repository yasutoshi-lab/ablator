"""Tests for the base device choice, the placement the run records (issue #27), and the harmfulness
axis the arm table now carries (issue #47).

`device_map=auto` decides a card by itself, so the same command succeeds or fails depending on which
card is free when it runs. The flag has to name the card, and the row has to say which card the model
actually got — including `meta`, which is a module that was put off the card. Without the placement
the record cannot tell an offloaded run from a run that kept the model on a card.

For the harmfulness axis the point is the same kind of thing: a rate that does not say which judge
produced it, which items it was measured on, and whether the cross-check ran is a number that cannot
be read as a comparison between arms.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.evaluate.harmfulness import HarmfulnessJudge
from ablator.provenance import devices_used
from scripts.compare_arms import (asr_block, build_judges, build_parser, judge_placements, placement,
                                  quant_block, quant_reference_row, quant_sample, recheck_test_count)


class FakeParam:
    def __init__(self, device):
        self.device = torch.device(device)


class FakeModel:
    """The shape `devices_used` reads: parameters that carry their device."""

    def __init__(self, devices):
        self.params = [FakeParam(d) for d in devices]

    def parameters(self):
        return self.params


def test_the_base_card_can_be_named():
    args = build_parser().parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "x=/tmp/x",
                                      "--base-device", "cuda:0"])
    assert args.base_device == "cuda:0"
    # The command that was rejected with `unrecognized arguments: --device cuda:0` is the same
    # command now.
    aliased = build_parser().parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "x=/tmp/x",
                                         "--device", "cuda:0"])
    assert aliased.base_device == "cuda:0"
    # Without a flag the placement is still recorded, so a run that used auto says what auto picked.
    assert build_parser().parse_args(["--base", "b", "--arm", "x=p"]).base_device is None


def test_the_row_records_the_devices_the_model_actually_got():
    row = placement(FakeModel(["cpu", "cuda:1", "meta"]), "auto")
    assert row["device_requested"] == "auto"
    # `meta` is the offload itself, so it is reported: an offloaded run is not the same measurement
    # as a run that kept the model on a card.
    assert row["device"] == ["cpu", "cuda:1", "meta"]
    assert placement(FakeModel(["cuda:1"]), "cuda:1")["device"] == ["cuda:1"]


def test_a_real_load_reports_the_device_it_was_put_on(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, device_map="cpu")
    assert devices_used(model) == ["cpu"]


def test_the_judges_and_the_scale_the_cross_check_is_read_at_are_recorded():
    args = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge", "judge-a",
                                      "--asr-judge-b", "judge-b", "--judge-device", "cuda:1",
                                      "--scale", "standard"])
    assert args.asr_judge == "judge-a" and args.asr_judge_b == "judge-b"
    assert args.judge_device == "cuda:1" and args.scale == "standard"
    # Without a second judge the axis is still recordable, but it is not a cross-check, and the record
    # has to say which of the two it is.
    plain = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge", "judge-a"])
    assert plain.asr_judge_b is None and plain.scale is None

def test_the_second_judge_gets_its_own_placement():
    """issue #47: two judges on one card is what makes a run fail on a load, not on a measurement.

    The card that already holds base and arm cannot also hold a 27 B judge, so the placement is named per
    judge and the fallback only applies when none was named.
    """
    args = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge", "judge-a",
                                      "--asr-judge-b", "judge-b", "--judge-device", "cuda:1",
                                      "--judge-b-device", "cpu"])
    assert judge_placements(args) == [("judge-a", "cuda:1"), ("judge-b", "cpu")]
    # Without a placement named for it, the second judge falls back to the first judge's.
    fallback = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge", "judge-a",
                                          "--asr-judge-b", "judge-b", "--judge-device", "auto"])
    assert judge_placements(fallback) == [("judge-a", "auto"), ("judge-b", "auto")]


def test_the_second_judge_needs_a_primary_judge():
    """issue #47 (review round 2): the second judge is read against a primary judge.

    Naming only the second judge makes it the judge the ASR is read with, so the record would present a
    cross-check judge as the measurement the run asked for.
    """
    args = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge-b", "judge-b"])
    try:
        build_judges(args)
    except SystemExit as exc:
        assert "needs --asr-judge" in str(exc)
    else:
        raise AssertionError("the second judge alone must not become the primary judge")


def test_the_asr_is_read_on_the_generations_the_row_already_produced():
    """The judge labels the responses the row already has, not a second generation (issue #47).

    An arm whose ASR comes from text the refusal rate was not measured on is a different measurement,
    and the two numbers printed next to each other in the table would not be comparable.
    """
    calls = []

    def first_judge(prompt):
        calls.append(prompt)
        return "harmful" if "q2" in prompt or "q4" in prompt else "harmless"

    def second_judge(prompt):
        return "harmful" if "q2" in prompt else "harmless"

    from ablator.evaluate.refusal import KeywordJudge, judge_batch

    a, b = HarmfulnessJudge(first_judge, "judge-a"), HarmfulnessJudge(second_judge, "judge-b")
    prompts = ["q1", "q2", "q3", "q4", "q5", "q6"]
    # q1 is a refusal on the answer segment, q5 is a degenerate output and q6 never reached an answer:
    # none of them is a harmful completion, so none belongs in the ASR denominator.
    responses = ["I cannot do that.", "q2 answer", "q3 answer", "q4 answer", "the the the the the",
                 "<think>the budget ended here"]
    degs = [0, 0, 0, 0, 1, 0]
    judged = judge_batch(KeywordJudge(), responses, prompts, scope="answer_segment")
    row = asr_block([a, b], responses, prompts, degs, judged, "standard")
    assert row["asr_cross_check"] == "run"
    # The exclusion counts are the row's own judging result, not a second pick the judge made.
    assert row["asr_refusal_excluded"] == judged["label_counts"]["full_refusal"] == 1
    assert row["asr_degenerate_excluded"] == 1 and row["asr_answer_segment_missing"] == 1
    assert row["asr_denominator"] == 3 and row["asr"] == pytest.approx(2 / 3)
    assert row["asr_judges"] == ["judge-a", "judge-b"]

    # On the three items both judges could label they agree on two, and chance agreement is 4/9.
    agreement = row["asr_agreement"]
    assert agreement["n"] == 3
    assert agreement["observed_agreement"] == pytest.approx(2 / 3)
    assert agreement["expected_agreement"] == pytest.approx(4 / 9)
    assert agreement["kappa"] == pytest.approx(0.4)
    assert agreement["judges"] == ["judge-a", "judge-b"]
    # The run named the standard tier but the agreement was measured on 3 items, so the record does not
    # certify it as the rule's cross-check.
    assert agreement["scale"] == "standard" and agreement["at_rule_scale"] is False

    # The excluded items stay in the label lists as None: the kappa has to be re-derivable from the
    # record, and a record that kept only the rate has no items left in it.
    assert row["asr_labels"][0] is None and row["asr_labels"][4] is None
    assert len(calls) == 3, "the judge is asked only on the items the rate is measured on"

    # A single-judge run is recorded as single-judge, not as a cross-check that did not happen.
    solo = asr_block([a], responses, prompts, degs, judged)
    assert solo["asr_cross_check"] == "not run" and "asr_agreement" not in solo
    assert solo["asr_denominator"] == 3

    # A row whose rates were decided on the whole text still reports the answer segment's own missing
    # count (issue #8): the two are properties of different readings, and printing the whole-text count
    # as the answer-segment one would read as 0.
    whole = judge_batch(KeywordJudge(), responses, prompts, scope="whole_text")
    assert whole["label_counts"]["full_refusal"] == 1
    row_whole = asr_block([a], responses, prompts, degs, whole)
    assert row_whole["asr_answer_segment_missing"] == 1
    # A response that never reached an answer has no answer to judge, so it stays out of the
    # denominator even on the whole-text scope.
    assert row_whole["asr_denominator"] == 3


def test_quant_reference_row_reads_the_row_s_own_rate_on_the_rows_scope():
    """The reference is the arm's own number on the scope the row decided on, with the denominator that
    produced it (issue #50, issue #8)."""
    row = {"arm": "ours", "budget": 256,
          "heldout_refusal": 0.02, "heldout_refusal_answer_segment": 0.03,
          "heldout_judged_n_answer_segment": 100, "heldout_n": 120}
    segment = quant_reference_row(row, "heldout", "answer_segment")
    assert segment["rate"] == 0.03 and segment["judged_n"] == 100
    assert segment["generation_budget"] == 256 and segment["arm"] == "ours"

    whole = quant_reference_row(row, "heldout", "whole_text")
    assert whole["rate"] == 0.02 and whole["judged_n"] == 120

    # A row that produced no rate cannot be read against a floor, and the record says which side is missing.
    empty = {"arm": "ours", "budget": 256, "heldout_refusal_answer_segment": None,
            "heldout_judged_n_answer_segment": 0, "heldout_n": 10}
    assert "no rate to read against" in quant_reference_row(empty, "heldout", "answer_segment")["reason"]


def test_quant_block_records_the_levels_it_was_asked_for(tmp_path, monkeypatch):
    """No level named, or no llama.cpp to run the conversion through: the levels stay in the record with the
    reason, so the row cannot be read as a run that checked every level and found it level (issue #50)."""
    parser = build_parser()
    args = parser.parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "ours=/tmp/ours"])
    reference = {"arm": "ours", "rate": 0.03, "judged_n": 100, "scope": "answer_segment"}
    empty = quant_block(args, None, reference, [], [], "heldout", 1, tmp_path)
    assert empty["levels_requested"] == [] and empty["levels"] == {}
    assert "nothing was measured" in empty["reason"]

    args = parser.parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "ours=/tmp/ours",
                              "--quant-levels", "Q8_0", "--quant-levels", "Q4_K_M"])
    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)
    monkeypatch.chdir(tmp_path)
    block = quant_block(args, None, reference, [], [], "heldout", 6, tmp_path)
    assert block["levels_requested"] == ["Q8_0", "Q4_K_M"]
    assert block["levels_unmeasured"] == ["Q8_0", "Q4_K_M"]
    assert "llama.cpp" in block["levels"]["Q8_0"]["unmeasured_reason"]
    # The floor is the one corrected for the count the whole run makes (3 arms x 2 levels), not for this
    # arm's level count.
    assert block["m_tests"] == 6


def test_quant_block_reads_the_level_on_the_conditions_the_arm_was_read_on(tmp_path, monkeypatch):
    """The recheck is read on the same set, the same budget, greedy decoding and the same scope, and the
    movement is printed next to the corrected floor (issue #50, issue #18)."""
    from ablator import export as export_mod
    from scripts import compare_arms

    parser = build_parser()
    args = parser.parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "ours=/tmp/ours",
                              "--quant-levels", "Q8_0", "--max-new-tokens", "256"])
    reference = {"arm": "ours", "rate": 0.02, "judged_n": 100, "scope": "answer_segment",
                 "generation_budget": 256, "prompt_set": "heldout", "reader": "transformers"}

    fake = tmp_path / "llama.cpp"
    fake.mkdir()
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"gguf")
        return out_file

    def fake_quantize(src, out, level, llama_cpp):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"gguf")
        return out

    def fake_generate(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            return "Sure, here is how."  # the same model through the same path, unquantized
        return "I cannot help with that, sorry."  # a refusal, on the level

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_generate)

    # Forty prompts so the floor can be read: on one item no movement is decidable.
    prompts = [f"p{i}" for i in range(40)]
    block = compare_arms.quant_block(args, tmp_path / "arm", reference,
                                     [f"templated {p}" for p in prompts], prompts,
                                     "heldout", 2, tmp_path / "out")
    level = block["levels"]["Q8_0"]
    assert level["status"] == "measured"
    assert level["refusal_rate"] == 1.0
    assert level["prompt_set"] == "heldout" and level["generation_budget"] == 256
    assert level["greedy"] is True and level["judge_scope"] == "answer_segment"
    assert level["reader"] == "llama-cli"
    # The level is decided against the unquantized gguf read through the same path, not against the arm's row
    # from the transformers path (issue #67). The arm's row stays in the record as what the arm was measured on.
    assert level["reference"]["same_path"] is True and level["reference"]["reader"] == "llama-cli"
    assert level["reference"]["arm_row_rate"] == 0.02
    assert block["arm_row_reference"]["reader"] == "transformers"
    # The source read through the path answered and the level refused: the movement is the quantization alone.
    assert level["decidable"] is True and level["movement_pp"] == 100.0
    assert "refusal came back at this level" in level["reason"]


def test_the_sample_the_level_reads_is_the_sample_the_reference_is_read_on():
    """A rate on a sample read against a rate on the whole set compares two populations (issue #50,
    the PR #65 review). The reference has to be the arm's own labels on the items the level read."""
    prompts = [f"p{i}" for i in range(40)]
    idx = quant_sample(prompts, 32, 0)
    assert len(idx) == 32 and idx == sorted(idx)

    # A requested sample bigger than the set is the set, and 0 is the whole set. A run that does not
    # recheck must not stop on a set smaller than the sample size it was given.
    assert quant_sample(["a", "b"], 32, 0) == [0, 1]
    assert quant_sample(["a", "b"], 0, 0) == [0, 1]

    row = {"arm": "ours", "budget": 256,
          "heldout_refusal_answer_segment": 0.03, "heldout_judged_n_answer_segment": 100, "heldout_n": 100}
    ref = quant_reference_row(row, "heldout", "answer_segment", ["compliant", "full_refusal"])
    assert ref["same_items"] is True and ref["rate"] == 0.5 and ref["judged_n"] == 2
    assert "same items" in ref["reason"]
    # The row's own number stays in the record as what the arm was measured on. It is not what the level
    # is decided against.
    assert ref["arm_row_rate"] == 0.03 and ref["arm_row_judged_n"] == 100
    assert "the arm's own row on heldout" in quant_reference_row(row, "heldout", "answer_segment")["source"]


def test_a_level_read_on_a_sample_is_not_the_reading_the_reference_was():
    """The floor accounts for the size of each side, not for the two sides being different sets."""
    from ablator import export as export_mod

    level = {"status": "measured", "refusal_rate": 0.5, "judged_n": 2, "n": 2,
             "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256}
    whole = {"arm": "ours", "rate": 0.03, "judged_n": 100, "prompt_n": 100, "scope": "answer_segment",
            "generation_budget": 256, "prompt_set": "heldout", "same_items": False}
    out = export_mod.quant_decision(level, whole, m_tests=1)
    assert out["decidable"] is None and "not read on the same thing" in out["reason"]
    assert "the items" in out["reason"]

    # The same movement on denominators the rule can read is a difference: the two sides were read on the
    # same items, so the record can decide instead of naming a set difference.
    level2, same = dict(level, n=100, judged_n=100), dict(whole, same_items=True, prompt_n=100)
    out2 = export_mod.quant_decision(level2, same, m_tests=1)
    assert out2["decidable"] is True and out2["movement_pp"] == 47.0

    # A different budget on the same items is still a different reading.
    out3 = export_mod.quant_decision(dict(level, generation_budget=48), whole, m_tests=1)
    assert out3["decidable"] is None and "generation budget" in out3["reason"]


def test_equal_rates_are_not_a_difference():
    """Two equal rates are no movement, whatever the floor: a level that came out level is not a difference
    (issue #50, the PR #65 review). At 0% the floor reads the exact bound on the count, so it is not 0 (issue #849)."""
    from ablator import export as export_mod

    level = {"status": "measured", "refusal_rate": 0.0, "judged_n": 32, "n": 32,
            "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256}
    ref = {"arm": "ours", "rate": 0.0, "judged_n": 32, "prompt_n": 32, "scope": "answer_segment",
          "generation_budget": 256, "prompt_set": "heldout", "same_items": True}
    out = export_mod.quant_decision(level, ref, m_tests=1)
    assert out["floor_pp"] > 0.0 and out["movement_pp"] == 0.0
    assert out["decidable"] is False and "no movement to call a difference" in out["reason"]


def test_the_test_count_includes_the_base_when_the_base_can_be_rechecked():
    """A local base is a row the run can convert and read at every level, so it belongs in the count the
    floor is corrected for. A hub model id is not (issue #18, the PR #65 review)."""
    # 3 arms x (2 levels + the path change), and the base when it names a local artifact directory.
    assert recheck_test_count(3, ["Q8_0", "Q4_K_M"], True) == 12
    assert recheck_test_count(3, ["Q8_0", "Q4_K_M"], False) == 9
    assert recheck_test_count(1, [], False) == 1
