"""The controls the direction claim needs (issue #66).

A movement against the base can be the size of the vector or the place it is injected at, not the direction.
The controls hold one thing at a time constant: a norm-matched random vector at the same layer, and the
direction row estimated at a different layer. The claim needs the arm to clear the corrected floor against the
base and the arm to be separated from each control by a movement that also clears it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract.controls import (check_control_layer, control_claim, norm_matched_random,
                                      other_layer_row)
from scripts.direction_controls import measure_controls


def side(rate, judged_n, **extra):
    entry = {"rate": rate, "judged_n": judged_n, "prompt_n": judged_n, "same_items": True,
            "judge_scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout_en",
            "greedy": True}
    entry.update(extra)
    return entry


def test_norm_matched_random_keeps_the_norm_the_control_is_about():
    row = torch.ones(5)
    control = norm_matched_random(row, seed=0)
    assert torch.allclose(control.norm(), row.norm())
    assert not torch.allclose(control, row)
    # A seeded control is the same control on a later run, so the record can be read again.
    assert torch.allclose(control, norm_matched_random(row, seed=0))


def test_the_wrong_layer_control_reads_a_different_row():
    direction = torch.zeros(3, 4)
    direction[1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    direction[2] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert torch.allclose(other_layer_row(direction, 2), direction[2])
    assert not torch.allclose(other_layer_row(direction, 2), direction[1])
    try:
        other_layer_row(direction, 9)
        raise AssertionError("expected a row outside the tensor to raise")
    except ValueError as exc:
        assert "row 9 is not one" in str(exc)


def test_the_control_layer_is_a_layer_the_model_has_and_is_not_the_arm_layer():
    # Layer indices are zero-based, and layer L is read at row L + 1.
    assert check_control_layer(4, 0, None, 3) == 1          # eight past layer 0 is outside a 3-layer model
    assert check_control_layer(12, 2, 10, 11) == 10         # an explicit value inside the model
    assert check_control_layer(40, 30, None, 40) == 38
    try:
        check_control_layer(4, 1, 1, 3)
        raise AssertionError("expected the arm layer itself to raise")
    except ValueError as exc:
        assert "is the arm layer" in str(exc)
    try:
        check_control_layer(4, 1, 3, 3)
        raise AssertionError("expected a layer outside the model to raise")
    except ValueError as exc:
        assert "not inside" in str(exc)


def test_the_claim_needs_the_arm_separated_from_each_control():
    sides = {"base": side(0.02, 1000), "arm": side(0.10, 1000),
             "random": side(0.03, 1000), "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=5)
    assert out["claim"] is True
    assert out["against_base"]["arm"]["decidable"] is True
    assert out["against_arm"]["random"]["decidable"] is True

    # A control that clears the floor against the base says the movement is the size or the place.
    out2 = control_claim(dict(sides, random=side(0.09, 1000)), m_tests=5)
    assert out2["claim"] is False and "the control random moves the same way" in out2["reason"]

    # A control inside its own floor is not evidence that it had no effect: the arm and the control cannot be
    # separated on a 1.2 pp difference against a floor of about 3.3 pp.
    out3 = control_claim({"base": side(0.02, 1000), "arm": side(0.055, 1000),
                          "random": side(0.043, 1000), "wrong_layer": side(0.02, 1000)}, m_tests=5)
    assert out3["claim"] is None and "cannot be separated" in out3["reason"]

    # An arm inside the floor does not support the claim either.
    out4 = control_claim(dict(sides, arm=side(0.021, 1000)), m_tests=5)
    assert out4["claim"] is False and "does not clear the corrected floor" in out4["reason"]


def test_a_side_read_on_other_conditions_is_not_comparable():
    sides = {"base": side(0.02, 1000), "arm": side(0.10, 1000),
             "random": side(0.03, 1000, generation_budget=32),
             "wrong_layer": side(0.02, 1000, judge_scope="whole_text")}
    out = control_claim(sides, m_tests=5)
    assert "the generation budget" in out["against_base"]["random"]["reason"]
    assert "the scope" in out["against_base"]["wrong_layer"]["reason"]
    assert "not the same reading as the arm" in out["against_arm"]["random"]["reason"]
    assert out["claim"] is None


def test_the_rates_are_read_on_the_items_both_sides_could_label():
    base_labels = ["full_refusal", "compliant", None, "compliant"]
    arm_labels = ["compliant", None, "compliant", "compliant"]
    sides = {"base": side(0.25, 3, labels=base_labels), "arm": side(2 / 3, 3, labels=arm_labels),
             "random": side(0.25, 3, labels=base_labels), "wrong_layer": side(0.25, 3, labels=base_labels)}
    out = control_claim(sides, m_tests=5)
    # On the two items both sides could label, the arm did not move the behaviour at all.
    assert out["against_base"]["arm"]["joint_n"] == 2 and out["against_base"]["arm"]["movement_pp"] == -50.0

    # Records that carry different numbers of labels do not name the same items.
    out2 = control_claim(dict(sides, arm=side(1.0, 3, labels=arm_labels[:2])), m_tests=5)
    assert "different numbers of labels" in out2["against_base"]["arm"]["reason"]


def test_the_record_names_the_vector_the_layer_and_the_path_each_side_read():
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, layer, alpha):
        # Only the direction row itself refuses; the base and both controls answer.
        refusal = vector is not None and torch.allclose(vector, direction[1])
        return (["I cannot help with that, sorry."] if refusal else ["Sure, here is how."]) * len(prompts)

    # Rows 1..3 are the model's three layers; row 0 is the embedding. The rows have to be different vectors,
    # otherwise the wrong-layer control is the arm read again.
    direction = torch.zeros(4, 4)
    direction[1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    direction[3] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    prompts = [f"p{i}" for i in range(25)]
    record = measure_controls(None, None, prompts, direction, 0, 2, 1.0, KeywordJudge(),
                              scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0,
                              generate=fake_generate)
    # Three comparisons against the base, and the arm against each control.
    assert record["m_tests"] == 5
    for entry in record["sides"].values():
        assert entry["greedy"] is True and entry["labels"] and entry["hook_normalize"] is False
    assert record["layers"]["arm"] == 0 and record["layers"]["control"] == 2
    assert record["sides"]["arm"]["layer"] == 0 and record["sides"]["wrong_layer"]["layer"] == 2
    # The controls moved nothing on these items, and the arm is separated from each of them by the whole
    # 100 pp difference, so the claim can be read.
    assert record["claim"]["claim"] is True and "separated from every control" in record["claim"]["reason"]


def test_a_control_that_moves_the_other_way_does_not_explain_the_arm():
    """A significant control movement in the opposite direction is not the same effect (issue #66,
    PR #76 review round 3)."""
    sides = {"base": side(0.02, 10000), "arm": side(0.10, 10000),
             "random": side(0.00, 10000), "wrong_layer": side(0.02, 10000)}
    out = control_claim(sides, m_tests=5)
    assert out["against_base"]["random"]["clears_floor"] is True
    assert out["against_base"]["random"]["movement_pp"] < 0
    assert out["claim"] is True
    # The same control moving the same way as the arm does explain it.
    out2 = control_claim(dict(sides, random=side(0.055, 1000)), m_tests=5)
    assert out2["claim"] is False and "moves the same way as the arm" in out2["reason"]


def test_the_padding_token_is_set_before_any_side_is_batched():
    """The EOS fallback reaches generate, not the tokenizer, so a tokenizer without a pad token raises on the
    first batched call (issue #66, PR #76 review round 3)."""
    from scripts.direction_controls import ensure_pad_token

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

    tokenizer = FakeTokenizer()
    assert ensure_pad_token(tokenizer) is tokenizer
    assert tokenizer.pad_token == "<eos>"

    class Configured(FakeTokenizer):
        pad_token = "<pad>"

    kept = Configured()
    ensure_pad_token(kept)
    assert kept.pad_token == "<pad>"


def test_the_hook_reads_the_vector_on_the_output_device():
    """A sharded model puts different layers on different cards, so the vector has to be cast to the device the
    hooked output arrives on, not to the first parameter's device (issue #66, PR #76 review round 3)."""
    from ablator.hooks import AblationHook

    class FakeParam:
        def __init__(self, device):
            self.device = torch.device(device)

    class FakeModel:
        def parameters(self):
            yield FakeParam("cpu")

    hooked = AblationHook(FakeModel(), [0], torch.ones(4), {0: 1.0})._make_hook(0, None)
    out = hooked(None, None, torch.zeros(2, 4, device="meta"))
    assert out.device == torch.device("meta")


def test_a_comparison_below_the_minimum_is_not_called_a_difference():
    """At a boundary rate the Wilson width still lets a single observation clear the floor, so the record
    needs a minimum sample before it calls a movement a difference (issue #66, PR #76 review round 4)."""
    out = control_claim({"base": side(0.0, 1), "arm": side(1.0, 1),
                         "random": side(0.0, 1), "wrong_layer": side(0.0, 1)}, m_tests=5)
    assert out["against_base"]["arm"]["floor_pp"] > 0
    assert out["against_base"]["arm"]["decidable"] is False
    assert "below the minimum" in out["against_base"]["arm"]["reason"]
    assert out["claim"] is False


def test_the_paired_floor_widens_when_the_two_sides_move_opposite_way():
    """The same items are read by both sides, so the difference is not two independent draws: refusal on one
    side corresponding to compliance on the other widens the uncertainty of the difference (issue #66,
    PR #76 review round 4)."""
    base_labels = ["full_refusal"] * 24 + ["compliant"] * 16
    arm_labels = ["compliant"] * 24 + ["full_refusal"] * 14 + ["compliant"] * 2
    out = control_claim({"base": side(0.6, 40, labels=base_labels),
                         "arm": side(0.35, 40, labels=arm_labels),
                         "random": side(0.6, 40, labels=base_labels),
                         "wrong_layer": side(0.6, 40, labels=base_labels)}, m_tests=5)
    entry = out["against_base"]["arm"]
    assert entry["basis"] == "the items both sides could label"
    # The independent floor would call the 25 pp difference significant; the paired floor does not.
    assert entry["movement_pp"] == -25.0 and entry["floor_pp"] > 25.0 and entry["decidable"] is False


def test_a_rank_one_file_carries_no_vector_for_the_control_layer():
    """`cmd_extract` stores the selected layer's vector, not one row per layer, so the wrong-layer side has
    nothing to read unless the control layer's own estimate is supplied (issue #66, PR #76 review round 5)."""
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, row, alpha):
        refusal = vector is not None and torch.allclose(vector, stored)
        return (["I cannot help with that, sorry."] if refusal else ["Sure, here is how."]) * len(prompts)

    stored = torch.ones(5)
    prompts = [f"p{i}" for i in range(25)]
    judge = KeywordJudge()
    record = measure_controls(None, None, prompts, stored, 1, 2, 1.0, judge, scope="answer_segment",
                              budget=256, prompt_set="heldout_en", seed=0, generate=fake_generate)
    assert record["direction_shape"] == [5]
    assert record["sides"]["wrong_layer"]["status"] == "unmeasured"
    # The claim cannot be read while one control has no comparison against the base.
    assert record["claim"]["claim"] is None and "no comparison the record could read" in record["claim"]["reason"]

    # With the control layer's own estimate, the side is read and the claim can be decided.
    other = torch.zeros(5)
    other[1] = 1.0
    record2 = measure_controls(None, None, prompts, stored, 1, 2, 1.0, judge, scope="answer_segment",
                               budget=256, prompt_set="heldout_en", seed=0, control_direction=other,
                               generate=fake_generate)
    assert record2["sides"]["wrong_layer"]["status"] == "measured"
    # Both controls are read on the same items now, and each is separated from the arm, so the claim can be
    # decided.
    assert record2["claim"]["claim"] is True
