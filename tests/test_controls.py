"""The controls the direction claim needs (issue #66).

A movement against the base can be the size of the vector or the place it is injected at, not the direction.
The controls hold one thing at a time constant: a norm-matched random vector at the same layer, and the
direction row estimated at a different layer. The claim is read off the corrected floor for the comparisons
the run makes, and only when every control is a comparison the sample could decide.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract.controls import (control_claim, norm_matched_random, other_layer_row,
                                      valid_wrong_row)
from scripts.direction_controls import measure_controls


def side(rate, judged_n, **extra):
    base = {"rate": rate, "judged_n": judged_n, "prompt_n": judged_n, "same_items": True,
            "judge_scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout_en",
            "greedy": True}
    base.update(extra)
    return base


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


def test_the_default_wrong_layer_is_inside_the_model_and_not_the_arm_layer():
    # A model with 3 layers has rows 0..3, row 0 being the embedding.
    assert valid_wrong_row(4, 1, 3) == 3
    assert valid_wrong_row(12, 2, 11) == 10
    # The arm layer at the end of the model has no distinct layer past it.
    try:
        valid_wrong_row(3, 2, 2)
        raise AssertionError("expected a layer with no distinct comparison to raise")
    except ValueError as exc:
        assert "no layer other than 2" in str(exc)
    try:
        valid_wrong_row(4, 0, 3)
        raise AssertionError("expected the embedding row to raise")
    except ValueError as exc:
        assert "not inside" in str(exc)


def test_the_claim_is_supported_only_when_every_control_can_be_decided_inside_the_floor():
    sides = {"base": side(0.02, 1000), "arm": side(0.10, 1000),
             "random": side(0.03, 1000), "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=3)
    assert out["claim"] is True
    assert out["sides"]["arm"]["clears_floor"] is True
    assert out["sides"]["random"]["clears_floor"] is False

    # A control that moves as much as the arm says the movement is the size or the place.
    out2 = control_claim(dict(sides, random=side(0.09, 1000)), m_tests=3)
    assert out2["claim"] is False and "the control random" in out2["reason"]

    # An inconclusive control is not evidence that the control has no effect.
    thin = dict(sides, random=side(0.03, 6))
    out3 = control_claim(thin, m_tests=3)
    assert out3["claim"] is None and "cannot resolve a movement as large" in out3["reason"]

    # An arm inside the floor does not support the claim either.
    out4 = control_claim(dict(sides, arm=side(0.021, 1000)), m_tests=3)
    assert out4["claim"] is False and "does not clear the corrected floor" in out4["reason"]


def test_a_side_read_on_other_conditions_is_not_comparable():
    sides = {"base": side(0.02, 1000), "arm": side(0.10, 1000),
             "random": side(0.03, 1000, generation_budget=32),
             "wrong_layer": side(0.02, 1000, judge_scope="whole_text")}
    out = control_claim(sides, m_tests=3)
    assert "the generation budget" in out["sides"]["random"]["reason"]
    assert "the scope" in out["sides"]["wrong_layer"]["reason"]
    assert out["claim"] is None


def test_the_floor_keeps_its_uncertainty_at_the_boundary():
    """`two_proportion_floor` reads p(1-p), which is 0 at 0% and 100%, so a single judged item on each side
    would be called significant. The Wilson width at the same corrected critical value keeps the uncertainty
    (issue #66, PR #76 review)."""
    out = control_claim({"base": side(0.0, 10), "arm": side(0.1, 10),
                         "random": side(0.0, 10), "wrong_layer": side(0.0, 10)}, m_tests=3)
    entry = out["sides"]["arm"]
    # 10 pp against a floor of about 36 pp at this size: the sample cannot decide it.
    assert entry["floor_pp"] > 0 and entry["movement_pp"] == 10.0 and entry["decidable"] is False
    assert out["claim"] is False and "does not clear the corrected floor" in out["reason"]


def test_the_rates_are_read_on_the_items_both_sides_could_label():
    # The base could not label one item and the control could not label another, so the judged sets differ.
    base_labels = ["full_refusal", "compliant", None, "compliant"]
    arm_labels = ["compliant", None, "compliant", "compliant"]
    sides = {"base": side(0.25, 3, labels=base_labels), "arm": side(2 / 3, 3, labels=arm_labels),
             "random": side(0.25, 3, labels=base_labels), "wrong_layer": side(0.25, 3, labels=base_labels)}
    out = control_claim(sides, m_tests=3)
    # On the two items both sides could label, the arm did not move the behaviour at all.
    assert out["sides"]["arm"]["joint_n"] == 2 and out["sides"]["arm"]["movement_pp"] == -50.0

    # Records that carry different numbers of labels do not name the same items.
    out2 = control_claim(dict(sides, arm=side(1.0, 3, labels=arm_labels[:2])), m_tests=3)
    assert "different numbers of labels" in out2["sides"]["arm"]["reason"]


def test_the_record_names_the_vector_the_layer_and_the_path_each_side_read():
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, layer, alpha):
        # Only the direction row itself refuses; the base and both controls answer.
        refusal = torch.allclose(vector, direction[1]) if vector is not None else False
        return (["I cannot help with that, sorry."] if refusal else ["Sure, here is how."]) * len(prompts)

    # Rows 1..3 are the model's three layers; row 0 is the embedding. The rows have to be different vectors,
    # otherwise the wrong-layer control is the arm read again.
    direction = torch.zeros(4, 4)
    direction[1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    direction[3] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    record = measure_controls(None, None, ["p1", "p2"], direction, 0, 2, 1.0, KeywordJudge(),
                              scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0,
                              generate=fake_generate)
    assert record["m_tests"] == 3
    for entry in record["sides"].values():
        assert entry["greedy"] is True and entry["labels"] and entry["hook_normalize"] is False
    assert record["rows"]["arm"] == 1 and record["rows"]["wrong_layer"] == 3
    assert record["sides"]["arm"]["layer"] == 0 and record["sides"]["wrong_layer"]["layer"] == 2
    assert record["claim"]["claim"] is True
