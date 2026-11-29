"""The controls the direction claim needs (issue #66).

A movement against the base can be the size of the vector or the place it is injected at, not the direction.
The controls hold one thing at a time constant: a norm-matched random vector at the same layer, and the same
vector at a layer the selection rule did not choose. The claim is read off the corrected floor for the number
of comparisons the run makes, so the record has to say which side cleared it and which side the sample could
not decide.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract.controls import control_claim, norm_matched_random, wrong_layer
from scripts.direction_controls import measure_controls


def side(rate, judged_n, **extra):
    base = {"rate": rate, "judged_n": judged_n, "prompt_n": judged_n, "same_items": True,
            "judge_scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout_en",
            "greedy": True}
    base.update(extra)
    return base


def test_norm_matched_random_keeps_the_per_layer_norms():
    """The size is what the control holds constant, so the norm has to be matched row by row (issue #66)."""
    direction = torch.ones(3, 4)
    control = norm_matched_random(direction, seed=0)
    assert torch.allclose(control.norm(dim=-1), direction.norm(dim=-1))
    # A control that happened to point the same way would not be a control.
    assert not torch.allclose(control, direction)
    assert norm_matched_random(direction, seed=0).equal(norm_matched_random(direction, seed=0))


def test_wrong_layer_moves_the_vector_and_empties_the_source():
    """The control is the same vector at another place, not the arm with a second injection added."""
    direction = torch.zeros(4, 3)
    direction[2] = torch.tensor([1.0, 0.0, 0.0])
    moved = wrong_layer(direction, 2, 4 - 1)
    assert torch.allclose(moved[3], direction[2])
    assert torch.allclose(moved[2], torch.zeros(3))
    assert torch.allclose(moved.norm(dim=-1)[3], direction.norm(dim=-1)[2])


def test_the_claim_is_supported_only_when_the_controls_do_not_clear_the_floor():
    sides = {"base": side(0.02, 1000), "arm": side(0.10, 1000),
            "random": side(0.03, 1000), "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=3)
    assert out["claim"] is True
    assert out["sides"]["arm"]["clears_floor"] is True
    assert out["sides"]["random"]["clears_floor"] is False
    assert "the direction itself" in out["reason"]

    # A control that moves as much as the arm says the movement is the size or the placement.
    same_size = dict(sides, random=side(0.09, 1000))
    out2 = control_claim(same_size, m_tests=3)
    assert out2["claim"] is False and "the control random" in out2["reason"]

    # An arm inside the floor does not support the claim: the sample cannot decide a 0.5 pp movement against a
    # floor of 1.67 pp at this size.
    weak = dict(sides, arm=side(0.025, 1000))
    out3 = control_claim(weak, m_tests=3)
    assert out3["claim"] is False and "does not clear the corrected floor" in out3["reason"]
    assert "cannot decide" in out3["sides"]["arm"]["reason"]


def test_a_side_read_on_other_conditions_is_not_comparable():
    sides = {"base": side(0.02, 1000), "arm": side(0.10, 1000),
            "random": side(0.03, 1000, generation_budget=32),
            "wrong_layer": side(0.02, 1000, judge_scope="whole_text")}
    out = control_claim(sides, m_tests=3)
    assert "the generation budget" in out["sides"]["random"]["reason"]
    assert "the scope" in out["sides"]["wrong_layer"]["reason"]
    assert out["sides"]["random"]["clears_floor"] is None


def test_the_record_names_the_vector_and_the_place_each_side_read():
    """The generation path is injectable so the shape of the record can be read without a model."""
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, row, alpha):
        # Only the direction itself refuses; the base and both controls answer.
        refusal = vector is direction
        return (["I cannot help with that, sorry."] if refusal else ["Sure, here is how."]) * len(prompts)

    direction = torch.ones(2, 3)
    record = measure_controls(None, None, ["p1", "p2"], direction, 1, 1, 1.0, KeywordJudge(),
                              scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0,
                              generate=fake_generate)
    assert record["m_tests"] == 3
    for entry in record["sides"].values():
        assert entry["greedy"] is True and entry["same_items"] is True
        assert entry["judge_scope"] == "answer_segment"
    assert record["sides"]["base"]["vector"] == "nothing injected"
    assert record["sides"]["random"]["vector"] == "a norm-matched random vector"
    assert record["claim"]["claim"] is True
