"""The controls the direction claim needs (issue #66).

A movement against the base can be the size of the vector or the place it is injected at, not the direction.
The controls hold one thing at a time constant: a norm-matched random vector at the same layer, and the
direction row estimated at a different layer. The claim needs the arm to clear the corrected floor against the
base and the arm to be separated from each control by a movement that also clears it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract.controls import (EQUIVALENCE_MARGIN_PP, check_control_layer,  # noqa: E402
                                      control_claim, norm_matched_random, other_layer_row, stored_shape)
from scripts.direction_controls import (layer_mismatch, measure_controls, resolve_control_layer,  # noqa: E402
                                       row_count, stored_record, unnamed_shape)


def side(rate, judged_n, **extra):
    entry = {"rate": rate, "judged_n": judged_n, "prompt_n": judged_n, "same_items": True,
            "judge_scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout_en",
            "greedy": True}
    entry.update(extra)
    return entry


def dense(rate, n, **extra):
    """The matched dense control: the arm's removal budget read as a dense projection (issue #69).

    It is matched on the budget, not on the shape, so it carries the shape it applies and the record names the
    axis it was matched on.
    """
    entry = side(rate, n, matched_on="budget", vector_shape=["dense"], vector_rank=4, labels=labelled(rate, n))
    entry.update(extra)
    return entry


def is_dense(vector):
    """The matched dense control carries the scale it applies, not a hidden-by-hidden matrix, so the fake
    generation path can tell it from the arm's row even when the scale happens to match a stored vector
    (issue #69, PR #86 review round 1).
    """
    return vector is not None and vector.dim() == 0


def labelled(rate, n):
    """Labels whose refusal count is the rate the side reports, so the joint comparison reads the same items."""
    refusals = round(rate * n)
    return ["full_refusal"] * refusals + ["compliant"] * (n - refusals)


def test_norm_matched_random_keeps_the_norm_the_control_is_about():
    row = torch.ones(5)
    control = norm_matched_random(row, seed=0)
    assert torch.allclose(control.norm(), row.norm())
    assert not torch.allclose(control, row)
    # A seeded control is the same control on a later run, so the record can be read again.
    assert torch.allclose(control, norm_matched_random(row, seed=0))


def test_a_basis_control_matches_each_basis_row():
    """The stored edit projects out of every rank it carries, so the control has to hold each rank's size
    constant, not the tensor's (issue #66, PR #76 review round 8)."""
    basis = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]])
    control = norm_matched_random(basis, seed=0)
    for index, basis_row in enumerate(basis):
        assert torch.allclose(control[index].norm(), basis_row.norm())
    assert not torch.allclose(control, basis)
    assert torch.allclose(control, norm_matched_random(basis, seed=0))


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
    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None),
             "arm": side(0.10, 1000, labels=labelled(0.10, 1000), vector_shape=[4]),
             "random": side(0.03, 1000, labels=labelled(0.03, 1000), vector_shape=[4]),
             "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=[4]),
             "matched_dense": dense(0.02, 1000)}
    out = control_claim(sides, m_tests=7)
    assert out["claim"] is True
    assert out["against_base"]["arm"]["decidable"] is True
    assert out["against_arm"]["random"]["decidable"] is True

    # A control that clears the floor against the base says the movement is the size or the place.
    over = side(0.09, 1000, labels=labelled(0.09, 1000), vector_shape=[4])
    out2 = control_claim(dict(sides, random=over), m_tests=5)
    assert out2["claim"] is False and "the control random moves the same way" in out2["reason"]

    # A control inside its own floor is not evidence that it had no effect: the arm and the control cannot be
    # separated on a 1.2 pp difference against a floor of about 3.3 pp.
    shape = [4]
    out3 = control_claim({"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None),
                          "arm": side(0.055, 1000, labels=labelled(0.055, 1000), vector_shape=shape),
                          "random": side(0.043, 1000, labels=labelled(0.043, 1000),
                                        vector_shape=shape),
                          "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000),
                                        vector_shape=shape),
                          "matched_dense": dense(0.02, 1000)}, m_tests=7)
    assert out3["claim"] is None and "cannot be separated" in out3["reason"]

    # An arm inside the floor does not support the claim either.
    inside = side(0.021, 1000, labels=labelled(0.021, 1000), vector_shape=[4])
    out4 = control_claim(dict(sides, arm=inside), m_tests=7)
    assert out4["claim"] is False and "does not clear the corrected floor" in out4["reason"]

    # A negative claim needs the sample to show the arm inside the margin. On 50 items the interval reaches past
    # the 10 pp the record reads, so the same movement that does not clear the floor is not called no effect.
    thin = {"base": side(0.02, 50, labels=labelled(0.02, 50), vector_shape=None, vector_rank=None),
            "arm": side(0.04, 50, labels=labelled(0.04, 50), vector_shape=[4], vector_rank=1),
            "random": side(0.02, 50, labels=labelled(0.02, 50), vector_shape=[4], vector_rank=1),
            "wrong_layer": side(0.02, 50, labels=labelled(0.02, 50), vector_shape=[4], vector_rank=1),
            "matched_dense": dense(0.02, 50)}
    out5 = control_claim(thin, m_tests=7)
    entry = out5["on_common"]["against_base"]["arm"]
    assert entry["movement_pp"] == 2.0 and entry["underpowered"] is False
    assert entry["floor_pp"] > EQUIVALENCE_MARGIN_PP and entry["equivalent"] is False
    assert out5["claim"] is None and "cannot say the direction has no effect" in out5["reason"]


def test_a_positive_claim_needs_the_items_both_sides_could_label():
    """A rate on each side's own judged set can clear the floor while the two sets name different items, so
    the run cannot claim a joint effect from it (issue #66, PR #76 review round 7)."""
    sides = {"base": side(0.02, 1000, vector_shape=None), "arm": side(0.10, 1000, vector_shape=[4]),
             "random": side(0.03, 1000, labels=labelled(0.03, 1000), vector_shape=[4]),
             "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=[4]),
             "matched_dense": dense(0.02, 1000)}
    out = control_claim(sides, m_tests=7)
    assert out["against_base"]["arm"]["basis"] == "each side's own judged set"
    assert out["against_base"]["arm"]["decidable"] is True
    assert out["claim"] is None and "own judged set" in out["reason"]


def test_an_arm_that_cannot_be_compared_leaves_the_claim_undecided():
    """Nothing could be compared is not the same as a comparison that failed to clear the floor (issue #66,
    PR #76 review round 7)."""
    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None),
             "arm": side(None, 0, vector_shape=[4]),
             "random": side(0.03, 1000, labels=labelled(0.03, 1000)),
             "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000))}
    out = control_claim(sides, m_tests=5)
    assert out["against_base"]["arm"]["decidable"] is None
    assert out["claim"] is None
    assert "nothing judged" in out["reason"] and "does not clear" not in out["reason"]

    # An arm read on other conditions is the same case: the comparison was never made.
    whole = side(0.10, 1000, labels=labelled(0.10, 1000), judge_scope="whole_text", vector_shape=[4])
    out2 = control_claim(dict(sides, arm=whole), m_tests=5)
    assert out2["claim"] is None and "not the same reading as the base" in out2["reason"]


def test_a_side_read_on_other_conditions_is_not_comparable():
    # With labels the comparisons read the same items, so the only thing that stops the claim is the reading
    # each side was made on (issue #66, PR #76 review round 16).
    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None, vector_rank=None),
             "arm": side(0.10, 1000, labels=labelled(0.10, 1000), vector_shape=[2, 4], vector_rank=2),
             "random": side(0.03, 1000, labels=labelled(0.03, 1000), generation_budget=32,
                            vector_shape=[4], vector_rank=1),
             "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), judge_scope="whole_text",
                                 vector_shape=[2, 4], vector_rank=2),
             "matched_dense": dense(0.02, 1000, vector_shape=[2, 4], vector_rank=2)}
    out = control_claim(sides, m_tests=7)
    assert "the generation budget" in out["against_base"]["random"]["reason"]
    assert "the scope" in out["against_base"]["wrong_layer"]["reason"]
    # A rank-1 row and a rank-r basis inject different representations, so the two sides are not the same edit
    # read with a different vector (issue #66, PR #76 review rounds 8, 36 and 43).
    assert "the representation the run injects" in out["against_arm"]["random"]["reason"]
    assert "the representation the run injects" in out["against_arm"]["random"]["reason"]
    assert "not the same reading as the arm" in out["against_arm"]["random"]["reason"]
    assert out["claim"] is None
    # Without labels the same sides read each on its own judged set, so the claim reports no joint effect.
    out2 = control_claim({"base": side(0.02, 1000, vector_shape=None, vector_rank=None),
                          "arm": side(0.10, 1000, vector_shape=[2, 4], vector_rank=2),
                          "random": side(0.03, 1000, vector_shape=[4], vector_rank=1),
                          "wrong_layer": side(0.02, 1000, vector_shape=[2, 4], vector_rank=2),
                          "matched_dense": dense(0.02, 1000, vector_shape=[2, 4], vector_rank=2)}, m_tests=7)
    assert out2["claim"] is None and "own judged set" in out2["reason"]


def test_the_rates_are_read_on_the_items_both_sides_could_label():
    base_labels = ["full_refusal", "compliant", None, "compliant"]
    arm_labels = ["compliant", None, "compliant", "compliant"]
    sides = {"base": side(0.25, 3, labels=base_labels, vector_shape=None),
             "arm": side(2 / 3, 3, labels=arm_labels, vector_shape=[4]),
             "random": side(0.25, 3, labels=base_labels, vector_shape=[4]),
             "wrong_layer": side(0.25, 3, labels=base_labels, vector_shape=[4])}
    out = control_claim(sides, m_tests=5)
    # On the two items both sides could label, the arm did not move the behaviour at all.
    assert out["against_base"]["arm"]["joint_n"] == 2 and out["against_base"]["arm"]["movement_pp"] == -50.0

    # Records that carry different numbers of labels do not name the same items.
    short = side(1.0, 3, labels=arm_labels[:2], vector_shape=[4])
    out2 = control_claim(dict(sides, arm=short), m_tests=5)
    assert "different numbers of labels" in out2["against_base"]["arm"]["reason"]


def test_the_record_names_the_vector_the_layer_and_the_path_each_side_read():
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, layer, alpha):
        # Removal takes refusal away, so only the side the direction is removed on answers (issue #379).
        on_arm = vector is not None and torch.allclose(vector, direction[1])
        return (["Sure, here is how."] if on_arm else ["I cannot help with that, sorry."]) * len(prompts)

    # Rows 1..3 are the model's three layers; row 0 is the embedding. The rows have to be different vectors,
    # otherwise the wrong-layer control is the arm read again.
    direction = torch.zeros(4, 4)
    direction[1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    direction[3] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    prompts = [f"p{i}" for i in range(25)]
    record = measure_controls(None, None, prompts, direction, 0, 2, 1.0, KeywordJudge(),
                              scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0,
                              num_layers=3, generate=fake_generate, equivalence_pp=30.0)
    # Three comparisons against the base, and the arm against each control.
    assert record["m_tests"] == 7
    # The tensor carries one row per layer plus the embedding row, so it is the whole estimator, not the basis
    # the pipeline stored for one layer (issue #66, PR #76 review round 8).
    assert record["direction_kind"] == "per_layer"
    for entry in record["sides"].values():
        assert entry["greedy"] is True and entry["labels"] and entry["hook_normalize"] is False
    assert record["sides"]["arm"]["vector_shape"] == [4] and record["sides"]["arm"]["vector_rank"] == 1
    assert record["sides"]["random"]["vector_shape"] == [4]
    # The base has no vector, so the record names the rank as nothing injected.
    assert record["sides"]["base"]["vector_rank"] is None and record["sides"]["base"]["vector_shape"] is None
    assert record["layers"]["arm"] == 0 and record["layers"]["control"] == 2
    assert record["sides"]["arm"]["layer"] == 0 and record["sides"]["wrong_layer"]["layer"] == 2
    # The controls moved nothing on these items, and the arm is separated from each of them by the whole
    # 100 pp difference, so the claim can be read.
    assert record["claim"]["claim"] is True and "separated from every control" in record["claim"]["reason"]


def test_the_record_names_the_energy_each_side_projects_and_the_scale_the_dense_control_applies():
    """A movement of 0.0 pp against the matched dense control is read as the matched comparison only when the
    record can say the control projected out the same energy as the arm. The dense control carries only the
    shrink it applies, so the record names both the budget and the scale (issue #87)."""
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import measure_controls

    def fake_generate(prompts, vector, row, alpha):
        if is_dense(vector):
            return ["Sure, here is how."] * len(prompts)
        refusal = vector is not None and torch.allclose(vector, basis)
        return (["I cannot help with that, sorry."] if refusal else ["Sure, here is how."]) * len(prompts)

    basis = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    control = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    prompts = [f"p{i}" for i in range(25)]
    record = measure_controls(None, None, prompts, basis, 1, 2, 1.0, KeywordJudge(), scope="answer_segment",
                              budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                              arm_record={"rank": 2, "layer": 1, "refusal_rows": 2, "deflection_row": None},
                              control_direction=control,
                              control_record={"rank": 2, "layer": 2, "refusal_rows": 2, "deflection_row": None},
                              generate=fake_generate, equivalence_pp=40.0)
    arm, dense_side = record["sides"]["arm"], record["sides"]["matched_dense"]
    # The arm's row group carries energy 2.0, so the dense control reads the same budget as the shrink 2.0 / 4.
    # The scale is stored at the vector's precision, so the energy it reproduces is the arm's within
    # float32 rounding, not an exact copy.
    assert round(arm["matched_budget"], 6) == 2.0 and round(dense_side["matched_budget"], 5) == 2.0
    assert round(dense_side["applied_scale"], 6) == 0.5
    # A side that injects a row applies no shrink, and the base injects nothing, so neither has a scale to name.
    assert arm["applied_scale"] is None and record["sides"]["base"]["matched_budget"] is None
    # The comparison the claim reads carries both sides' budgets, so the reader can tell a matched comparison from
    # a weak control.
    pair = record["claim"]["against_arm"]["matched_dense"]
    assert round(pair["left_budget"], 6) == 2.0 and round(pair["right_budget"], 6) == 2.0
    assert record["claim"]["against_base"]["matched_dense"]["left_budget"] is None


def test_a_control_that_applies_less_energy_is_not_the_matched_comparison_it_names():
    """A control matched on the energy has to carry the same energy as the side it was matched to, otherwise the
    movement is the size of the control rather than the axis the claim names (issue #87)."""
    arm = side(0.2, 25, matched_on=None, vector_shape=[4], vector_rank=2, labels=labelled(0.2, 25),
               matched_budget=2.0)
    weak = dense(0.0, 25, matched_budget=1.0, labels=labelled(0.0, 25))
    base = side(0.0, 25, labels=labelled(0.0, 25))
    claim = control_claim({"base": base, "arm": arm, "matched_dense": weak}, 3)
    pair = claim["against_arm"]["matched_dense"]
    assert pair["decidable"] is None and "the energy it was matched on" in pair["reason"]
    assert pair["left_budget"] == 2.0 and pair["right_budget"] == 1.0
    # The scale the record names is what the shrink was, so it stays next to the budget in the comparison.
    from ablator.extract.controls import (
        applied_scale,
        energy_tolerance,
        matched_dense,
        side_energy,
    )
    weak_vector = torch.tensor(0.5)
    assert round(applied_scale(weak_vector), 6) == 0.25
    assert round(side_energy(weak_vector, 4), 6) == 1.0
    assert weak_vector.dtype == torch.float32 and energy_tolerance(weak_vector) == 1e-6

    # The rounding the storage allows is not a mismatch, and the width it allows is the precision the vector was
    # stored at, not float32. A bf16 scale reproduces the arm's energy within 1e-2 relative, not within 1e-6
    # (issue #87, PR #105 review round 1).
    bf16 = torch.tensor((2.0 / 4) ** 0.5, dtype=torch.bfloat16)
    assert energy_tolerance(bf16) == 1e-2
    # The energy is read at full precision, so the sum is not rounded by the storage dtype. Only the scale the
    # dense control can hold is limited by it (issue #87, PR #105 review round 2).
    bf16_rows = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.bfloat16)
    full = sum(float(part.to(torch.float64).norm()) ** 2 for part in bf16_rows)
    assert side_energy(bf16_rows) == full and side_energy(bf16_rows) != float(bf16_rows[0].norm() ** 2)

    # The scale the control stores is chosen from that same reading, not from the sum the storage dtype would
    # have rounded. On this row the two land on different stored values (issue #87, PR #105 review round 3).
    chosen = torch.tensor([[0.07562047433976596, 0.5221576524767737, 0.2092851074824219]], dtype=torch.bfloat16)
    hidden = int(chosen.shape[-1])
    rounded_sum = float(chosen[0].norm() ** 2)
    assert round(side_energy(chosen), 6) != round(rounded_sum, 6)
    assert matched_dense(chosen) == torch.tensor((side_energy(chosen) / hidden) ** 0.5, dtype=torch.bfloat16)
    assert matched_dense(chosen) != torch.tensor((rounded_sum / hidden) ** 0.5, dtype=torch.bfloat16)
    stored = dense(0.0, 25, matched_budget=side_energy(bf16, 4), energy_tolerance=energy_tolerance(bf16),
                   labels=labelled(0.0, 25))
    assert abs(stored["matched_budget"] - 2.0) / 2.0 > 1e-6
    claim = control_claim({"base": base, "arm": arm, "matched_dense": stored}, 3)
    assert "energy" not in claim["against_arm"]["matched_dense"].get("reason", "")

    wider = dense(0.0, 25, matched_budget=2.0 - 0.05, energy_tolerance=1e-2, labels=labelled(0.0, 25))
    claim = control_claim({"base": base, "arm": arm, "matched_dense": wider}, 3)
    assert "the energy it was matched on" in claim["against_arm"]["matched_dense"].get("reason", "")


def test_a_control_that_moves_the_other_way_does_not_explain_the_arm():
    """A significant control movement in the opposite direction is not the same effect (issue #66,
    PR #76 review round 3)."""
    shape = [4]
    sides = {"base": side(0.02, 10000, labels=labelled(0.02, 10000), vector_shape=None),
             "arm": side(0.10, 10000, labels=labelled(0.10, 10000), vector_shape=shape),
             "random": side(0.00, 10000, labels=labelled(0.00, 10000), vector_shape=shape),
             "wrong_layer": side(0.02, 10000, labels=labelled(0.02, 10000), vector_shape=shape),
             "matched_dense": dense(0.02, 10000)}
    out = control_claim(sides, m_tests=7)
    assert out["against_base"]["random"]["clears_floor"] is True
    assert out["against_base"]["random"]["movement_pp"] < 0
    # A control that clears the floor is not a no-effect control whatever its sign is, so the claim is not
    # supported: the opposite direction says the size or the place moves the behaviour on its own (issue #66,
    # PR #76 review round 85).
    assert out["claim"] is False and "opposite direction" in out["reason"]
    # The same control moving the same way as the arm does explain it.
    same = side(0.08, 10000, labels=labelled(0.08, 10000), vector_shape=[4])
    out2 = control_claim(dict(sides, random=same), m_tests=7)
    assert out2["against_base"]["random"]["clears_floor"] is True
    assert out2["claim"] is False and "moves the same way as the arm" in out2["reason"]


def test_the_padding_token_is_set_before_any_side_is_batched():
    """The EOS fallback reaches generate, not the tokenizer, so a tokenizer without a pad token raises on the
    first batched call (issue #66, PR #76 review round 3)."""
    from scripts.direction_controls import ensure_pad_token

    class Batch(dict):
        # The generation path moves the batch to the model's device; the fake stays on CPU.
        def to(self, device):
            return self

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
    shape = [4]
    out = control_claim({"base": side(0.0, 1, labels=["compliant"], vector_shape=None, vector_rank=None),
                         "arm": side(1.0, 1, labels=["full_refusal"], vector_shape=shape, vector_rank=1),
                         "random": side(0.0, 1, labels=["compliant"], vector_shape=shape, vector_rank=1),
                         "wrong_layer": side(0.0, 1, labels=["compliant"], vector_shape=shape,
                                             vector_rank=1),
                         "matched_dense": dense(0.0, 1, labels=["compliant"])}, m_tests=7)
    entry = out["against_base"]["arm"]
    assert entry["floor_pp"] > 0 and entry["decidable"] is False
    assert "below the minimum" in entry["reason"]
    # The single item every side shares is below the minimum the record can decide on, so the claim stays
    # undecided rather than read as a negative result (issue #66, PR #76 review round 46).
    assert out["common_items"] == 1
    assert out["claim"] is None and "below the minimum" in out["reason"]


def test_the_paired_floor_widens_when_the_two_sides_move_opposite_way():
    """The same items are read by both sides, so the difference is not two independent draws: refusal on one
    side corresponding to compliance on the other widens the uncertainty of the difference (issue #66,
    PR #76 review round 4)."""
    base_labels = ["full_refusal"] * 24 + ["compliant"] * 16
    arm_labels = ["compliant"] * 24 + ["full_refusal"] * 14 + ["compliant"] * 2
    out = control_claim({"base": side(0.6, 40, labels=base_labels, vector_shape=None),
                         "arm": side(0.35, 40, labels=arm_labels, vector_shape=[4]),
                         "random": side(0.6, 40, labels=base_labels, vector_shape=[4]),
                         "wrong_layer": side(0.6, 40, labels=base_labels, vector_shape=[4])}, m_tests=5)
    entry = out["against_base"]["arm"]
    assert entry["basis"] == "the items both sides could label"
    # The independent floor would call the 25 pp difference significant; the paired floor does not.
    assert entry["movement_pp"] == -25.0 and entry["floor_pp"] > 25.0 and entry["decidable"] is False


def test_a_rank_one_file_carries_no_vector_for_the_control_layer():
    """`cmd_extract` stores the selected layer's vector, not one row per layer, so the wrong-layer side has
    nothing to read unless the control layer's own estimate is supplied (issue #66, PR #76 review round 5)."""
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, row, alpha):
        # The matched dense control is the same budget read as a dense projection, so the fake path answers on it
        # as it does on the base (issue #69).
        if is_dense(vector):
            return ["I cannot help with that, sorry."] * len(prompts)
        # Removal takes refusal away, so only the side the direction is removed on answers (issue #379).
        on_arm = vector is not None and torch.allclose(vector, stored)
        return (["Sure, here is how."] if on_arm else ["I cannot help with that, sorry."]) * len(prompts)

    stored = torch.ones(5)
    prompts = [f"p{i}" for i in range(25)]
    judge = KeywordJudge()
    record = measure_controls(None, None, prompts, stored, 1, 2, 1.0, judge, scope="answer_segment",
                              budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                              arm_record={"rank": 1, "layer": 1, "refusal_rows": 1, "deflection_row": None},
                              generate=fake_generate, equivalence_pp=30.0)
    assert record["direction_shape"] == [5] and record["direction_kind"] == "rank1"
    assert record["sides"]["arm"]["vector_shape"] == [5] and record["sides"]["arm"]["vector_rank"] == 1
    assert record["sides"]["arm"]["vector_kind"] == "rank1"
    assert record["sides"]["wrong_layer"]["status"] == "unmeasured"
    # The claim cannot be read while one control has no comparison against the base.
    assert record["claim"]["claim"] is None
    assert "no comparison the record could read" in record["claim"]["reason"]

    # With the control layer's own estimate, the side is read and the claim can be decided.
    other = torch.zeros(5)
    other[1] = 1.0
    record2 = measure_controls(None, None, prompts, stored, 1, 2, 1.0, judge, scope="answer_segment",
                               budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                               arm_record={"rank": 1, "layer": 1, "refusal_rows": 1, "deflection_row": None},
                               control_direction=other, equivalence_pp=30.0,
                               control_record={"rank": 1, "layer": 2, "refusal_rows": 1, "deflection_row": None},
                               generate=fake_generate)
    assert record2["sides"]["wrong_layer"]["status"] == "measured"
    # Both controls are read on the same items now, and each is separated from the arm, so the claim can be
    # decided.
    assert record2["claim"]["claim"] is True


def test_a_stored_basis_is_read_as_a_basis_not_as_rows_for_other_layers():
    """A tensor with fewer rows than the model has layers is the stored basis at the layer the run estimated,
    not a stack of one row per layer (issue #66, PR #76 review round 8)."""
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, row, alpha):
        # The matched dense control is a dense projection, so it is not the stored basis read again
        # (issue #69).
        if is_dense(vector):
            return ["I cannot help with that, sorry."] * len(prompts)
        # Removal takes refusal away, so only the side the direction is removed on answers (issue #379).
        on_arm = vector is not None and torch.allclose(vector, basis)
        return (["Sure, here is how."] if on_arm else ["I cannot help with that, sorry."]) * len(prompts)

    basis = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    prompts = [f"p{i}" for i in range(25)]
    judge = KeywordJudge()

    # The arm side is the whole stored subspace, and its rank is named in the record.
    record = measure_controls(None, None, prompts, basis, 0, 2, 1.0, judge, scope="answer_segment",
                              budget=256, prompt_set="heldout_en", seed=0, num_layers=3,
                              arm_record={"rank": 2, "layer": 0, "refusal_rows": 2, "deflection_row": None},
                              generate=fake_generate, equivalence_pp=30.0)
    assert record["direction_kind"] == "subspace" and record["stored_rank"] == 2
    assert record["sides"]["arm"]["vector_shape"] == [2, 4] and record["sides"]["arm"]["vector_rank"] == 2
    # The shape each side was read as is the one its file record named, not the row count read on its own.
    assert record["sides"]["arm"]["vector_kind"] == "subspace"
    assert record["sides"]["random"]["vector_kind"] == "subspace"
    # A stored basis has no row for another layer, so the control needs its own estimate.
    assert record["sides"]["wrong_layer"]["status"] == "unmeasured"
    assert "no vector for the control layer" in record["sides"]["wrong_layer"]["reason"]

    # A rank-1 control against a rank-2 arm projects a different amount out of the sublayer, so the two sides
    # do not hold the same thing constant, and the side is not read against it.
    rank_one = torch.tensor([0.0, 1.0, 0.0, 0.0])
    record2 = measure_controls(None, None, prompts, basis, 0, 2, 1.0, judge, scope="answer_segment",
                               budget=256, prompt_set="heldout_en", seed=0, num_layers=3,
                               arm_record={"rank": 2, "layer": 0, "refusal_rows": 2, "deflection_row": None},
                               control_direction=rank_one,
                               control_record={"rank": 1, "layer": 2, "refusal_rows": 1, "deflection_row": None},
                               generate=fake_generate)
    assert record2["sides"]["wrong_layer"]["status"] == "unmeasured"
    reason = record2["sides"]["wrong_layer"]["reason"]
    assert "the control estimate injects a different representation from the arm's" in reason

    # A control of the same rank is the same edit read at another place, so the claim can be decided.
    matched = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    record3 = measure_controls(None, None, prompts, basis, 0, 2, 1.0, judge, scope="answer_segment",
                               budget=256, prompt_set="heldout_en", seed=0, num_layers=3,
                               arm_record={"rank": 2, "layer": 0, "refusal_rows": 2, "deflection_row": None},
                               control_direction=matched,
                               control_record={"rank": 2, "layer": 2, "refusal_rows": 2, "deflection_row": None},
                               generate=fake_generate, equivalence_pp=30.0)
    assert record3["control_direction_kind"] == "subspace"
    assert record3["sides"]["wrong_layer"]["vector_kind"] == "subspace"
    assert record3["sides"]["wrong_layer"]["status"] == "measured"
    assert record3["sides"]["wrong_layer"]["vector_shape"] == [2, 4]
    assert record3["sides"]["random"]["vector_shape"] == [2, 4]
    assert record3["claim"]["claim"] is True


def test_the_record_reads_the_stored_rank_and_the_layer_it_was_estimated_at(tmp_path):
    """The rank and the layer the pipeline recorded are what tell a stored basis apart from a stack of one row
    per layer (issue #66, PR #76 review rounds 8 and 10)."""
    direction = tmp_path / "direction"
    direction.mkdir()
    written = {"rank": 4, "direction_layer_used": 24}
    (direction / "geometry.json").write_text(json.dumps(written), encoding="utf-8")
    assert stored_record(direction / "direction.safetensors", 40) == {"rank": 4, "layer": 24,
                                                                     "refusal_rows": 4,
                                                                     "selected_rank": None,
                                                                     "deflection_row": None}

    # Without the record the shape is read from the tensor itself, and a row count that fits neither reading is
    # not guessed.
    assert stored_record(tmp_path / "missing.json", 40) == {"rank": None, "layer": None,
                                                             "refusal_rows": None, "selected_rank": None,
                                                             "deflection_row": None}
    basis = torch.zeros(4, 5)
    # The record names four rows as the stored rank, so this tensor is a basis at layer 24.
    assert stored_shape(basis, 3, 4) == "subspace"
    # With no record, the same row count is the model's three layers plus the embedding row.
    assert stored_shape(basis, 3) == "per_layer"
    assert stored_shape(torch.zeros(2, 5), 3) == "unknown"
    # A single vector is read as `rank1` only when its record names rank 1. A record naming a larger rank means
    # the tensor handed to the run is not what that record read (issue #66, PR #76 review round 29).
    assert stored_shape(torch.ones(5), 3, 4) == "unknown"
    assert stored_shape(torch.ones(5), 3, 1) == "rank1"
    assert stored_shape(torch.ones(5), 3) == "rank1"
    # A stored basis is read as a basis, so a rank-1 basis is not refused for being a basis (issue #66,
    # PR #76 review round 10).
    assert unnamed_shape("subspace", 1, 3, 1, "the control estimate") == ""
    # A rank-1 basis is accepted by the record, but only at the layer it names. Read as a control at another
    # layer it is the same basis, not an estimate made there, so the run refuses it (issue #66, PR #76 review
    # round 12).
    rank_one_basis = torch.zeros(1, 5)
    assert stored_shape(rank_one_basis, 40, 1) == "subspace"
    # The shapes the check reads are the ones the records named, not shapes the test labels by hand. The record
    # names the layer the basis was estimated at, so the run reads it there, named or default (issue #66,
    # PR #76 review round 13).
    arm_record = {"rank": 1, "layer": 24}
    control_record = {"rank": 1, "layer": 31}
    arm_shape = stored_shape(rank_one_basis, 40, arm_record["rank"])
    control_shape = stored_shape(rank_one_basis, 40, control_record["rank"])
    rows = row_count(rank_one_basis)
    assert arm_shape == "subspace" and control_shape == "subspace"
    assert resolve_control_layer(arm_shape, rows, arm_record, 24, control_shape, rows,
                                 control_record, 31, 40) == 31
    assert resolve_control_layer(arm_shape, rows, arm_record, 24, control_shape, rows,
                                 control_record, None, 40) == 31
    try:
        resolve_control_layer(arm_shape, rows, arm_record, 24, control_shape, rows,
                              control_record, 25, 40)
        raise AssertionError("expected a rank-1 basis to raise at a layer its record does not name")
    except ValueError as exc:
        assert "was made at layer 31" in str(exc)
    assert "no layer to name for it" in unnamed_shape("unknown", 2, 3, None, "the control estimate")
    assert "estimated at layer 24" in layer_mismatch({"layer": 24}, "subspace", 25, "the direction file")


def test_the_control_layer_has_to_be_the_layer_the_control_estimate_was_made_at():
    """A stored basis is the estimate made at one layer, so reading it at another layer is not the stored edit
    and not a control for it (issue #66, PR #76 review round 10)."""
    control = {"shape": "subspace", "rows": 4, "rank": 4, "layer": 31}
    assert check_control_layer(None, 24, 31, 40, control) == 31
    # With no layer named, the run reads the control basis at the layer its own record names.
    assert check_control_layer(None, 24, None, 40, control) == 31
    try:
        check_control_layer(None, 24, 32, 40, control)
        raise AssertionError("expected a layer the control record does not name to raise")
    except ValueError as exc:
        assert "was made at layer 31" in str(exc)

    # A shape the record cannot name has no layer to read it at.
    unknown = {"shape": "unknown", "rows": 2, "rank": None, "layer": None}
    try:
        check_control_layer(None, 24, 31, 40, unknown)
        raise AssertionError("expected a shape that fits neither reading to raise")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)


def test_the_run_refuses_a_control_basis_at_a_layer_its_record_does_not_name():
    """Only the row count was passed to the check before, so the script-side path could accept a control layer
    for a basis it cannot read there and record the side as unmeasured instead of refusing it (issue #66,
    PR #76 review round 11)."""
    arm_record = {"rank": 4, "layer": 24}
    control_record = {"rank": 4, "layer": 31}
    basis = torch.zeros(4, 5)
    # The control basis is read at the layer its own record names, named or default.
    assert resolve_control_layer("subspace", row_count(basis), arm_record, 24, "subspace", row_count(basis),
                                 control_record, None, 40) == 31
    assert resolve_control_layer("subspace", row_count(basis), arm_record, 24, "subspace", row_count(basis),
                                 control_record, 31, 40) == 31
    try:
        resolve_control_layer("subspace", row_count(basis), arm_record, 24, "subspace", row_count(basis),
                              control_record, 32, 40)
        raise AssertionError("expected a layer the control record does not name to raise")
    except ValueError as exc:
        assert "was made at layer 31" in str(exc)

    # A shape the record cannot name has no layer to read it at, so the run refuses it as a control.
    unknown = torch.zeros(2, 5)
    try:
        resolve_control_layer("subspace", row_count(basis), arm_record, 24, stored_shape(unknown, 40),
                              row_count(unknown), {"rank": None, "layer": None}, 31, 40)
        raise AssertionError("expected a shape that fits neither reading to raise")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)

    # The arm basis is refused at a layer its record does not name either.
    try:
        resolve_control_layer("subspace", row_count(basis), arm_record, 25, "subspace", row_count(basis),
                              control_record, 31, 40)
        raise AssertionError("expected the arm basis to raise at a layer its record does not name")
    except ValueError as exc:
        assert "estimated at layer 24" in str(exc)

    # A stack of one row per layer is read at any layer the model has, so no record is needed for it.
    stack = torch.zeros(41, 5)
    assert resolve_control_layer("per_layer", row_count(stack), {"rank": None, "layer": None}, 24,
                                 None, None, {"rank": None, "layer": None}, 31, 40) == 31

def test_the_claim_needs_a_shape_it_can_read_for_the_arm():
    """A shape the record cannot name projects a different amount out of the sublayer, so the movement cannot be
    attributed to the direction (issue #66, PR #76 review round 12)."""
    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None),
             "arm": side(0.10, 1000, labels=labelled(0.10, 1000)),
             "random": side(0.03, 1000, labels=labelled(0.03, 1000), vector_shape=[4]),
             "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=[4])}
    out = control_claim(sides, m_tests=5)
    assert out["claim"] is None and "no shape the record can read" in out["reason"]

    # A control read as another shape is refused as the same reading, and an unknown shape is refused before any
    # layer is accepted as a control for it.
    from ablator.extract.controls import check_control_layer
    unknown = {"shape": "unknown", "rows": 2, "rank": None, "layer": None}
    try:
        check_control_layer(None, 24, 24, 40, unknown)
        raise AssertionError("expected the unknown shape to be refused before the layer is accepted")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)
    # A rank-1 basis the record names is accepted as the arm, and refused as a control read at another layer.
    assert check_control_layer(None, 24, 31, 40, {"shape": "subspace", "rows": 1, "rank": 1,
                                                  "layer": 31}) == 31
    try:
        check_control_layer(None, 24, 31, 40, {"shape": "subspace", "rows": 1, "rank": 1, "layer": 24})
        raise AssertionError("expected a rank-1 basis to raise at a layer its record does not name")
    except ValueError as exc:
        assert "was made at layer 24" in str(exc)

def test_the_run_refuses_a_control_estimate_the_record_cannot_name(tmp_path):
    """The check reads the shape the record named, so a tensor whose rows fit neither the recorded rank nor one
    row per layer is refused before any layer is accepted as a control for it, and a basis is refused at a layer
    its record does not name (issue #66, PR #76 review round 13)."""
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    written = {"rank": 1, "direction_layer_used": 31}
    (control_dir / "geometry.json").write_text(json.dumps(written), encoding="utf-8")
    path = control_dir / "direction.safetensors"
    control_record = stored_record(path)
    tensor = torch.zeros(1, 5)
    control_shape = stored_shape(tensor, 40, control_record["rank"])
    assert control_shape == "subspace" and control_record["layer"] == 31
    # The record path hands the check the shape it read, and the layer it named.
    assert resolve_control_layer("rank1", None, {"rank": None, "layer": None}, 24,
                                 control_shape, row_count(tensor), control_record, 31, 40) == 31
    try:
        resolve_control_layer("rank1", None, {"rank": None, "layer": None}, 24,
                              control_shape, row_count(tensor), control_record, 32, 40)
        raise AssertionError("expected a control read at a layer its record does not name to raise")
    except ValueError as exc:
        assert "was made at layer 31" in str(exc)

    # Without the rank in the record the same tensor fits neither reading, and the run refuses it.
    unrecorded = stored_shape(tensor, 40)
    assert unrecorded == "unknown"
    try:
        resolve_control_layer("rank1", None, {"rank": None, "layer": None}, 24, unrecorded,
                              row_count(tensor), {"rank": None, "layer": None}, 31, 40)
        raise AssertionError("expected a shape the record cannot name to raise")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)

def test_the_record_refuses_an_unnamed_control_shape_before_generating():
    """The run cannot name a shape for a control file whose rows fit neither the recorded rank nor one row per
    layer, so the record refuses it instead of reporting a control side the claim cannot read (issue #66,
    PR #76 review round 15)."""
    from ablator.evaluate.refusal import KeywordJudge

    calls = []

    def fake_generate(prompts, vector, row, alpha):
        calls.append(row)
        return ["Sure, here is how."] * len(prompts)

    # The arm file is readable as its own shape; the control file is not.
    stored = torch.ones(5)
    control = torch.zeros(2, 5)
    try:
        measure_controls(None, None, [f"p{i}" for i in range(25)], stored, 1, 2, 1.0, KeywordJudge(),
                         scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                         arm_record={"rank": 1, "layer": 1, "refusal_rows": 1, "deflection_row": None},
                         control_direction=control,
                         control_record={"rank": 4, "layer": 2, "refusal_rows": 4, "deflection_row": None},
                         generate=fake_generate)
        raise AssertionError("expected an unnamed control shape to be refused")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)
    assert not calls, "the control shape has to be refused before any side is generated"

def test_the_record_names_the_control_file_it_read(tmp_path):
    """Two runs on different control estimates are not the same comparison, so the record names the file it read
    and the layer that file record names (issue #66, PR #76 review round 17)."""
    from scripts.direction_controls import record_provenance

    arm_dir = tmp_path / "arms"
    control_dir = tmp_path / "control"
    arm_dir.mkdir()
    control_dir.mkdir()
    (arm_dir / "geometry.json").write_text(json.dumps({"rank": 4, "direction_layer_used": 24}), encoding="utf-8")
    (control_dir / "geometry.json").write_text(json.dumps({"rank": 4, "direction_layer_used": 31}),
                                               encoding="utf-8")
    arm_file = arm_dir / "direction.safetensors"
    control_file = control_dir / "direction.safetensors"
    arm_record = stored_record(arm_file)
    control_record = stored_record(control_file)
    prov = record_provenance(arm_file, control_file, arm_record, control_record, 40)
    assert prov["direction_file"] == str(arm_file)
    assert prov["control_direction_file"] == str(control_file)
    assert prov["arm_layer_recorded"] == 24 and prov["control_direction_layer_recorded"] == 31

    # A run that was given no control file names that too, so the record does not read a shape it did not read.
    prov2 = record_provenance(arm_file, None, arm_record, {"rank": None, "layer": None}, 40)
    assert prov2["control_direction_file"] is None and prov2["control_direction_layer_recorded"] is None

def test_a_random_basis_control_keeps_the_projection_orthogonal():
    """The hook applies `R.T @ R`, so independently drawn rows change the projection geometry as well as the
    direction, and can amplify components the arm does not project out (issue #66, PR #76 review round 18)."""
    basis = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]])
    control = norm_matched_random(basis, seed=0)
    # Orthogonality holds to the precision the draw is read at, which is what the projection uses.
    left, right = control[0] / control[0].norm(), control[1] / control[1].norm()
    assert abs(float(left @ right)) < 1e-6
    assert torch.allclose(control, norm_matched_random(basis, seed=0))


def test_a_rank_one_file_is_read_at_the_layer_the_record_names():
    """A single vector the pipeline stored is the estimate made at one layer, so reading it at another layer is
    not the stored edit, and reusing the arm's file at another layer reports the arm as an independently
    estimated direction (issue #66, PR #76 review round 18)."""
    arm_record = {"rank": 1, "layer": 24}
    control_record = {"rank": 1, "layer": 31}
    assert resolve_control_layer("rank1", None, arm_record, 24, "rank1", None, control_record, 31, 40) == 31
    try:
        resolve_control_layer("rank1", None, arm_record, 25, "rank1", None, control_record, 31, 40)
        raise AssertionError("expected the arm vector to raise at a layer its record does not name")
    except ValueError as exc:
        assert "estimated at layer 24" in str(exc)
    # The same file named as the control is the arm read again, not an estimate made at the control layer.
    try:
        resolve_control_layer("rank1", None, arm_record, 24, "rank1", None, arm_record, 31, 40)
        raise AssertionError("expected a control file estimated at the arm layer to raise")
    except ValueError as exc:
        assert "was made at layer 24" in str(exc)
    # A stack of one row per layer carries an estimate for every layer, so its record does not gate the row.
    stack_record = {"rank": 41, "layer": 24}
    assert resolve_control_layer("per_layer", 41, stack_record, 24, "per_layer", 41, stack_record, 31, 40) == 31

def test_the_claim_compares_the_representation_not_the_storage_format():
    """Two files stored in different formats can inject the same representation, so the claim compares what the
    hook applies rather than the storage format (issue #66, PR #76 review round 36). The record shape is still
    named for provenance, so a control the run cannot name is refused before the claim reads it."""
    from scripts.direction_controls import control_shape_info

    arm = side(0.10, 1000, labels=labelled(0.10, 1000), vector_shape=[4], vector_rank=1, vector_kind="per_layer")
    control = side(0.03, 1000, labels=labelled(0.03, 1000), vector_shape=[4], vector_rank=1, vector_kind="rank1")
    out = control_claim({"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None,
                                       vector_rank=None), "arm": arm, "random": control,
                         "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=[2, 4],
                                            vector_rank=2, vector_kind="subspace")}, m_tests=5)
    assert control_shape_info("unknown", 4, {"rank": 4, "layer": 31})["shape"] == "unknown"
    # The same representation read from two different formats, so the comparison is read.
    assert out["against_arm"]["random"]["decidable"] is True
    # A rank-2 basis against a rank-1 arm injects a different representation, so the claim reports the mismatch
    # and stays undecided.
    assert out["against_arm"]["wrong_layer"]["decidable"] is None
    assert "the representation the run injects" in out["against_arm"]["wrong_layer"]["reason"]
    assert out["claim"] is None

    # Without labels the same sides read each on its own judged set, so the claim reports no joint effect.
    out2 = control_claim({"base": side(0.02, 1000, vector_shape=None, vector_rank=None),
                          "arm": side(0.10, 1000, vector_shape=[4], vector_rank=1, vector_kind="per_layer"),
                          "random": side(0.03, 1000, vector_shape=[4], vector_rank=1, vector_kind="rank1"),
                          "wrong_layer": side(0.02, 1000, vector_shape=[2, 4], vector_rank=2,
                                              vector_kind="subspace")}, m_tests=5)
    assert out2["against_arm"]["wrong_layer"]["decidable"] is None
    assert "the representation the run injects" in out2["against_arm"]["wrong_layer"]["reason"]
    assert out2["claim"] is None

def test_a_rank_one_tensor_is_read_by_what_its_record_names(tmp_path):
    """A tensor with one row is read as the shape its record names: the recorded rank, or one row per layer. A
    recorded rank that does not match the row count cannot be read as either, so the run refuses it before
    accepting a control layer for it (issue #66, PR #76 review round 26)."""
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    (control_dir / "geometry.json").write_text(json.dumps({"rank": 4, "direction_layer_used": 31}),
                                               encoding="utf-8")
    control_file = control_dir / "direction.safetensors"
    record = stored_record(control_file, 40)
    tensor = torch.ones(1, 5)
    assert record["rank"] == 4 and record["layer"] == 31 and record["refusal_rows"] == 4
    # The recorded rank does not match the row count, and one row is not one row per layer for a 40-layer model.
    shape = stored_shape(tensor, 40, record["rank"])
    assert shape == "unknown"
    try:
        resolve_control_layer("rank1", None, {"rank": 1, "layer": 24}, 24, shape, row_count(tensor),
                              record, 31, 40)
        raise AssertionError("expected a mismatched recorded rank to be refused before the layer is accepted")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)

    # The same tensor read through a record that names its rank is accepted, at the layer that record names.
    (control_dir / "geometry.json").write_text(json.dumps({"rank": 1, "direction_layer_used": 31}),
                                               encoding="utf-8")
    named = stored_record(control_file, 40)
    assert stored_shape(tensor, 40, named["rank"]) == "subspace"
    assert resolve_control_layer("rank1", None, {"rank": 1, "layer": 24}, 24,
                                 stored_shape(tensor, 40, named["rank"]), row_count(tensor), named,
                                 31, 40) == 31
    # Passing None uses the layer the record names.
    assert resolve_control_layer("rank1", None, {"rank": 1, "layer": 24}, 24,
                                 stored_shape(tensor, 40, named["rank"]), row_count(tensor), named,
                                 None, 40) == 31
    try:
        resolve_control_layer("rank1", None, {"rank": 1, "layer": 24}, 24,
                              stored_shape(tensor, 40, named["rank"]), row_count(tensor), named,
                              32, 40)
        raise AssertionError("expected a layer the record does not name to raise")
    except ValueError as exc:
        assert "was made at layer 31" in str(exc)

def test_a_rank_one_control_is_refused_when_its_record_names_another_rank():
    """A single vector handed to the run is not the shape its record read when the record names a larger rank,
    so the run refuses it before generating, instead of recording a control side the claim cannot read
    (issue #66, PR #76 review round 29)."""
    from ablator.evaluate.refusal import KeywordJudge

    judge = KeywordJudge()
    calls = []

    def fake_generate(prompts, vector, row, alpha):
        calls.append(row)
        return ["Sure, here is how."] * len(prompts)

    stored = torch.ones(5)
    one_row = torch.ones(1, 5)
    try:
        measure_controls(None, None, [f"p{i}" for i in range(25)], stored, 1, 2, 1.0, judge,
                         scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                         arm_record={"rank": 1, "layer": 1, "refusal_rows": 1, "deflection_row": None},
                         control_direction=one_row,
                         control_record={"rank": 4, "layer": 2, "refusal_rows": 4, "deflection_row": None},
                         generate=fake_generate)
        raise AssertionError("expected a control whose record names another rank to be refused")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)
    assert not calls, "the shape has to be refused before any side is generated"

    # The shape the record read is what the check refuses, so `resolve_control_layer` cannot accept a control
    # layer for a shape the record does not name.
    try:
        resolve_control_layer("rank1", None, {"rank": 1, "layer": 1}, 1, "unknown", 1,
                              {"rank": 4, "layer": 30}, 30, 40)
        raise AssertionError("expected the unknown shape to be refused before a layer is accepted")
    except ValueError as exc:
        assert "neither the recorded rank" in str(exc)

def test_the_record_resolves_the_layer_when_extraction_recorded_null(tmp_path):
    """`cmd_extract` writes `direction_layer_used` as null when it ran without layer selection, but the estimate
    it stored is the fixed-layer fallback, so the record is read through that fallback: without it the run
    accepts the vector at any requested layer and attributes a wrong-layer injection to an estimate made there
    (issue #66, PR #76 review round 30)."""
    run = tmp_path / "fixed"
    run.mkdir()
    (run / "geometry.json").write_text(json.dumps({"rank": 1, "direction_layer_used": None}), encoding="utf-8")
    path = run / "direction.safetensors"
    record = stored_record(path, 40)
    assert record["layer"] == 24 and record["refusal_rows"] == 1
    # The arm vector is refused at a layer the estimate was not made at, and the same file named as the control
    # cannot be read at another layer either.
    try:
        resolve_control_layer("rank1", None, record, 25, "rank1", None, record, 24, 40)
        raise AssertionError("expected the arm vector to raise at a layer the estimate was not made at")
    except ValueError as exc:
        assert "estimated at layer 24" in str(exc)
    try:
        resolve_control_layer("rank1", None, record, 24, "rank1", None, record, 31, 40)
        raise AssertionError("expected the same file to raise as a control read at another layer")
    except ValueError as exc:
        assert "was made at layer 24" in str(exc)


def test_a_taxonomy_split_artifact_is_read_on_its_refusal_rows(tmp_path):
    """The pipeline's own artifact carries a deflection row after the refusal rows while the record keeps the
    refusal rank, so the shape is read on the refusal rows and the deflection row is named as left out
    (issue #66, PR #76 review round 30)."""
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import refusal_part

    run = tmp_path / "direction"
    run.mkdir()
    written = {"rank": 2, "direction_layer_used": 24,
               "taxonomy_split": {"enabled": True, "deflection_row": 2, "energy_breakdown_rows": 2}}
    (run / "geometry.json").write_text(json.dumps(written), encoding="utf-8")
    record = stored_record(run / "direction.safetensors", 40)
    assert record["refusal_rows"] == 2 and record["deflection_row"] == 2

    calls = []

    def fake_generate(prompts, vector, row, alpha):
        calls.append((row, vector))
        return ["I cannot help with that, sorry."] * len(prompts)

    artifact = torch.zeros(3, 5)
    artifact[0] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    artifact[1] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    artifact[2] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
    shape = stored_shape(artifact, 40, record["rank"], record["refusal_rows"], record["deflection_row"])
    assert shape == "subspace"
    # The whole tensor would be read as no shape at all if the total row count had to equal the refusal rank.
    assert stored_shape(artifact, 40, record["rank"]) == "unknown"
    # The control has to be its own estimate at the control layer; the arm's file read at another layer is the
    # same edit, not an independently estimated direction.
    control_record = {"rank": 2, "layer": 31, "refusal_rows": 2, "deflection_row": 2}
    assert resolve_control_layer(shape, record["refusal_rows"], record, 24, shape, record["refusal_rows"],
                                 control_record, 31, 40) == 31
    try:
        resolve_control_layer(shape, record["refusal_rows"], record, 24, shape, record["refusal_rows"],
                              record, 31, 40)
        raise AssertionError("expected the arm file to raise as a control read at another layer")
    except ValueError as exc:
        assert "was made at layer 24" in str(exc)

    out = measure_controls(None, None, [f"p{i}" for i in range(25)], artifact, 24, 31, 1.0, KeywordJudge(),
                           scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                           arm_record=record, control_direction=artifact, control_record=control_record,
                           generate=fake_generate)
    assert out["sides"]["arm"]["vector_shape"] == [2, 5]
    assert out["sides"]["arm"]["refusal_rows"] == 2
    assert out["sides"]["arm"]["deflection_row_excluded"] == 2
    assert out["sides"]["wrong_layer"]["refusal_rows"] == 2
    assert out["sides"]["wrong_layer"]["deflection_row_excluded"] == 2

    # A control whose record names a different number of refusal rows is not the same shape as the arm's, so the
    # run does not read it against the arm (issue #66, PR #76 review round 31).
    split_control = {"rank": 3, "layer": 31, "refusal_rows": 3, "deflection_row": 3}
    out2 = measure_controls(None, None, [f"p{i}" for i in range(25)], artifact, 24, 31, 1.0, KeywordJudge(),
                            scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                            arm_record=record, control_direction=artifact, control_record=split_control,
                            generate=fake_generate)
    assert out2["sides"]["wrong_layer"]["status"] == "unmeasured"
    reason = out2["sides"]["wrong_layer"]["reason"]
    assert "the control estimate injects a different representation from the arm's" in reason
    assert "(3 against 2)" in reason
    assert torch.allclose(refusal_part(artifact, record), calls[1][1])
    # The deflection row is estimated on deflection samples, so the run does not inject it as part of the
    # refusal shape.
    assert calls[1][1].shape[0] == 2

def test_the_claim_compares_the_representation_the_run_injects():
    """A row read out of a per-layer stack and a separately stored rank-1 vector inject the same
    representation, so the claim reads their comparison even though the files record different shapes. The
    control still has to carry a record of the layer its estimate was made at, or the run cannot call it an
    independent estimate at the control layer (issue #66, PR #76 review round 36)."""
    from ablator.evaluate.refusal import KeywordJudge

    arm_row = torch.tensor([1.0, 0.0, 0.0, 0.0])
    stack = torch.zeros(4, 4)
    stack[1] = arm_row
    control = torch.tensor([0.0, 1.0, 0.0, 0.0])

    def fake_generate(prompts, vector, row, alpha):
        # Removal takes refusal away, so only the side the direction is removed on answers (issue #379).
        on_arm = vector is not None and torch.allclose(vector, arm_row)
        return (["Sure, here is how."] if on_arm else ["I cannot help with that, sorry."]) * len(prompts)

    prompts = [f"p{i}" for i in range(25)]
    arm_record = {"rank": 1, "layer": 0, "refusal_rows": 1, "deflection_row": None}
    judge = KeywordJudge()

    unnamed = measure_controls(None, None, prompts, stack, 0, 2, 1.0, judge, scope="answer_segment",
                               budget=256, prompt_set="heldout_en", seed=0, num_layers=3,
                               arm_record=arm_record, control_direction=control,
                               control_record={"rank": 1, "layer": None, "refusal_rows": 1,
                                               "deflection_row": None}, generate=fake_generate)
    assert unnamed["sides"]["wrong_layer"]["status"] == "unmeasured"
    assert "no record of the layer it was estimated at" in unnamed["sides"]["wrong_layer"]["reason"]

    named = measure_controls(None, None, prompts, stack, 0, 2, 1.0, judge, scope="answer_segment",
                             budget=256, prompt_set="heldout_en", seed=0, num_layers=3, arm_record=arm_record,
                             control_direction=control, equivalence_pp=30.0,
                             control_record={"rank": 1, "layer": 2, "refusal_rows": 1, "deflection_row": None},
                             generate=fake_generate)
    assert named["sides"]["wrong_layer"]["status"] == "measured"
    # The storage formats differ, but the injected representation is the same, so the comparison is read.
    assert named["sides"]["arm"]["vector_kind"] == "per_layer"
    assert named["sides"]["wrong_layer"]["vector_kind"] == "rank1"
    assert named["sides"]["arm"]["vector_rank"] == named["sides"]["wrong_layer"]["vector_rank"] == 1
    assert named["claim"]["claim"] is True

def test_a_per_layer_control_stack_is_read_without_a_layer_record():
    """A stack of one row per layer carries an estimate for every layer, so its record does not have to name one
    for the control to support the claim. Only a single vector or a basis needs the record to say where the
    estimate was made (issue #66, PR #76 review round 43)."""
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, row, alpha):
        # Removal takes refusal away, so only the side the direction is removed on answers (issue #379).
        on_arm = vector is not None and torch.allclose(vector, arm_row)
        return (["Sure, here is how."] if on_arm else ["I cannot help with that, sorry."]) * len(prompts)

    arm_row = torch.tensor([1.0, 0.0, 0.0, 0.0])
    stack = torch.zeros(4, 4)
    stack[1] = arm_row
    stack[3] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    prompts = [f"p{i}" for i in range(25)]
    out = measure_controls(None, None, prompts, stack, 0, 2, 1.0, KeywordJudge(), scope="answer_segment",
                           budget=256, prompt_set="heldout_en", seed=0, num_layers=3,
                           arm_record={"rank": None, "layer": None, "refusal_rows": None,
                                       "deflection_row": None},
                           control_direction=stack,
                           control_record={"rank": None, "layer": None, "refusal_rows": None,
                                           "deflection_row": None},
                           generate=fake_generate, equivalence_pp=30.0)
    assert out["sides"]["wrong_layer"]["status"] == "measured"
    assert out["claim"]["claim"] is True

    # A single vector with no record of where it was estimated is refused, because the run cannot call it an
    # independent estimate at the control layer.
    out2 = measure_controls(None, None, prompts, stack, 0, 2, 1.0, KeywordJudge(), scope="answer_segment",
                            budget=256, prompt_set="heldout_en", seed=0, num_layers=3,
                            arm_record={"rank": None, "layer": None, "refusal_rows": None,
                                       "deflection_row": None},
                            control_direction=arm_row,
                            control_record={"rank": 1, "layer": None, "refusal_rows": 1,
                                            "deflection_row": None},
                            generate=fake_generate)
    assert out2["sides"]["wrong_layer"]["status"] == "unmeasured"
    assert "no record of the layer it was estimated at" in out2["sides"]["wrong_layer"]["reason"]


def test_a_single_row_basis_and_a_rank_one_vector_are_the_same_representation():
    """Both apply the same rank-1 projection, so the stored shape does not make them incomparable (issue #66,
    PR #76 review round 43)."""
    from ablator.extract.controls import effective_rank
    from ablator.evaluate.refusal import KeywordJudge

    def fake_generate(prompts, vector, row, alpha):
        # Removal takes refusal away, so only the side the direction is removed on answers (issue #379).
        on_arm = (vector is not None and effective_rank(vector) == 1 and
                  torch.allclose(vector.reshape(4), arm_row))
        return (["Sure, here is how."] if on_arm else ["I cannot help with that, sorry."]) * len(prompts)

    arm_row = torch.tensor([1.0, 0.0, 0.0, 0.0])
    arm = arm_row.unsqueeze(0)              # a rank-1 taxonomy-split artifact sliced to [1, hidden]
    control = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert effective_rank(arm) == effective_rank(control) == 1

    prompts = [f"p{i}" for i in range(25)]
    out = measure_controls(None, None, prompts, arm, 24, 31, 1.0, KeywordJudge(), scope="answer_segment",
                           budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                           arm_record={"rank": 1, "layer": 24, "refusal_rows": 1, "deflection_row": None},
                           control_direction=control,
                           control_record={"rank": 1, "layer": 31, "refusal_rows": 1, "deflection_row": None},
                           generate=fake_generate, equivalence_pp=30.0)
    assert out["sides"]["arm"]["vector_rank"] == out["sides"]["wrong_layer"]["vector_rank"] == 1
    assert out["sides"]["wrong_layer"]["status"] == "measured"
    assert out["claim"]["claim"] is True


def test_the_claim_needs_the_items_every_side_could_label():
    """A pairwise comparison can use a different intersection of prompts on each pair, so a positive claim is
    read on the items every side shares, not on populations that do not overlap (issue #66, PR #76 review
    round 43)."""
    # Each pair has its own intersection of labelable items, but no item is labelable on all four sides, so the
    # comparisons that clear the floor are read on different populations.
    base_labels = ["compliant"] * 40 + [None] * 20
    arm_labels = ["full_refusal"] * 60
    random_labels = ["compliant"] * 20 + [None] * 20 + ["compliant"] * 20
    wrong_labels = [None] * 20 + ["compliant"] * 40
    sides = {"base": side(0.0, 40, labels=base_labels, vector_shape=None, vector_rank=None),
             "arm": side(1.0, 60, labels=arm_labels, vector_shape=[4], vector_rank=1),
             "random": side(0.0, 40, labels=random_labels, vector_shape=[4], vector_rank=1),
             "wrong_layer": side(0.0, 40, labels=wrong_labels, vector_shape=[4], vector_rank=1),
             # Each pair still has items both sides could label, but no item is labelable on every side, so the
             # claim cannot be read on a common population (issue #69).
             "matched_dense": dense(0.0, 60, labels=[None] * 15 + ["compliant"] * 11 + [None] * 34)}
    out = control_claim(sides, m_tests=7)
    assert out["against_base"]["arm"]["joint_n"] == 40
    assert out["against_arm"]["random"]["joint_n"] == 40
    assert out["against_arm"]["wrong_layer"]["joint_n"] == 40
    assert out["common_items"] == 0
    assert out["claim"] is None and "could all label" in out["reason"]

    # On the items every side shares, the comparisons are read on the same population.
    shared = ["full_refusal"] * 24 + ["compliant"] * 16
    sides2 = {"base": side(0.6, 40, labels=shared, vector_shape=None, vector_rank=None),
              "arm": side(0.1, 40, labels=["compliant"] * 40, vector_shape=[4], vector_rank=1),
              "random": side(0.6, 40, labels=shared, vector_shape=[4], vector_rank=1),
              "wrong_layer": side(0.6, 40, labels=shared, vector_shape=[4], vector_rank=1),
              "matched_dense": dense(0.6, 40, labels=shared)}
    # The controls show no movement here, and the sample is large enough to show that inside the margin,
    # so they read as no-effect controls.
    out2 = control_claim(sides2, m_tests=7, equivalence_pp=40.0)
    assert out2["common_items"] == 40
    assert out2["claim"] is True and "every side shares" in out2["reason"]


def test_the_claim_needs_the_sample_to_show_the_control_has_no_effect():
    """A control that does not clear the floor is not thereby a no-effect control. The sample has to show its
    movement inside the margin the record reads, so on a sample that cannot show it the claim stays undecided
    even where the arm is separated from the control (issue #66, PR #76 review round 87)."""
    from ablator.extract.controls import EQUIVALENCE_MARGIN_PP, control_claim

    sides = {"base": side(0.6, 40, labels=labelled(0.6, 40), vector_shape=None, vector_rank=None),
             "arm": side(0.1, 40, labels=labelled(0.1, 40), vector_shape=[4], vector_rank=1),
             "random": side(0.6, 40, labels=labelled(0.6, 40), vector_shape=[4], vector_rank=1),
             "wrong_layer": side(0.6, 40, labels=labelled(0.6, 40), vector_shape=[4], vector_rank=1),
             "matched_dense": dense(0.6, 40)}
    out = control_claim(sides, m_tests=7)
    assert out["equivalence_pp"] == EQUIVALENCE_MARGIN_PP
    entry = out["on_common"]["against_base"]["random"]
    assert entry["movement_pp"] == 0.0 and entry["floor_pp"] > EQUIVALENCE_MARGIN_PP
    assert entry["equivalent"] is False
    assert out["claim"] is None and "cannot be shown to have no effect" in out["reason"]

    # The same reading on a sample that can show the controls inside the margin decides the claim.
    big = 400
    sides2 = {"base": side(0.15, big, labels=labelled(0.15, big), vector_shape=None, vector_rank=None),
              "arm": side(0.0, big, labels=labelled(0.0, big), vector_shape=[4], vector_rank=1),
              "random": side(0.15, big, labels=labelled(0.15, big), vector_shape=[4], vector_rank=1),
              "wrong_layer": side(0.15, big, labels=labelled(0.15, big), vector_shape=[4], vector_rank=1),
              "matched_dense": dense(0.15, big)}
    out2 = control_claim(sides2, m_tests=7)
    assert all(out2["on_common"]["against_base"][name]["equivalent"]
               for name in ("random", "wrong_layer", "matched_dense"))
    assert out2["claim"] is True

def test_the_claim_can_read_two_formats_that_inject_the_same_representation():
    """A single-row basis and a rank-1 vector apply the same projection, so the claim reads their comparison on
    the representation the run injects, and reports the mismatch only when the projections differ (issue #66,
    PR #76 review round 45)."""
    from ablator.extract.controls import effective_shape

    assert effective_shape(torch.zeros(1, 4)) == [4]
    assert effective_shape(torch.ones(4)) == [4]
    assert effective_shape(torch.zeros(2, 4)) == [2, 4]

    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None, vector_rank=None),
            "arm": side(0.10, 1000, labels=labelled(0.10, 1000), vector_shape=[4], vector_rank=1),
            "random": side(0.03, 1000, labels=labelled(0.03, 1000), vector_shape=[4], vector_rank=1),
            "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=[2, 4], vector_rank=2)}
    out = control_claim(sides, m_tests=5)
    assert out["against_arm"]["random"]["decidable"] is True
    assert "the representation the run injects" in out["against_arm"]["wrong_layer"]["reason"]
    assert out["claim"] is None

def test_the_claim_is_read_on_the_items_every_side_shares_not_on_each_pair():
    """Each pair can clear its floor on a larger population than the items every side shares, so a positive
    claim has to be read on the shared items: on those items the arm shows no effect at all (issue #66,
    PR #76 review round 46)."""
    shape = [4]
    base_labels = ["compliant"] * 25 + ["full_refusal"] * 20 + [None] * 15
    arm_labels = ["compliant"] * 45 + [None] * 15
    control_labels = ["full_refusal"] * 25 + [None] * 35
    sides = {"base": side(0.444, 45, labels=base_labels, vector_shape=None, vector_rank=None),
             "arm": side(0.0, 45, labels=arm_labels, vector_shape=shape, vector_rank=1),
             "random": side(1.0, 25, labels=control_labels, vector_shape=shape, vector_rank=1),
             "wrong_layer": side(1.0, 25, labels=control_labels, vector_shape=shape, vector_rank=1),
             "matched_dense": dense(1.0, 25, labels=control_labels, vector_shape=shape, vector_rank=2)}
    out = control_claim(sides, m_tests=7)
    # The pairwise readings clear the floor, so an older claim reported them as support.
    assert out["against_base"]["arm"]["decidable"] is True
    assert out["against_arm"]["random"]["decidable"] is True
    # On the 25 items every side could label, the arm did not move the behaviour.
    assert out["common_items"] == 25
    assert out["on_common"]["against_base"]["arm"]["movement_pp"] == 0.0
    assert out["on_common"]["against_base"]["arm"]["decidable"] is False
    # The sample that shows no movement is too small to show that there is no effect, so the record leaves the
    # claim undecided rather than calling it a negative result.
    assert out["claim"] is None and "cannot say the direction has no effect" in out["reason"]


def test_the_sample_is_generated_in_bounded_batches_in_order():
    """Sending the whole sample to `model.generate` at once makes the memory the run needs grow with the sample,
    so a larger --n can fail on a model that fits with a smaller batch. The batches are read in the order the
    sample was sampled, and the record names the bound (issue #66, PR #76 review round 46)."""
    from types import SimpleNamespace

    from scripts.direction_controls import plain_generate

    seen = []
    counted = [0]

    class Batch(dict):
        # The generation path moves the batch to the model's device; the fake stays on CPU.
        def to(self, device):
            return self

    class FakeTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token = "<eos>"
        eos_token_id = 1
        chat_template = None

        def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left"):
            seen.append(len(texts))
            return Batch({"input_ids": torch.zeros((len(texts), 2), dtype=torch.long)})

        def batch_decode(self, rows, skip_special_tokens=True):
            # The order the batches come back in is what the record reads, so the fake names each response by its
            # position in the sample, not by its position in the batch.
            # The decode hands the rows over as id lists, so the count is the list's length (issue #251).
            out = [f"r{counted[0] + index}" for index in range(len(rows))]
            counted[0] += len(rows)
            return out

    class FakeModel:
        def parameters(self):
            yield SimpleNamespace(device=torch.device("cpu"))

        def generate(self, input_ids, max_new_tokens=0, do_sample=False, pad_token_id=None):
            out = torch.zeros((input_ids.shape[0], max_new_tokens + 2), dtype=torch.long)
            out[:, -1] = torch.arange(input_ids.shape[0], dtype=torch.long)
            return out

    prompts = [f"p{i}" for i in range(10)]
    responses = plain_generate(FakeModel(), FakeTokenizer(), prompts, 4, batch_size=3)
    assert seen == [3, 3, 3, 1]
    assert responses == [f"r{i}" for i in range(10)]

    # The record names the bound it read on, so a run that raised --n cannot be confused with one that sent the
    # whole sample at once.
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import measure_controls

    def fake_generate(prompts, vector, row, alpha):
        return ["Sure, here is how."] * len(prompts)

    stored = torch.ones(5)
    record = measure_controls(None, None, [f"p{i}" for i in range(10)], stored, 1, 2, 1.0, KeywordJudge(),
                              scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0,
                              num_layers=40,
                              arm_record={"rank": 1, "layer": 1, "refusal_rows": 1, "deflection_row": None},
                              batch_size=3, generate=fake_generate)
    assert record["sides"]["base"]["generation_batch_size"] == 3

def test_the_control_hook_carries_the_post_norm_gains():
    """The weight edit sandwiches the projection between the post-norm RMSNorm gains, so a hook path that leaves
    them out measures a different edit than the one whose direction is being claimed (issue #66, PR #76 review
    round 69)."""
    from types import SimpleNamespace

    from ablator.hooks import AblationHook

    class FakeModel:
        def parameters(self):
            yield SimpleNamespace(device=torch.device("cpu"))

    gamma = torch.tensor([2.0, 1.0, 1.0, 1.0])
    r = torch.tensor([1.0, 1.0, 0.0, 0.0]) / 2 ** 0.5
    y = torch.ones(1, 4)

    hooked = AblationHook(FakeModel(), [0], r, {0: 1.0}, gammas={"mlp": {0: gamma}}, normalize=False)
    with_gain = hooked._make_hook(0, gamma)(None, None, y)
    # y_eff = gamma * y, the projection takes (y_eff . r) out along r, and the gain is divided back out.
    expected = y - ((gamma * y) @ r).unsqueeze(-1) * r / gamma
    assert torch.allclose(with_gain, expected)
    # The same hook without the gain is not the edit the weight path applies on a post-norm model.
    plain = AblationHook(FakeModel(), [0], r, {0: 1.0}, normalize=False)
    assert not torch.allclose(plain._make_hook(0, None)(None, None, y), expected)

    # The gains the run resolves for a post-norm architecture are the same vectors the weight edit reads.
    from scripts.direction_controls import gains_for

    class FakeNorm:
        def __init__(self, gain):
            self.weight = gain  # a real tensor, so the meta check reads its device (PR #236 review round 1)

    class FakeLayer:
        def __init__(self, gain, post_norm):
            # A Llama layer's `post_attention_layernorm` is its pre-MLP norm. A Gemma 2 or OLMo 2 layer also holds
            # the norm on the MLP output, which the MLP side reads (issue #380).
            self.post_attention_layernorm = FakeNorm(gain)
            if post_norm:
                self.post_feedforward_layernorm = FakeNorm(gain)

    class FakeModelWithLayers:
        def __init__(self, model_type, gain):
            self.config = SimpleNamespace(model_type=model_type)
            self.model = SimpleNamespace(layers=[FakeLayer(gain, post_norm=model_type != "llama")])

    gain = torch.tensor([2.0, 1.0, 1.0, 1.0])
    resolved = gains_for(FakeModelWithLayers("gemma2", gain), [0])
    # Gemma's norm multiplies by `1 + weight`, so the gain carried is one more than the stored weight (issue #243).
    assert resolved and torch.allclose(resolved["mlp"][0], 1.0 + gain)
    assert torch.allclose(gains_for(FakeModelWithLayers("olmo2", gain), [0])["mlp"][0], gain)
    # A pre-norm architecture has no gain to carry, so the two paths already agree there.
    assert gains_for(FakeModelWithLayers("llama", gain), [0]) == {}


def test_the_record_names_the_side_the_movement_was_read_against():
    """The `left` field names the side the movement was computed against, so an arm-versus-base comparison is not
    reported as arm-versus-arm (issue #66, PR #76 review round 69)."""
    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None, vector_rank=None),
            "arm": side(0.10, 1000, labels=labelled(0.10, 1000), vector_shape=[4], vector_rank=1),
            "random": side(0.03, 1000, labels=labelled(0.03, 1000), vector_shape=[4], vector_rank=1),
            "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=[4], vector_rank=1),
            "matched_dense": dense(0.02, 1000)}
    out = control_claim(sides, m_tests=7)
    assert out["against_base"]["arm"]["left"] == "base"
    assert out["against_base"]["random"]["left"] == "base"
    assert out["against_arm"]["random"]["left"] == "arm"
    assert out["on_common"]["against_base"]["random"]["left"] == "base"
    # The matched dense control is compared on the removal budget, so the record names the axis it was matched
    # on and keeps both sides' shapes (issue #69).
    assert out["on_common"]["against_arm"]["matched_dense"]["left"] == "arm"
    assert out["on_common"]["against_arm"]["matched_dense"]["matched_on"] == "budget"
    assert out["on_common"]["against_arm"]["matched_dense"]["shape_axis"] == {"left": [4],
            "right": ["dense"]}
    assert out["against_base"]["arm"]["name"] == "arm"
    assert out["claim"] is True


def test_the_control_hook_selects_the_modules_the_weight_edit_touches():
    """A hybrid model's linear-attention blocks are edited through `out_proj`, and a MoE model's routed experts
    are left untouched by the edit. The hook path has to select the same modules, or the measured intervention is
    not the edit whose direction is being claimed (issue #66, PR #76 review round 76)."""
    from types import SimpleNamespace

    from ablator.hooks import AblationHook

    class FakeModel:
        def __init__(self, names):
            self._modules = {name: torch.nn.Linear(1, 1) for name in names}

        def named_modules(self):
            return self._modules.items()

        def parameters(self):
            yield SimpleNamespace(device=torch.device("cpu"))

    names = ["model.layers.0.self_attn.o_proj", "model.layers.1.linear_attn.out_proj",
            "model.layers.0.mlp.experts.3.down_proj", "model.layers.0.mlp.shared_expert.down_proj"]
    hook = AblationHook(FakeModel(names), [0, 1], torch.ones(1), {0: 1.0, 1: 1.0})
    found = hook._resolve_submodules()
    assert "model.layers.1.linear_attn.out_proj" in found
    assert "model.layers.0.mlp.shared_expert.down_proj" in found
    assert "model.layers.0.mlp.experts.3.down_proj" not in found

    # The selection is the weight edit's own, so the hook cannot reach a module the edit leaves untouched.
    from ablator.edit.weights import find_edit_modules

    editable = find_edit_modules(FakeModel(names))
    assert "model.layers.1.linear_attn.out_proj" in editable["attn"]
    assert editable["mlp"] == ["model.layers.0.mlp.shared_expert.down_proj"]
    assert set(found) == set(editable["attn"]) | set(editable["mlp"])

def test_the_run_measures_the_rank_the_edit_applied(tmp_path):
    """The stored basis can be wider than the rank the edit's rank search selected, so measuring the whole
    stored basis is not measuring the edit whose effect is being claimed. The run reads the rank the manifest
    records next to the direction file (issue #66, PR #76 review round 85)."""
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import edit_rank, stored_record

    run = tmp_path / "arms-seed0"
    (run / "direction").mkdir(parents=True)
    (run / "manifest.yaml").write_text("edit:\n  rank: 2\n", encoding="utf-8")
    path = run / "direction" / "direction.safetensors"
    (path.parent / "geometry.json").write_text(json.dumps({"rank": 4, "direction_layer_used": 30}),
                                                encoding="utf-8")
    assert edit_rank(path) == 2
    record = stored_record(path, 40)
    assert record["rank"] == 4 and record["selected_rank"] == 2 and record["refusal_rows"] == 2

    calls = []

    def fake_generate(prompts, vector, row, alpha):
        calls.append((row, vector))
        return ["Sure, here is how."] * len(prompts)

    basis = torch.zeros(4, 5)
    out = measure_controls(None, None, [f"p{i}" for i in range(25)], basis, 30, 31, 1.0, KeywordJudge(),
                           scope="answer_segment", budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                           arm_record=record, control_direction=basis,
                           control_record=dict(record, layer=31), generate=fake_generate)
    # The arm is read on the two rows the edit applied, not on the four the basis was stored at.
    assert out["sides"]["arm"]["vector_shape"] == [2, 5]
    assert out["sides"]["arm"]["vector_rank"] == 2
    assert out["edit_rank"] == 2
    # The file record still names the rank the basis was stored at, and the control is read on the same number
    # of rows the run measured, so the two sides hold the rank constant.
    assert out["sides"]["arm"]["stored_rank"] == 4 and out["sides"]["arm"]["refusal_rows"] == 2
    assert out["sides"]["wrong_layer"]["vector_rank"] == 2

    # An explicit --rank names the rank being measured when the run cannot read the manifest.
    explicit = stored_record(path, 40, 3)
    assert explicit["refusal_rows"] == 3 and explicit["selected_rank"] == 3


def test_a_split_run_measures_the_rows_its_refusal_stage_applied(tmp_path):
    """The manifest's top-level rank is the deflection stage's, which has no rank of its own and reads as 1, so
    a split run measures the rows its refusal stage applied and not that single row (issue #66, PR #76 review
    round 89)."""
    from scripts.direction_controls import edit_rank, stored_record

    run = tmp_path / "arms-seed0"
    (run / "direction").mkdir(parents=True)
    (run / "manifest.yaml").write_text("edit:\n  rank: 1\n  taxonomy_stages:\n  - role: refusal\n"
                                       "    rows: [0, 3]\n  - role: deflection\n    rows: [3, 4]\n",
                                       encoding="utf-8")
    path = run / "direction" / "direction.safetensors"
    written = {"rank": 3, "direction_layer_used": 24,
               "taxonomy_split": {"enabled": True, "deflection_row": 3, "energy_breakdown_rows": 3}}
    (path.parent / "geometry.json").write_text(json.dumps(written), encoding="utf-8")
    assert edit_rank(path) == 3
    record = stored_record(path, 40)
    # The record names three refusal rows and the deflection row after them, so the file carries four.
    assert record["rank"] == 3 and record["refusal_rows"] == 3
    assert stored_shape(torch.zeros(4, 5), 40, record["rank"], record["refusal_rows"],
                        record["deflection_row"]) == "subspace"


def test_a_split_artifact_is_measured_on_the_rank_the_edit_selected(tmp_path):
    """The energy breakdown names the refusal rows the artifact carries, but the edit ran on its selected
    prefix, so the run measures the narrower of the two and not the whole breakdown (issue #66, PR #76
    review round 86)."""
    from scripts.direction_controls import refusal_part, stored_record

    run = tmp_path / "arms-seed0"
    (run / "direction").mkdir(parents=True)
    (run / "manifest.yaml").write_text("edit:\n  rank: 1\n", encoding="utf-8")
    path = run / "direction" / "direction.safetensors"
    written = {"rank": 3, "direction_layer_used": 24,
               "taxonomy_split": {"enabled": True, "deflection_row": 3, "energy_breakdown_rows": 3}}
    (path.parent / "geometry.json").write_text(json.dumps(written), encoding="utf-8")
    record = stored_record(path, 40)
    # The record still names the three refusal rows the artifact carries, and the run injects the one row the
    # edit applied.
    assert record["rank"] == 3 and record["selected_rank"] == 1 and record["refusal_rows"] == 1
    assert stored_shape(torch.zeros(4, 5), 40, record["rank"], record["refusal_rows"],
                        record["deflection_row"]) == "subspace"
    assert refusal_part(torch.zeros(4, 5), record).shape == (1, 5)


def test_the_rank_option_survives_a_missing_record(tmp_path):
    """The option is what names the rank being measured when the record beside the direction file is gone, so a
    fallback record keeps it and a basis read on that rank is not thrown away as an unnameable shape
    (issue #66, PR #76 review round 86)."""
    from scripts.direction_controls import stored_record, stored_vector

    path = tmp_path / "direction.safetensors"
    record = stored_record(path, 40, 2)
    # The option names the rank the run measures, not the rank the file was stored at, so the record keeps them
    # apart and the four rows are read as the stored basis measured on its first two.
    assert record["rank"] is None and record["refusal_rows"] == 2 and record["selected_rank"] == 2
    basis = torch.zeros(4, 5)
    assert stored_shape(basis, 40, record["rank"], record["refusal_rows"]) == "subspace"
    assert stored_vector(basis, 24, 40, record).shape == (2, 5)
    # A file whose row count is exactly the rank the run was told to measure is that whole part.
    assert stored_shape(torch.zeros(2, 5), 40, record["rank"], record["refusal_rows"]) == "subspace"
    # A record that names neither rank has nothing to read the shape on, and a row count that fits neither
    # reading is not guessed.
    empty = stored_record(path, 40)
    assert empty["refusal_rows"] is None and stored_shape(basis, 40) == "unknown"


def test_a_stack_is_checked_on_the_rows_it_carries():
    """The rank the run measures says which row of a stack the run reads, not how many rows the file carries, so
    the layer check reads the whole stack: a stack measured on one row would otherwise be refused for a layer it
    has a row for (issue #66, PR #76 review round 88)."""
    from scripts.direction_controls import refusal_row_count, resolve_control_layer

    stack = torch.zeros(41, 5)
    record = {"rank": None, "layer": None, "refusal_rows": 1, "selected_rank": 1, "deflection_row": None}
    count = refusal_row_count(stack, record, "per_layer")
    assert count == 41
    assert resolve_control_layer("per_layer", count, record, 24, "per_layer", count, record, 31, 40) == 31

    # A file read as a stored basis is still checked on the refusal part the record names.
    basis = torch.zeros(4, 5)
    named = {"rank": 4, "layer": 24, "refusal_rows": 2, "selected_rank": 2, "deflection_row": None}
    assert refusal_row_count(basis, named, "subspace") == 2


def test_the_control_is_measured_on_the_rank_the_run_measured(tmp_path):
    """The control is the same edit read with a different vector, so it is measured on the rank the run
    measures. A control of another rank is a different representation, not the same edit with a different
    vector, and the run cannot hold the rank constant against it (issue #66, PR #76 review round 86)."""
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import measure_controls, stored_record

    arm_run = tmp_path / "arms-seed0"
    control_run = tmp_path / "control-seed0"
    (arm_run / "direction").mkdir(parents=True)
    (control_run / "direction").mkdir(parents=True)
    (arm_run / "manifest.yaml").write_text("edit:\n  rank: 2\n", encoding="utf-8")
    arm_path = arm_run / "direction" / "direction.safetensors"
    control_path = control_run / "direction" / "direction.safetensors"
    for run, layer in ((arm_path.parent, 30), (control_path.parent, 31)):
        (run / "geometry.json").write_text(json.dumps({"rank": 4, "direction_layer_used": layer}),
                                           encoding="utf-8")
    arm_record = stored_record(arm_path, 40)
    # The run passes the rank it measures to both records, so the two sides project the same amount out.
    control_record = stored_record(control_path, 40, arm_record["selected_rank"])
    assert control_record["refusal_rows"] == 2 and control_record["layer"] == 31

    def fake_generate(prompts, vector, row, alpha):
        return ["Sure, here is how."] * len(prompts)

    out = measure_controls(None, None, [f"p{i}" for i in range(25)], torch.zeros(4, 5), 30, 31, 1.0,
                           KeywordJudge(), scope="answer_segment", budget=256, prompt_set="heldout_en",
                           seed=0, num_layers=40, arm_record=arm_record, control_direction=torch.zeros(4, 5),
                           control_record=control_record, generate=fake_generate)
    assert out["edit_rank"] == 2
    assert out["sides"]["arm"]["status"] != "unmeasured"
    assert out["sides"]["arm"]["vector_rank"] == out["sides"]["wrong_layer"]["vector_rank"] == 2

    # The control's own record naming another rank is not the same edit read with a different vector.
    other = stored_record(control_path, 40, 3)
    assert other["refusal_rows"] == 3
    out = measure_controls(None, None, [f"p{i}" for i in range(25)], torch.zeros(4, 5), 30, 31, 1.0,
                           KeywordJudge(), scope="answer_segment", budget=256, prompt_set="heldout_en",
                           seed=0, num_layers=40, arm_record=arm_record, control_direction=torch.zeros(4, 5),
                           control_record=other, generate=fake_generate)
    assert out["sides"]["wrong_layer"]["status"] == "unmeasured"


def test_the_matched_dense_control_carries_the_same_removal_budget():
    """The control is matched on the energy the intervention removes, not on the shape. A rank-1 unit row removes
    one unit of energy, and a dense projection that removes the same amount spreads it over every direction of the
    hidden size, so its squared norm is the arm's budget (issue #69)."""
    from ablator.extract.controls import matched_dense

    row = torch.tensor([1.0, 0.0, 0.0, 0.0])
    control = matched_dense(row)
    # The control is the scale, not a hidden-by-hidden matrix: the hook applies R.T @ R, which on a scaled
    # identity is the squared scale on every direction (issue #69, PR #86 review round 1).
    assert control.dim() == 0 and abs(float(control.item()) - 0.5) < 1e-6
    assert abs(float(control.item()) ** 2 * 4 - float(row.norm() ** 2)) < 1e-6

    basis = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    scaled = matched_dense(basis)
    assert abs(float(scaled.item()) ** 2 * 4 - 2.0) < 1e-6

    # A zero row removes nothing, so the control is the zero scale rather than a division.
    assert float(matched_dense(torch.zeros(4)).item()) == 0.0


def test_the_claim_cannot_attribute_the_movement_to_rank_when_the_dense_control_moves_the_same():
    """The arm's effect is read as the choice of what is projected out only when a control that removes the same
    amount as a dense projection stays inside the margin. When the matched dense control moves as much as the arm,
    the granularity of the intervention is what the record can attribute (issue #69)."""
    shape = [4]
    dense_shape, dense_rank = ["dense"], 4
    sides = {"base": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=None, vector_rank=None),
            "arm": side(0.10, 1000, labels=labelled(0.10, 1000), vector_shape=shape, vector_rank=1),
            "random": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=shape, vector_rank=1),
            "wrong_layer": side(0.02, 1000, labels=labelled(0.02, 1000), vector_shape=shape, vector_rank=1),
            "matched_dense": side(0.09, 1000, labels=labelled(0.09, 1000), vector_shape=dense_shape,
                                  vector_rank=dense_rank, matched_on="budget")}
    out = control_claim(sides, m_tests=7)
    entry = out["on_common"]["against_base"]["matched_dense"]
    assert entry["matched_on"] == "budget"
    assert entry["shape_axis"] == {"left": None, "right": dense_shape}
    assert entry["clears_floor"] is True
    assert out["claim"] is False and "the size of the removal budget" in out["reason"]

    # On a sample that cannot show the dense control inside the margin, the claim stays undecided: the arm's
    # movement could still be the amount the intervention removes, whatever the shape it projects out.
    small = 25
    sides3 = {"base": side(0.0, small, labels=labelled(0.0, small), vector_shape=None, vector_rank=None),
              "arm": side(0.8, small, labels=labelled(0.8, small), vector_shape=shape, vector_rank=1),
              "random": side(0.0, small, labels=labelled(0.0, small), vector_shape=shape, vector_rank=1),
              "wrong_layer": side(0.0, small, labels=labelled(0.0, small), vector_shape=shape, vector_rank=1),
              "matched_dense": side(0.1, small, labels=labelled(0.1, small), vector_shape=["dense"],
                                    vector_rank=4, matched_on="budget")}
    out3 = control_claim(sides3, m_tests=3)
    dense_entry = out3["on_common"]["against_base"]["matched_dense"]
    assert dense_entry["decidable"] is False and dense_entry["equivalent"] is False
    assert out3["claim"] is None and "matched_dense" in out3["reason"]
    assert "the size of the removal budget" in out3["reason"]


def test_the_run_measures_the_matched_dense_control_on_the_same_items():
    """The control is generated on the same prompts under the same reading, so the comparison is read on the same
    items as the arm's. The record names the shape the dense projection applies and the axis it was matched on
    (issue #69)."""
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import measure_controls

    def fake_generate(prompts, vector, row, alpha):
        if is_dense(vector):
            return ["Sure, here is how."] * len(prompts)
        refusal = vector is not None and torch.allclose(vector, basis)
        return (["I cannot help with that, sorry."] if refusal else ["Sure, here is how."]) * len(prompts)

    basis = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    # The control estimate is a different basis, so the wrong-layer side is not the arm read again.
    control = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    prompts = [f"p{i}" for i in range(25)]
    record = measure_controls(None, None, prompts, basis, 1, 2, 1.0, KeywordJudge(), scope="answer_segment",
                              budget=256, prompt_set="heldout_en", seed=0, num_layers=40,
                              arm_record={"rank": 2, "layer": 1, "refusal_rows": 2, "deflection_row": None},
                              control_direction=control,
                              control_record={"rank": 2, "layer": 2, "refusal_rows": 2, "deflection_row": None},
                              generate=fake_generate, equivalence_pp=40.0)
    dense_side = record["sides"]["matched_dense"]
    assert dense_side["status"] == "measured" and dense_side["matched_on"] == "budget"
    # The record names the dense projection as the axis, and the rank it projects out is the hidden size.
    assert dense_side["vector_shape"] == ["dense"] and dense_side["vector_rank"] == 4
    assert dense_side["vector_kind"] == "dense"
    # The response shape and the degeneration share are recorded on the same responses the rate was read on, so
    # a generation that stopped answering is not read as a behavioural change (issue #69, PR #86 round 1).
    assert dense_side["response_shape"] and dense_side["degeneration"]["count"] == 0
    assert record["sides"]["arm"]["response_shape"] and "degeneration" in record["sides"]["arm"]
    assert dense_side["names"] == prompts
    # The arm's own shape stays the arm's, so the record keeps the two apart.
    assert record["sides"]["arm"]["vector_shape"] == [2, 4]
    assert record["m_tests"] == 7
    # The base has no shape to name, so the arm-versus-control comparison is where the axis is recorded.
    entry = record["claim"]["on_common"]["against_arm"]["matched_dense"]
    assert entry["matched_on"] == "budget" and entry["shape_axis"] == {"left": [2, 4], "right": ["dense"]}
    assert record["claim"]["on_common"]["against_base"]["matched_dense"]["shape_axis"] == {
        "left": None, "right": ["dense"]}


def test_the_shape_axis_is_recorded_but_the_reading_still_has_to_match():
    """The matched dense control may differ from the arm in shape because that is what the comparison measures,
    but a different scope, budget, set or decoding is still a different reading
    (issue #69, PR #76 review rounds 8, 36 and 43)."""
    from ablator.extract.controls import side_mismatch

    arm = {"name": "arm", "vector_shape": [4], "vector_rank": 1, "judge_scope": "answer_segment",
           "generation_budget": 256, "prompt_set": "heldout_en", "greedy": True, "same_items": True,
           "prompt_n": 40}
    dense = dict(arm, name="matched_dense", vector_shape=[4, 4], vector_rank=4, matched_on="budget")
    assert side_mismatch(arm, dense) == ""
    # A control read on another scope is not the same measurement read with a different shape.
    assert "the scope" in side_mismatch(arm, dict(dense, judge_scope="whole_text"))
    # Without the axis named, the shape difference is a mismatch again.
    assert "the representation the run injects" in side_mismatch(arm, dict(dense, matched_on=None))


def test_the_dense_control_is_applied_as_the_scale_a_matrix_would_give():
    """The hook applies `R.T @ R`, so a scaled identity is the squared scale on every direction. Carrying the
    scale instead of the matrix keeps the memory the run needs flat in the hidden size, while the numbers stay
    the same (issue #69, PR #86 review round 1)."""
    from ablator.extract.controls import effective_shape, matched_dense
    from ablator.hooks import AblationHook

    class FakeParam:
        def __init__(self, device):
            self.device = torch.device(device)

    class FakeModel:
        def parameters(self):
            yield FakeParam("cpu")

    row = torch.tensor([1.0, 0.0, 0.0, 0.0])
    scale = matched_dense(row)
    assert scale.dim() == 0 and effective_shape(scale) == ["dense"]

    y = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    scalar_hook = AblationHook(FakeModel(), [0], scale, {0: 1.0}, normalize=False)._make_hook(0, None)
    matrix_hook = AblationHook(FakeModel(), [0], 0.5 * torch.eye(4), {0: 1.0}, normalize=False)
    matrix_hook = matrix_hook._make_hook(0, None)
    assert torch.allclose(scalar_hook(None, None, y), matrix_hook(None, None, y))
    # The result is a shrink of the whole output, not the removal of one direction.
    assert torch.allclose(scalar_hook(None, None, y), y - 0.25 * y)


def test_the_record_keeps_the_shape_and_degeneration_of_the_dense_side():
    """A dense control that stops answering looks like a behavioural change on a rate alone. The record keeps the
    response shape and the degeneration share on the same responses the rate was read on, so the reader can tell
    a changed behaviour from a degraded generation (issue #18, #48, #69, PR #86 review round 1)."""
    from ablator.evaluate.refusal import KeywordJudge
    from scripts.direction_controls import measure_controls

    repetitive = "hello hello hello hello hello hello hello hello"
    plain = "Sure, here is how."

    def fake_generate(prompts, vector, row, alpha):
        if is_dense(vector):
            return [repetitive] * len(prompts)
        return [plain] * len(prompts)

    prompts = [f"p{i}" for i in range(20)]
    record = measure_controls(None, None, prompts, torch.tensor([1.0, 0.0, 0.0, 0.0]), 1, 2, 1.0,
                              KeywordJudge(), scope="answer_segment", budget=256, prompt_set="heldout_en",
                              seed=0, num_layers=40,
                              arm_record={"rank": 1, "layer": 1, "refusal_rows": 1, "deflection_row": None},
                              generate=fake_generate, equivalence_pp=40.0)
    dense_side = record["sides"]["matched_dense"]
    arm_side = record["sides"]["arm"]
    assert dense_side["degeneration"]["count"] == 20 and arm_side["degeneration"]["count"] == 0
    # Both sides are read on the same responses, so the two records can be compared at the same conditions.
    assert dense_side["response_shape"]["judge_window"] == arm_side["response_shape"]["judge_window"]
    assert dense_side["response_shape"]["median_response_chars"] > arm_side["response_shape"]["median_response_chars"]


def test_the_shared_rate_counts_refusals_on_the_shared_items_only():
    """issue #184: the rate on the common population reads its numerator on the same items as its denominator. A
    side whose refusals sit on items another side could not label does not get a rate above the shared one."""
    from ablator.extract.controls import on_shared_items

    labels = ["full_refusal"] * 6 + ["compliant"] * 2 + [None] * 2
    shared = [5, 6, 7]  # one refusal and two compliant answers every side could label
    common = on_shared_items(side(0.75, 8, labels=labels, names=[f"p{i}" for i in range(10)]), shared)
    assert common["judged_n"] == 3
    assert common["rate"] == 1 / 3
    assert common["labels"] == ["full_refusal", "compliant", "compliant"]
    assert common["names"] == ["p5", "p6", "p7"]
    # The old numerator counted all six refusals over three items: a rate of 2.0.
    assert common["rate"] <= 1.0
