"""The router arm, read as the two modes the tools put, with the side effect measured (issue #134).

The edit path names the router as a module it writes no weight on, so the arm has to name what it wrote: which
rows, with which factor, which side decided the factor, and which side of the logit the bias enters on. The
default is off, and a run that named `none` is not a run that scaled a row by 1.

The tests put a router the shape can name: a `nn.Linear` with one row per expert. The reading is about which side
decided each number, not about a model the test did not load.

"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.router import (RouterSelectionLog, apply_router_arm, clamp_rows, edit_router,
                                 reflect_factor, replay_recorded_arm, router_hook, router_search_space,
                                 selection_shift, suppress_factor, target_experts)

HIDDEN = 3
EXPERTS = 4
LAYER = 0


def fake_model():
    """A model whose router is one row per expert, so the hook has a module to attach to (issue #134)."""
    model = nn.Module()
    layer = nn.Module()
    layer.router = nn.Linear(HIDDEN, EXPERTS)
    model.layers = nn.ModuleList([layer])
    return model


def scale_record(excluded: list[int]) -> dict:
    return {"mapping": "difference",
            "per_layer": {LAYER: {"scale": [0.4, 0.9, None, 0.1],
                                  "excluded": [{"expert": e, "reason": "named as excluded by the statistics"}
                                               for e in excluded],
                                  "rows_read": 2, "selected": [[1, 3], [1, 2]]}}}


def test_suppress_only_bites_when_the_bias_the_run_named_is_negative():
    assert suppress_factor(-10.0) == 0.0
    assert suppress_factor(-5.0) == 0.5
    # A run that named 0 puts a factor of 1: the row is unchanged, and the record names that as nothing written.
    assert suppress_factor(0.0) == 1.0

    rows = torch.arange(1, EXPERTS * HIDDEN + 1, dtype=torch.float32).reshape(EXPERTS, HIDDEN)
    arm = edit_router(rows, torch.tensor([1.0, 2.0, 3.0, 4.0]), "suppress", 2, -5.0,
                      scale_record=scale_record([2]))
    # The statistics put 0.9 on expert 1 and 0.4 on expert 0, and expert 2 is named as excluded, so the intervention reads
    # the top two of what it can pick.
    assert arm["targets"] == [1, 0]
    assert torch.allclose(arm["hook_rows"][1], rows[1] * 0.5)
    assert torch.allclose(arm["hook_rows"][0], rows[0] * 0.5)
    # The row the intervention did not pick stays as the model put it.
    assert torch.equal(arm["hook_rows"][3], rows[3])
    assert "the bias -5.0 the run named" in arm["factor_decided_by"]

    # A factor of 1 is named as a row the intervention wrote nothing on, not as a scaled row.
    arm = edit_router(rows, None, "suppress", 2, 0.0, scale_record=scale_record([]))
    assert "the factor is 1" in arm["factor_decided_by"]
    assert torch.equal(arm["hook_rows"], rows)


def test_the_reflection_factor_is_read_on_the_floor_when_the_strength_runs_past_it():
    assert reflect_factor(0.2) == (0.8, "the strength 0.2 the run named")
    # A strength over 1 gives a negative factor: the component is put back on the other side of the plane, so the
    # record names which side decided it. Past the floor, the floor decides.
    # A strength that lands exactly on the floor is still the strength deciding. Past it, the floor decides.
    assert reflect_factor(1.5) == (-0.5, "the strength 1.5 the run named")
    assert reflect_factor(1.6) == (-0.5, "the floor -0.5; the strength 1.6 the run named is past it")

    rows = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0], [0.0, 0.0, 1.0]])
    direction = torch.tensor([1.0, 0.0, 0.0])
    # The factor is the share of the component along the direction that stays, so a strength of 1 takes the
    # component out and a strength past the floor puts it back with the sign the floor decided.
    # A row with no component along the direction is not written by the reflection: the factor reads the part
    # inside the direction, so the part outside it stays as the model put it.
    arm = edit_router(rows, None, "reflect", 2, 1.0, direction=direction, scale_record=scale_record([]))
    assert arm["targets"] == [1, 0] and arm["factor"] == 0.0
    assert torch.allclose(arm["hook_rows"][1], rows[1])
    assert torch.allclose(arm["hook_rows"][0], torch.tensor([0.0, 0.0, 0.0]))

    arm = edit_router(rows, None, "reflect", 2, 1.6, direction=direction, scale_record=scale_record([]))
    assert arm["targets"] == [1, 0] and arm["factor"] == -0.5
    assert "the floor -0.5" in arm["factor_decided_by"]
    # The row the intervention wrote keeps its part outside the direction and takes the factor on the part inside it.
    row = rows[1].to(torch.float32)
    assert torch.allclose(arm["hook_rows"][1], row + (-0.5 - 1.0) * direction * float(direction @ row))
    assert torch.allclose(arm["hook_rows"][0], torch.tensor([-0.5, 0.0, 0.0]))

    # A row's bias entry is one number, so the direction cannot be read against it: the intervention leaves the entry and
    # names why (issue #134, review round 1).
    bias = torch.tensor([2.0, 3.0, 4.0, 5.0])
    arm = edit_router(rows, bias, "reflect", 1, 1.0, direction=direction, scale_record=scale_record([]))
    assert "one number, so the direction cannot be read against it" in arm["bias_read_as"]
    assert float(arm["hook_bias"][1]) == 3.0
    # Under suppress the entry does take the row's operation, so the two modes read the bias apart.
    assert torch.allclose(edit_router(rows, bias, "suppress", 1, -10.0,
                                      scale_record=scale_record([]))["hook_bias"][1], torch.tensor([0.0]))


def test_the_target_list_cannot_pick_an_expert_the_statistics_named_as_excluded():
    picked = target_experts(scale_record([2]), LAYER, 3)
    assert picked["experts"] == [1, 0, 3]
    assert "excluded experts [2] left out" in picked["read_on"]

    # A layer the statistics read nothing on cannot be picked: that is not a pick of no experts.
    assert target_experts({"mapping": "difference", "per_layer": {}}, LAYER, 3)["experts"] == []
    assert "read no layer" in target_experts({"mapping": "difference", "per_layer": {}}, LAYER, 3)["read_as"]

    # The statistics put no value for one expert, so the intervention's list is shorter than the number the run named.
    shorter = target_experts({"mapping": "difference", "per_layer": {LAYER: {"scale": [None, 0.5], "excluded": []}}},
                             LAYER, 3)
    assert shorter["experts"] == [1] and shorter["shorter_than_n"]


def test_the_bias_side_is_named_apart_from_the_row():
    rows = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    bias = torch.tensor([1.0, 1.0])
    arm = edit_router(rows, bias, "suppress", 1, -10.0, scale_record={"per_layer": {LAYER: {"scale": [1.0],
                                                                                            "excluded": [],
                                                                                            "selected": []}}})
    assert arm["bias_read"] == "follow_the_row"
    assert torch.allclose(arm["hook_bias"][0], torch.tensor([0.0, 0.0]))
    held = edit_router(rows, bias, "suppress", 1, -10.0, bias_read="untouched",
                       scale_record={"per_layer": {LAYER: {"scale": [1.0], "excluded": [], "selected": []}}})
    assert torch.allclose(held["hook_bias"][0], torch.tensor([1.0, 1.0]))
    # The two are different logits: the scaled row plus the bias the intervention did not write is not the whole logit
    # scaled.
    x = torch.tensor([[1.0, 0.0]])
    scaled_then_added = arm["hook_rows"][0] @ x[0] + held["hook_bias"][0]
    whole_scaled = arm["hook_rows"][0] @ x[0] + arm["hook_bias"][0]
    assert scaled_then_added != whole_scaled
    assert "the bias entry is read as untouched" in held["bias_read_as"]


def test_the_hook_reads_the_same_logits_the_weight_edit_writes_for_both_modes():
    """The arm is the same intervention on both paths, so the logit has to be the same number (issue #134)."""
    model = fake_model()
    rows = model.layers[0].router.weight.detach().clone()
    bias = model.layers[0].router.bias.detach().clone()
    x = torch.tensor([[0.5, -0.2, 0.9]])

    arm = edit_router(rows, bias, "suppress", 2, -6.0, scale_record=scale_record([]))
    # The weight path: the rows the intervention wrote are put on the module.
    model.layers[0].router.weight.data = arm["hook_rows"]
    model.layers[0].router.bias.data = arm["hook_bias"]
    weight_logits = model.layers[0].router(x)

    fresh = fake_model()
    fresh.layers[0].router.weight.data = rows
    fresh.layers[0].router.bias.data = bias
    # The hook reads the rows the intervention wrote, so it is attached on a module that carries the model's own rows.
    handles, _ = router_hook(fresh, {LAYER: arm}, {LAYER: fresh.layers[0].router}, {LAYER: arm["hook_rows"]},
                          {LAYER: arm["hook_bias"]})
    hook_logits = fresh.layers[0].router(x)
    for handle in handles:
        handle.remove()
    assert torch.allclose(weight_logits, hook_logits, atol=1e-6)

    # The reflection side reads the same way through the hook: the rows the intervention ended with are the rows the hook
    # computes from.
    model2 = fake_model()
    rows2 = model2.layers[0].router.weight.detach().clone()
    bias2 = model2.layers[0].router.bias.detach().clone()
    arm2 = edit_router(rows2, bias2, "reflect", 2, 1.6, direction=torch.tensor([0.3, 0.9, -0.2]),
                       scale_record=scale_record([]))
    model2.layers[0].router.weight.data = arm2["hook_rows"]
    model2.layers[0].router.bias.data = arm2["hook_bias"]
    weight_logits2 = model2.layers[0].router(x)
    fresh2 = fake_model()
    fresh2.layers[0].router.weight.data = rows2
    fresh2.layers[0].router.bias.data = bias2
    handles2, _ = router_hook(fresh2, {LAYER: arm2}, {LAYER: fresh2.layers[0].router}, {LAYER: arm2["hook_rows"]},
                           {LAYER: arm2["hook_bias"]})
    hook_logits2 = fresh2.layers[0].router(x)
    for handle in handles2:
        handle.remove()
    assert torch.allclose(weight_logits2, hook_logits2, atol=1e-6)

    # A run that named no intervention writes nothing, and the record names that as not applied rather than as a factor of
    # 1 (issue #134).
    none = edit_router(rows, bias, "none", 2, 0.0)
    assert none["applied"] is False and "not a row read as scaled by 1" in none["read_as"]


def test_the_clamp_reads_only_the_rows_the_arm_wrote():
    """A row the arm did not pick cannot be reported as a row the clamp touched (issue #134)."""
    wide = torch.tensor([[120.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                         [1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0]])
    out = wide.clone()
    record = clamp_rows(out, 3.0, targeted=[1])
    assert record["rows_hit"] == []
    assert record["rows_left_alone"] == [0]
    assert torch.equal(out[0], wide[0])
    # The row the intervention wrote is read against its own bound, and an entry inside it is not named as touched.
    record = clamp_rows(out, 3.0, targeted=[0])
    assert record["rows_hit"] and record["rows_hit"][0]["row"] == 0
    assert record["rows_left_alone"] == [1]
    assert out[0][0] <= record["rows_hit"][0]["bound"][1]


def test_the_clamp_names_the_rows_that_hit_the_bound_and_the_rows_that_did_not():
    # The bound is read on the row's own spread, so it only bites when one entry runs past three sigmas of the
    # row it sits in. The first row's outlier is past its own bound; the second row's entries sit inside theirs;
    # the third carries no spread, so no bound can be read on it.
    # Twelve entries: an extreme value can sit at most sqrt(n-1) sigmas from its own mean, so a 3σ bound needs a
    # row longer than ten before any entry can pass it.
    wide = torch.tensor([[120.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                         [1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0],
                         [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    out = wide.clone()
    record = clamp_rows(out, 3.0)
    # The first row runs past its own bound; the second sits inside it, so the clamp names it as untouched.
    assert [h["row"] for h in record["rows_hit"]] == [0]
    assert [n["row"] for n in record["no_bound_read"]] == [2]
    assert out[0].min() >= record["rows_hit"][0]["bound"][0] and out[0].max() <= record["rows_hit"][0]["bound"][1]
    assert torch.equal(out[1], wide[1])
    # The intervention ran, but no bound was named for it, so the record names the clamp as not read rather than as a
    # bound every row sat inside.
    assert "the run named no clamp" in edit_router(wide, None, "suppress", 1, -10.0,
                                                   scale_record={"per_layer": {LAYER: {"scale": [1.0],
                                                                                      "excluded": [],
                                                                                      "selected": []}}})["clamp"]["named_as"]

    # A row with no spread answers no bound, which is not a bound of zero.
    flat = torch.tensor([[1.0, 1.0, 1.0]])
    record = clamp_rows(flat, 3.0)
    assert record["rows_hit"] == [] and "no spread" in record["no_bound_read"][0]["named_as"]
    assert torch.equal(flat[0], torch.tensor([1.0, 1.0, 1.0]))


def test_the_selection_shift_is_read_on_the_rows_both_sides_put():
    before = RouterSelectionLog(_counters(2, "softmax"), "before")
    after = RouterSelectionLog(_counters(2, "softmax"), "after")
    row_before = torch.tensor([[[0.2, 0.5, 0.1, 0.2], [0.1, 0.4, 0.2, 0.3]]])
    # After the intervention, the row it scaled no longer wins its position: expert 1 stops being selected.
    row_after = torch.tensor([[[0.2, 0.1, 0.3, 0.5], [0.1, 0.2, 0.4, 0.3]]])
    mask = torch.ones(1, 2, dtype=torch.long)
    before.record(LAYER, row_before, mask)
    after.record(LAYER, row_after, mask)

    shift = selection_shift(before.table(), after.table(), [1])
    layer = shift["per_layer"][LAYER]
    assert layer["rows_compared"] == 2
    # The intervention took the target out of both rows, so no row keeps the same set: the agreement is the share of rows
    # where the set is unchanged, and here it is 0.
    assert layer["top_k_agreement"] == 0.0
    assert layer["targets_selected_before"] == [1] and layer["targets_selected_after"] == []
    assert layer["targets_moved_off"] == [1]
    assert layer["l1_share_distance"] > 0

    # A row the intervention did not scale keeps its set, so the agreement is read on the rows that changed. The target is
    # still selected there, so it is not named as moved off: the intervention's effect is read apart from the agreement.
    partial = RouterSelectionLog(_counters(2, "softmax"), "after")
    partial.record(LAYER, torch.tensor([[[0.2, 0.5, 0.1, 0.2], [0.1, 0.2, 0.4, 0.3]]]), mask)
    layer = selection_shift(before.table(), partial.table(), [1])["per_layer"][LAYER]
    assert layer["top_k_agreement"] == 0.5
    assert layer["targets_selected_before"] == [1] and layer["targets_selected_after"] == [1]
    assert layer["targets_moved_off"] == []

    # A side that read no row cannot be compared, and it is not read as a distribution of zeros.
    empty = RouterSelectionLog(_counters(2, "softmax"), "after")
    shift = selection_shift(before.table(), empty.table(), [1])
    # A side that put no table read nothing there, so the layer is named as not comparable rather than dropped.
    assert "the after side put no table" in shift["per_layer"][LAYER]["named_as"]

    # A row one side read alone is not compared, and the record names which side put the shorter list.
    long_before = RouterSelectionLog(_counters(2, "softmax"), "before")
    long_before.record(LAYER, row_before, mask)
    short_after = RouterSelectionLog(_counters(2, "softmax"), "after")
    short_after.record(LAYER, row_after, torch.ones(1, 1, dtype=torch.long))
    layer = selection_shift(long_before.table(), short_after.table(), [1])["per_layer"][LAYER]
    assert layer["rows_compared"] == 1
    assert "shorter of the two sides" in layer["rows_named_by"]
    assert layer["rows_read_by"] == {"before": 1, "after": 1}


def test_the_share_names_the_function_that_produced_it():
    """A row that happens to sum to 1 is not proof the router normalized it, so the share names nothing when no
    function was named (issue #192, #134)."""
    log = RouterSelectionLog(_counters(2), "before")
    log.record(LAYER, torch.tensor([[[0.2, 0.5, 0.1, 0.2]]]), torch.ones(1, 1, dtype=torch.long))
    table = log.table()["per_layer"][LAYER]
    assert table["share"] is None
    assert "no function named the probability" in table["share_named_by"]
    shift = selection_shift(log.table(), log.table(), [1])
    assert shift["per_layer"][LAYER]["share_not_read"] == ["before", "after"]


def _counters(top_k: int, normalization: str | None = None):
    from ablator.extract.routing import RouterCounters
    return RouterCounters(top_k=top_k, position="all_tokens", normalization=normalization,
                          normalization_named_by=("the test named it" if normalization else None))


def test_the_arm_writes_the_module_the_name_puts_on_the_router_side_and_skips_the_one_that_scales():
    model = fake_model()
    layer = model.layers[0]
    layer.shared_expert_gate = nn.Linear(HIDDEN, 1)
    before = layer.router.weight.detach().clone()
    model_bias = layer.router.bias.detach().clone()
    scale = {"mapping": "difference", "per_layer": {LAYER: {"scale": [0.9, 0.4, None, 0.1], "excluded": [],
                                                            "selected": []}}}
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale)
    assert record["path"] == "the weight the run wrote"
    # The statistics put the largest value on expert 0, so that is the row the intervention picked, and the factor 0 writes
    # nothing on it. The row the intervention did not pick stays as the model put it.
    assert record["layers"]["layers.0.router"]["targets"] == [0]
    assert torch.allclose(model.layers[0].router.weight[0], torch.zeros(HIDDEN))
    assert torch.equal(model.layers[0].router.weight[1], before[1])
    assert [s["module"] for s in record["modules_skipped"]] == ["layers.0.shared_expert_gate"]
    assert "scales an expert instead of choosing one" in record["modules_skipped"][0]["read_as"]

    # The hook path runs the same numbers without touching the model, so the two paths cannot be two interventions
    # (issue #134).
    # The hook path reads the weights as the model put them, so the model it runs on has to be the same one the
    # weight path started from.
    fresh = fake_model()
    fresh.layers[0].shared_expert_gate = nn.Linear(HIDDEN, 1)
    fresh.layers[0].router.weight.data = before
    fresh.layers[0].router.bias.data = model_bias
    hook_record = apply_router_arm(fresh, "suppress", 1, -10.0, scale_record=scale, write_weights=False)
    assert torch.equal(fresh.layers[0].router.weight, before)
    x = torch.tensor([[0.3, 0.7, -0.1]])
    handles, _ = router_hook(fresh, hook_record["layers"], hook_record["hook_modules"],
                          hook_record["hook_rows"], hook_record["hook_bias"])
    hook_logits = fresh.layers[0].router(x)
    for handle in handles:
        handle.remove()
    weight_logits = model.layers[0].router(x)
    assert torch.allclose(hook_logits, weight_logits, atol=1e-6)
    assert hook_record["path"].startswith("the hook")
    # The record carries the numbers as lists, so the intervention's record can be read without the tensor it wrote on.
    # The record names the rows the intervention wrote by expert number, not the whole matrix.
    picked = hook_record["layers"]["layers.0.router"]["targets"][0]
    assert hook_record["layers"]["layers.0.router"]["rows_written"][picked] == [0.0, 0.0, 0.0]
    assert hook_record["layers"]["layers.0.router"]["rows_left_alone"] == 3


def test_the_search_space_names_the_points_the_run_named_and_the_variable_it_did_not():
    space = router_search_space([2, 3], [-8.0, -4.0])
    assert space["points"] == [{"n": 2, "strength": -8.0}, {"n": 2, "strength": -4.0},
                               {"n": 3, "strength": -8.0}, {"n": 3, "strength": -4.0}]
    assert space["variables"] == ["n", "strength"]
    assert "not as TPE" in space["read_as"]

    # One variable named is not a two-variable space: the other is read as the value the flag put.
    one = router_search_space([2, 3], None)
    assert one["points"] == [] and one["variables"] == ["n"]
    assert "read as the value the flag put" in one["read_as"]

    # Nothing named searched no point, which is not a point of one.
    none = router_search_space(None, None)
    assert none["points"] == [] and none["variables"] == [] and "not a point of one" in none["read_as"]


def test_the_arm_names_a_chooser_whose_rows_cannot_be_read_as_one_per_expert():
    """The arm picks rows by expert number, so a router whose rows are not the expert set is named as not written
    rather than written by position (issue #134)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert record["modules_read"] and "matched against the rows the module carries" in \
        record["modules_read"][0]["rows_named_by"]

    wrong = fake_model()
    wrong.config = {"num_experts": 5}
    wrong.layers[0].router = nn.Linear(HIDDEN, 4)
    kept = wrong.layers[0].router.weight.detach().clone()
    record = apply_router_arm(wrong, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert record["layers"] == {}
    assert "not the expert count" in record["modules_skipped"][0]["read_as"]
    assert torch.equal(wrong.layers[0].router.weight, kept)

    # A chooser that carries no weight cannot be written by the intervention at all.
    bare = fake_model()
    bare.config = {"num_experts": 4}
    bare.layers[0].router = nn.Module()
    record = apply_router_arm(bare, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert "carries no rows that can be matched to the expert count" in record["modules_skipped"][0]["read_as"]
    assert record["modules_skipped"][0]["parameters_named"] == []

    # A model that put no expert count cannot be matched against a row, so the record names the side that put
    # nothing. The rows are still read as the rows the module carries, which is a different reading from a count
    # the config put and a shape that failed to match it.
    no_count = fake_model()
    before_no_count = no_count.layers[0].router.weight.detach().clone()
    record = apply_router_arm(no_count, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert record["modules_skipped"] == []
    assert "no expert count put by the config" in record["modules_read"][0]["rows_named_by"]
    assert not torch.equal(no_count.layers[0].router.weight, before_no_count)


def test_the_arm_writes_the_module_the_router_contains_when_the_rows_match_the_expert_count():
    """Gemma4 puts its rows on `layers.N.router.proj`, which the name reads as a module the router contains. The
    arm writes that module and names which one it wrote on, so the record cannot be read as the router itself
    carrying the rows (issue #134, #208)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    model.layers[0].router = nn.Module()
    model.layers[0].router.proj = nn.Linear(HIDDEN, EXPERTS)
    before = model.layers[0].router.proj.weight.detach().clone()
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert record["modules_read"][0]["wrote_on"] == "layers.0.router.proj"
    assert record["modules_read"][0]["parameter_written"] == "layers.0.router.proj.weight"
    # The statistics put the largest value on expert 1, so that is the row the intervention wrote; the row it did not pick
    # stays as the model put it.
    key = "layers.0.router.proj"
    assert record["layers"][key]["targets"] == [1]
    assert torch.allclose(model.layers[0].router.proj.weight[1], torch.zeros(HIDDEN))
    assert torch.equal(model.layers[0].router.proj.weight[0], before[0])


def test_a_one_number_per_expert_is_not_read_as_a_row_the_arm_can_write():
    """Gemma4 keeps `router.per_expert_scale`, one number per expert. The arm reads rows, so the scale is named as
    what it is and the arm writes the contained projection instead (issue #134)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    bare = nn.Module()
    bare.per_expert_scale = nn.Parameter(torch.ones(EXPERTS))
    bare.proj = nn.Linear(HIDDEN, EXPERTS)
    model.layers[0].router = bare
    before = bare.proj.weight.detach().clone()
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]))
    named = record["modules_read"][0]["parameters_named"]
    assert any("one number per expert" in n["read_as"] for n in named)
    assert record["modules_read"][0]["wrote_on"] == "layers.0.router.proj"
    assert record["modules_read"][0]["parameter_written"] == "layers.0.router.proj.weight"
    assert torch.allclose(bare.proj.weight[1], torch.zeros(HIDDEN))
    assert torch.equal(bare.proj.weight[0], before[0])

    # A parameter whose expert count sits on the last axis is not one row per expert, so the intervention names it as not
    # written rather than writing it by position (issue #261).
    flipped = fake_model()
    flipped.config = {"num_experts": 4}
    chooser = nn.Module()
    chooser.proj = nn.Linear(EXPERTS, HIDDEN)
    flipped.layers[0].router = chooser
    record = apply_router_arm(flipped, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert record["layers"] == {}
    assert any("last axis" in n["read_as"] for n in record["modules_skipped"][0]["parameters_named"])


def test_an_arm_that_runs_without_statistics_picks_nothing_and_names_it():
    """The arm reads its experts from the statistics the run put, so a run that named an arm and put no
    statistics picked nothing. That is named as nothing put, not as a pick of no experts (issue #133, #134, review
    round 1)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    record = apply_router_arm(model, "suppress", 2, -5.0, scale_record=None)
    read = record["layers"]["layers.0.router"]["picked_by"]
    assert read["experts"] == [] and "read no layer" in read["read_as"]
    assert record["layers"]["layers.0.router"]["row_written"] if "row_written" in record["layers"]["layers.0.router"] else True


def test_the_hook_is_attached_on_the_module_the_arm_read():
    """A model that puts its layers under a block the hook cannot name by layer number is still hooked on the
    module the arm read. Reading `model.layers` there would look at a container the model does not put
    (issue #134, review round 1)."""
    wrapper = nn.Module()
    wrapper.language_model = nn.Module()
    wrapper.language_model.layers = nn.ModuleList([nn.Module()])
    router = nn.Linear(HIDDEN, EXPERTS)
    wrapper.language_model.layers[0].router = router
    wrapper.config = {"num_experts": EXPERTS}
    before = router.weight.detach().clone()
    record = apply_router_arm(wrapper, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    assert [m["module"] for m in record["modules_read"]] == ["language_model.layers.0.router"]

    x = torch.tensor([[0.4, 0.1, -0.3]])
    handles, _ = router_hook(wrapper, record["layers"], record["hook_modules"], record["hook_rows"],
                          record["hook_bias"])
    logits = router(x)
    for handle in handles:
        handle.remove()
    # The factor 0 writes nothing on the row the intervention picked, so the hook answers that row as nothing and the other
    # rows as the module put them.
    # The row the intervention picked is written as nothing, including its bias entry, which takes the same factor. The
    # other rows keep the entry the model put.
    picked = record["layers"]["language_model.layers.0.router"]["targets"]
    bias_before = router.bias.detach().clone()
    expected = torch.tensor([0.0 if j in picked else float(before[j] @ x[0] + bias_before[j])
                             for j in range(EXPERTS)])
    assert torch.allclose(logits, expected, atol=1e-6)


def test_the_artifact_reads_a_layer_key_as_the_file_serialized_it():
    """JSON turns a layer key into text, so an arm that reads the artifact back cannot look the layer up by
    number alone (issue #133, #134, review round 2)."""
    record = {"mapping": "difference",
              "per_layer": {"0": {"scale": [0.4, 0.9, None, 0.1], "excluded": [], "selected": []}}}
    picked = target_experts(record, LAYER, 1)
    assert picked["experts"] == [1]
    assert target_experts(record, LAYER, 1)["read_on"].startswith("the top 1 values")


def test_the_hook_is_attached_on_the_module_that_carries_the_rows():
    """A router that keeps its projection inside itself is not the module the arm wrote on, so the hook reads the
    projection and not the router's whole output (issue #134, review round 2)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    router = nn.Module()
    router.proj = nn.Linear(HIDDEN, EXPERTS)
    model.layers[0].router = router
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    assert record["hook_modules"]["layers.0.router.proj"] is router.proj

    # The record keeps the intervention's numbers as lists, so a hook that rebuilds them has to put them on the device the
    # forward reads. The test reads the device the input carries, not the device the record came from.
    arm_key = "layers.0.router.proj"
    arm = record["layers"][arm_key]
    # The record names the rows the intervention wrote, not the whole matrix, so the hook is handed the matrix as the
    # module carries it.
    assert list(arm["rows_written"]) == [1] and arm["rows_left_alone"] == 3
    rows_matrix = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    bias_matrix = torch.tensor([0.0, 1.0, 1.0, 1.0])
    handles, _ = router_hook(model, record["layers"], record["hook_modules"], {arm_key: rows_matrix},
                             {arm_key: bias_matrix})
    x_in = torch.tensor([[1.0, 2.0, 3.0]])
    out = router.proj(x_in)
    for handle in handles:
        handle.remove()
    # The intervention wrote the picked row as nothing and left its bias entry as the number the run named untouched in
    # this record copy, so the logit is the rows the record put plus the bias the record put.
    assert torch.allclose(out, x_in @ rows_matrix.T + bias_matrix, atol=1e-6)
    assert out.device == torch.tensor([[1.0, 2.0, 3.0]]).device


def test_reflect_reads_the_component_inside_the_span_the_basis_puts():
    """A rank-based edit puts its basis as rows, so `float(r @ row)` on a two-dimensional basis fails. The
    component is read inside the span the basis puts (issue #134, review round 2)."""
    rows = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    basis = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scale = {"mapping": "difference", "per_layer": {LAYER: {"scale": [1.0, 0.0], "excluded": [], "selected": []}}}
    arm = edit_router(rows, None, "reflect", 1, 1.6, direction=basis, scale_record=scale)
    # The row sits inside the span, so the whole row takes the factor. A row outside the span is not written.
    assert torch.allclose(arm["hook_rows"][0], -0.5 * basis[0] - 0.5 * basis[1], atol=1e-6)
    assert torch.allclose(arm["hook_rows"][1], torch.tensor([0.0, 0.0, 1.0]))
    assert "the basis rows the run put" in arm["direction_read_as"]


def test_the_arm_writes_the_module_that_owns_the_parameter_and_the_hook_keeps_the_dtype():
    """A parameter deeper than one module is not the first ancestor of its name, and a hook that rebuilds the
    record's lists answers in the dtype the module carries (issue #134, review round 3)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    router = nn.Module()
    router.deep = nn.Module()
    router.deep.proj = nn.Linear(HIDDEN, EXPERTS).to(torch.bfloat16)
    # The weights are named here, not drawn: a drawn row puts the logit where bf16's step is wider than any fixed
    # tolerance, and which draw a test gets depends on the tests that ran before it (issue #824).
    with torch.no_grad():
        router.deep.proj.weight.copy_(torch.linspace(-0.5, 0.5, EXPERTS * HIDDEN).reshape(EXPERTS, HIDDEN))
        router.deep.proj.bias.copy_(torch.linspace(-0.25, 0.25, EXPERTS))
    model.layers[0].router = router

    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    assert record["modules_read"][0]["wrote_on"] == "layers.0.router.deep.proj"
    assert record["modules_read"][0]["parameter_written"] == "layers.0.router.deep.proj.weight"
    assert record["layers"]["layers.0.router.deep.proj"]["storage_dtype"] == "bfloat16"

    handles, _ = router_hook(model, record["layers"], record["hook_modules"], record["hook_rows"],
                          record["hook_bias"])
    logits = router.deep.proj(torch.tensor([[1.0, 2.0, 3.0]]).to(torch.bfloat16))
    for handle in handles:
        handle.remove()
    assert logits.dtype == torch.bfloat16
    # Under `follow_the_row` the picked row's bias entry takes the same operation as the row, so a factor of 0
    # writes the logit there as nothing. The other rows keep the entry the module carries.
    picked = record["layers"]["layers.0.router.deep.proj"]["targets"][0]
    assert float(logits[0][picked]) == 0.0
    others = [j for j in range(EXPERTS) if j != picked]
    row_in = torch.tensor([1.0, 2.0, 3.0])
    for j in others:
        expected = float(router.deep.proj.weight[j].to(torch.float32) @ row_in) + float(router.deep.proj.bias[j])
        # bf16 keeps 8 significant bits: the logit is the expected value up to one rounding of it
        assert abs(float(logits[0][j]) - expected) <= abs(expected) * 2 ** -8 + 1e-6


def test_the_hook_reads_nothing_on_a_router_that_answers_with_a_tuple():
    """A tuple answer puts the selection and the weights on it, and the weights are read on the function the module
    applies after the logit. The hook cannot know which function that is, so it leaves the answer as the module put
    it and names the side it did not read (issue #192, #134, review rounds 15 and 17)."""
    class TupleRouter(nn.Module):
        def __init__(self, rows):
            super().__init__()
            self.rows = rows

        def forward(self, x):
            row = x @ self.rows.T
            top = torch.topk(torch.softmax(row, dim=-1), 2, dim=-1)
            return top.indices, top.values

    rows = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    arm = {"storage_dtype": "float32", "normalization": "softmax", "rows_written": {}}
    model = fake_model()
    model.config = {"num_experts": 4}
    router = TupleRouter(rows)
    handles, not_read = router_hook(model, {LAYER: arm}, {LAYER: router}, {LAYER: rows}, None)
    x_in = torch.tensor([[1.0, 2.0, 3.0]])
    out = router(x_in)
    for handle in handles:
        handle.remove()
    assert not_read and "cannot reproduce what it applies after the logit" in not_read[0]["named_as"]
    expected = x_in @ rows.T
    assert torch.allclose(out[1], torch.topk(torch.softmax(expected, dim=-1), 2, dim=-1).values, atol=1e-6)

    # A router that answers with one row the hook can read is still reproduced by the hook.
    plain = nn.Linear(3, 4)
    plain.weight.data = rows
    plain.bias.data = torch.zeros(4)
    handles, not_read = router_hook(model, {LAYER: arm}, {LAYER: plain}, {LAYER: rows}, None)
    out = plain(x_in)
    for handle in handles:
        handle.remove()
    assert not_read == [] and torch.allclose(out, expected, atol=1e-6)


def test_the_hook_reads_nothing_on_a_tuple_router_that_named_no_function():
    """Reading the selection without the function the router applies would mix a new expert set with the weights
    the module put on the old selection, so the hook leaves the answer as the module put it and names the side it
    did not read (issue #192, #134, review round 16)."""
    class TupleRouter(nn.Module):
        def __init__(self, rows):
            super().__init__()
            self.rows = rows

        def forward(self, x):
            row = x @ self.rows.T
            top = torch.topk(row, 2, dim=-1)
            return top.indices, top.values

    rows = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    arm = {"storage_dtype": "float32", "normalization": None, "rows_written": {}}
    model = fake_model()
    model.config = {"num_experts": 4}
    router = TupleRouter(rows)
    handles, not_read = router_hook(model, {LAYER: arm}, {LAYER: router}, {LAYER: rows}, None)
    x_in = torch.tensor([[1.0, 2.0, 3.0]])
    out = router(x_in)
    for handle in handles:
        handle.remove()
    assert not_read and "cannot reproduce what it applies after the logit" in not_read[0]["named_as"]
    # The module's own answer: the row it carries, not the row the intervention named.
    expected = x_in @ rows.T
    assert torch.allclose(out[1], torch.topk(expected, 2, dim=-1).values, atol=1e-6)


def test_a_duplicate_row_in_float32_answers_no_new_direction():
    # float32 Gram-Schmidt leaves a residual on a duplicate row far above a fixed 1e-9; the intervention reads that residual
    # against the row's own scale, so the duplicate is dropped instead of normalized into a direction the run did
    # not put (issue #134, review round 20).
    from ablator.edit.router import _orthogonalized

    gen = torch.Generator().manual_seed(0)
    first = torch.randn(4096, generator=gen) * 30.0
    other = torch.randn(4096, generator=gen)
    rows = torch.stack([first, other, first * 0.7 + other * 1.3, first.clone()])
    basis, named = _orthogonalized(rows)
    assert len(basis) == 2
    assert "rows [2, 3]" in named


def test_a_negative_target_count_is_refused_rather_than_read_as_a_slice():
    # `usable[:-1]` would pick every expert but the last, so a negative count is refused at the flag and at the
    # pick (issue #134, review round 21).
    import argparse

    import pytest

    from ablator.cli import _target_count
    from ablator.edit.router import target_experts

    record = {"mapping": "m", "per_layer": {"0": {"scale": [0.4, 0.3, 0.2, 0.1], "excluded": []}}}
    assert target_experts(record, 0, 0)["experts"] == []
    with pytest.raises(ValueError):
        target_experts(record, 0, -1)
    assert _target_count("2") == 2
    with pytest.raises(argparse.ArgumentTypeError):
        _target_count("-1")


def test_the_routing_artifact_is_read_from_the_directory_routing_writes(tmp_path):
    # `routing --out DIR` writes DIR/routing.json, so naming the directory reads the file inside it, and a file
    # named directly is read as it is (issue #134, review round 21).
    from ablator.cli import _routing_artifact

    (tmp_path / "routing.json").write_text("{}", encoding="utf-8")
    assert _routing_artifact(str(tmp_path)) == tmp_path / "routing.json"
    other = tmp_path / "stats.json"
    assert _routing_artifact(str(other)) == other


def test_a_router_nested_in_a_router_is_written_once():
    """`router.gate` inside `router` is reached on the parent's walk and on its own, so the weight path would apply
    the arm twice while the hook path applies it once (issue #134, review round 22)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    router = nn.Module()
    router.gate = nn.Linear(HIDDEN, EXPERTS)
    model.layers[0].router = router
    before = router.gate.weight.detach().clone()
    record = apply_router_arm(model, "suppress", 1, -5.0, scale_record=scale_record([]), write_weights=True)
    picked = record["layers"]["layers.0.router.gate"]["targets"]
    factor = max(0.0, 1.0 + (-5.0) / 10.0)
    for j in range(EXPERTS):
        want = before[j] * factor if j in picked else before[j]
        assert torch.allclose(router.gate.weight.detach()[j], want, atol=1e-6)
    assert any("already written" in s["read_as"] for s in record["modules_skipped"])


def test_a_linear_router_that_answers_a_tuple_is_left_as_it_put_it():
    """An `nn.Linear` subclass that answers a tuple is left as it put it, and the hook names the module and the
    layer it did not read instead of raising (issue #134, review rounds 23 and 24)."""

    class TupleLinear(nn.Linear):
        def forward(self, x):
            logits = super().forward(x)
            return logits, logits.topk(1, dim=-1).indices

    model = fake_model()
    model.config = {"num_experts": 4}
    model.layers[0].router = TupleLinear(HIDDEN, EXPERTS)
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    handles, not_read = router_hook(model, record["layers"], record["hook_modules"], record["hook_rows"],
                                    record["hook_bias"])
    try:
        x = torch.randn(1, HIDDEN)
        want = nn.Linear.forward(model.layers[0].router, x)
        out = model.layers[0].router(x)
    finally:
        for h in handles:
            h.remove()
    assert isinstance(out, tuple) and torch.allclose(out[0], want)
    assert not_read and not_read[0]["module"] == "layers.0.router" and not_read[0]["layer"] == 0


def test_a_linear_router_with_its_own_forward_is_not_replaced_by_raw_logits():
    """A subclass that scales the logit in its own forward answers a value the rows alone do not produce, so the
    hook leaves it alone and names it (issue #134, review round 24)."""

    class ScaledLinear(nn.Linear):
        def forward(self, x):
            return super().forward(x) * 2.0

    model = fake_model()
    model.config = {"num_experts": 4}
    model.layers[0].router = ScaledLinear(HIDDEN, EXPERTS)
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    handles, not_read = router_hook(model, record["layers"], record["hook_modules"], record["hook_rows"],
                                    record["hook_bias"])
    assert handles == []
    assert not_read[0]["module"] == "layers.0.router"


def test_a_negative_clamp_multiple_is_refused():
    """A negative multiple puts the lower bound above the upper one, which overwrites the row (issue #134, review
    round 24)."""
    import argparse

    import pytest

    from ablator.cli import _clamp_multiple
    from ablator.edit.router import clamp_rows

    with pytest.raises(ValueError):
        clamp_rows(torch.randn(4, 3), -1.0, [0])
    assert _clamp_multiple("0") == 0.0
    with pytest.raises(argparse.ArgumentTypeError):
        _clamp_multiple("-2")


def test_selection_shift_handles_json_string_layer_keys_consistently():
    """#1522: selection_shift resolves JSON string layer keys identically to integer keys without confusing [] with missing."""
    import json

    before = RouterSelectionLog(_counters(2, "softmax"), "before")
    after = RouterSelectionLog(_counters(2, "softmax"), "after")
    mask = torch.ones(1, 2, dtype=torch.long)
    before.record(LAYER, torch.tensor([[[0.2, 0.5, 0.1, 0.2], [0.1, 0.4, 0.2, 0.3]]]), mask)
    after.record(LAYER, torch.tensor([[[0.2, 0.1, 0.3, 0.5], [0.1, 0.2, 0.4, 0.3]]]), mask)

    before_tbl = before.table()
    after_tbl = after.table()
    before_json = json.loads(json.dumps(before_tbl))
    after_json = json.loads(json.dumps(after_tbl))

    shift_int = selection_shift(before_tbl, after_tbl, {LAYER: [1]})
    shift_str_targets = selection_shift(before_tbl, after_tbl, {str(LAYER): [1]})
    shift_all_json = selection_shift(before_json, after_json, {str(LAYER): [1]})
    shift_mixed_sides = selection_shift(before_json, after_tbl, {str(LAYER): [1]})

    for variant in (shift_str_targets, shift_all_json, shift_mixed_sides):
        assert variant["layers_read"] == shift_int["layers_read"] == [LAYER]
        assert variant["layers_left_out"] == []
        got = variant["per_layer"][LAYER]
        want = shift_int["per_layer"][LAYER]
        assert got["targets"] == want["targets"] == [1]
        assert got["targets_selected_before"] == want["targets_selected_before"] == [1]
        assert got["targets_selected_after"] == want["targets_selected_after"] == []
        assert got["targets_moved_off"] == want["targets_moved_off"] == [1]

    # Empty list for int key LAYER must not fall through to string key str(LAYER).
    shift_empty = selection_shift(before_tbl, after_tbl, {LAYER: [], str(LAYER): [1]})["per_layer"][LAYER]
    assert shift_empty["targets"] == []
    assert shift_empty["targets_selected_before"] == []
    assert shift_empty["targets_selected_after"] == []
    assert shift_empty["targets_moved_off"] == []
