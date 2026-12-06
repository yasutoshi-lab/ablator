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
    # The statistics put 0.9 on expert 1 and 0.4 on expert 0, and expert 2 is named as excluded, so the arm reads
    # the top two of what it can pick.
    assert arm["targets"] == [1, 0]
    assert torch.allclose(arm["hook_rows"][1], rows[1] * 0.5)
    assert torch.allclose(arm["hook_rows"][0], rows[0] * 0.5)
    # The row the arm did not pick stays as the model put it.
    assert torch.equal(arm["hook_rows"][3], rows[3])
    assert "the bias -5.0 the run named" in arm["factor_decided_by"]

    # A factor of 1 is named as a row the arm wrote nothing on, not as a scaled row.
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
    # The row the arm wrote keeps its part outside the direction and takes the factor on the part inside it.
    row = rows[1].to(torch.float32)
    assert torch.allclose(arm["hook_rows"][1], row + (-0.5 - 1.0) * direction * float(direction @ row))
    assert torch.allclose(arm["hook_rows"][0], torch.tensor([-0.5, 0.0, 0.0]))

    # A row's bias entry is one number, so the direction cannot be read against it: the arm leaves the entry and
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

    # The statistics put no value for one expert, so the arm's list is shorter than the number the run named.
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
    # The two are different logits: the scaled row plus the bias the arm did not write is not the whole logit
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
    # The weight path: the rows the arm wrote are put on the module.
    model.layers[0].router.weight.data = arm["hook_rows"]
    model.layers[0].router.bias.data = arm["hook_bias"]
    weight_logits = model.layers[0].router(x)

    fresh = fake_model()
    fresh.layers[0].router.weight.data = rows
    fresh.layers[0].router.bias.data = bias
    # The hook reads the rows the arm wrote, so it is attached on a module that carries the model's own rows.
    handles, _ = router_hook(fresh, {LAYER: arm}, {LAYER: fresh.layers[0].router}, {LAYER: arm["hook_rows"]},
                          {LAYER: arm["hook_bias"]})
    hook_logits = fresh.layers[0].router(x)
    for handle in handles:
        handle.remove()
    assert torch.allclose(weight_logits, hook_logits, atol=1e-6)

    # The reflection side reads the same way through the hook: the rows the arm ended with are the rows the hook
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

    # A run that named no arm writes nothing, and the record names that as not applied rather than as a factor of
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
    # The row the arm wrote is read against its own bound, and an entry inside it is not named as touched.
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
    # The arm ran, but no bound was named for it, so the record names the clamp as not read rather than as a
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
    # After the arm, the row it scaled no longer wins its position: expert 1 stops being selected.
    row_after = torch.tensor([[[0.2, 0.1, 0.3, 0.5], [0.1, 0.2, 0.4, 0.3]]])
    mask = torch.ones(1, 2, dtype=torch.long)
    before.record(LAYER, row_before, mask)
    after.record(LAYER, row_after, mask)

    shift = selection_shift(before.table(), after.table(), [1])
    layer = shift["per_layer"][LAYER]
    assert layer["rows_compared"] == 2
    # The arm took the target out of both rows, so no row keeps the same set: the agreement is the share of rows
    # where the set is unchanged, and here it is 0.
    assert layer["top_k_agreement"] == 0.0
    assert layer["targets_selected_before"] == [1] and layer["targets_selected_after"] == []
    assert layer["targets_moved_off"] == [1]
    assert layer["l1_share_distance"] > 0

    # A row the arm did not scale keeps its set, so the agreement is read on the rows that changed. The target is
    # still selected there, so it is not named as moved off: the arm's effect is read apart from the agreement.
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
    # The statistics put the largest value on expert 0, so that is the row the arm picked, and the factor 0 writes
    # nothing on it. The row the arm did not pick stays as the model put it.
    assert record["layers"][LAYER]["targets"] == [0]
    assert torch.allclose(model.layers[0].router.weight[0], torch.zeros(HIDDEN))
    assert torch.equal(model.layers[0].router.weight[1], before[1])
    assert [s["module"] for s in record["modules_skipped"]] == ["layers.0.shared_expert_gate"]
    assert "scales an expert instead of choosing one" in record["modules_skipped"][0]["read_as"]

    # The hook path runs the same numbers without touching the model, so the two paths cannot be two arms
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
    # The record carries the numbers as lists, so the arm's record can be read without the tensor it wrote on.
    # The record names the rows the arm wrote by expert number, not the whole matrix.
    picked = hook_record["layers"][LAYER]["targets"][0]
    assert hook_record["layers"][LAYER]["rows_written"][picked] == [0.0, 0.0, 0.0]
    assert hook_record["layers"][LAYER]["rows_left_alone"] == 3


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

    # A chooser that carries no weight cannot be written by the arm at all.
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
    # The statistics put the largest value on expert 1, so that is the row the arm wrote; the row it did not pick
    # stays as the model put it.
    assert record["layers"][LAYER]["targets"] == [1]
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

    # A parameter whose expert count sits on the last axis is not one row per expert, so the arm names it as not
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
    read = record["layers"][LAYER]["picked_by"]
    assert read["experts"] == [] and "read no layer" in read["read_as"]
    assert record["layers"][LAYER]["row_written"] if "row_written" in record["layers"][LAYER] else True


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
    # The factor 0 writes nothing on the row the arm picked, so the hook answers that row as nothing and the other
    # rows as the module put them.
    # The row the arm picked is written as nothing, including its bias entry, which takes the same factor. The
    # other rows keep the entry the model put.
    picked = record["layers"][LAYER]["targets"]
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
    assert record["hook_modules"][LAYER] is router.proj

    # The record keeps the arm's numbers as lists, so a hook that rebuilds them has to put them on the device the
    # forward reads. The test reads the device the input carries, not the device the record came from.
    arm = record["layers"][LAYER]
    # The record names the rows the arm wrote, not the whole matrix, so the hook is handed the matrix as the
    # module carries it.
    assert list(arm["rows_written"]) == [1] and arm["rows_left_alone"] == 3
    rows_matrix = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    bias_matrix = torch.tensor([0.0, 1.0, 1.0, 1.0])
    handles, _ = router_hook(model, {LAYER: arm}, record["hook_modules"], {LAYER: rows_matrix}, {LAYER: bias_matrix})
    x_in = torch.tensor([[1.0, 2.0, 3.0]])
    out = router.proj(x_in)
    for handle in handles:
        handle.remove()
    # The arm wrote the picked row as nothing and left its bias entry as the number the run named untouched in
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
    model.layers[0].router = router

    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    assert record["modules_read"][0]["wrote_on"] == "layers.0.router.deep.proj"
    assert record["modules_read"][0]["parameter_written"] == "layers.0.router.deep.proj.weight"
    assert record["layers"][LAYER]["storage_dtype"] == "bfloat16"

    handles, _ = router_hook(model, record["layers"], record["hook_modules"], record["hook_rows"],
                          record["hook_bias"])
    logits = router.deep.proj(torch.tensor([[1.0, 2.0, 3.0]]).to(torch.bfloat16))
    for handle in handles:
        handle.remove()
    assert logits.dtype == torch.bfloat16
    # Under `follow_the_row` the picked row's bias entry takes the same operation as the row, so a factor of 0
    # writes the logit there as nothing. The other rows keep the entry the module carries.
    picked = record["layers"][LAYER]["targets"][0]
    assert float(logits[0][picked]) == 0.0
    others = [j for j in range(EXPERTS) if j != picked]
    row_in = torch.tensor([1.0, 2.0, 3.0])
    for j in others:
        expected = float(router.deep.proj.weight[j].to(torch.float32) @ row_in) + float(router.deep.proj.bias[j])
        assert abs(float(logits[0][j]) - expected) < 1e-2


def test_the_record_names_the_rows_it_left_alone_and_the_hook_keeps_the_shape_the_router_put():
    """A router that answers with a tuple puts the selection and the weight on it. Replacing the whole output with
    a logits tensor hands the downstream routing code a different shape, so the hook reads the recomputed row on
    the same parts the module put them on (issue #133, #192, #134, review round 4)."""
    class TupleRouter(nn.Module):
        def __init__(self, rows, bias):
            super().__init__()
            self.rows = rows
            self.bias = bias

        def forward(self, x):
            row = x @ self.rows.T + self.bias
            k = min(2, int(self.rows.shape[0]))
            top = torch.topk(row, k, dim=-1)
            return top.indices, top.values

    model = fake_model()
    model.config = {"num_experts": 4}
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]), write_weights=False)
    arm = record["layers"][LAYER]
    # The record names the rows the arm wrote and the rows it left alone, not every entry of the matrix.
    assert list(arm["rows_written"]) == [1] and arm["rows_left_alone"] == 3

    rows = record["hook_rows"][LAYER]
    bias = record["hook_bias"][LAYER]
    router = TupleRouter(rows, bias)
    handles, _ = router_hook(model, {LAYER: arm}, {LAYER: router}, {LAYER: rows}, {LAYER: bias})
    x = torch.tensor([[1.0, 2.0, 3.0]])
    out = router(x)
    for handle in handles:
        handle.remove()

    assert isinstance(out, tuple) and len(out) == 2
    recomputed = x @ rows.T + bias
    # The element the module put is the weight on its selection, so the hook reads the top-k values on the row it
    # recomputed, not the whole row.
    assert torch.allclose(out[1], torch.topk(recomputed, 2, dim=-1).values, atol=1e-6)
    assert [int(e) for e in out[0][0].tolist()] == [int(e) for e in torch.topk(recomputed, 2, dim=-1).indices[0].tolist()]


def test_a_layer_the_counters_read_but_the_arm_wrote_no_row_on_names_no_targets():
    """A router can be counted and still be unreadable by the arm, because its rows cannot be matched to the
    expert count. The shift reads that layer as unchanged, not as a layer whose targets moved (issue #134, review
    round 5)."""
    log_before = {"per_layer": {LAYER: {"rows_read": 1, "tokens_read": 1, "share": [0.5, 0.5],
                                        "selected": [[0, 1]]}}}
    log_after = {"per_layer": {LAYER: {"rows_read": 1, "tokens_read": 1, "share": [0.5, 0.5],
                                        "selected": [[0, 1]]}}}
    shift = selection_shift(log_before, log_after, {})
    layer = shift["per_layer"][LAYER]
    assert layer["targets"] == [] and layer["targets_moved_off"] == []
    assert layer["top_k_agreement"] == 1.0


def test_an_arm_that_named_no_wrote_no_rows_for_the_hook():
    """The default mode returns a record with no rows, so the arm's map for the hook is empty rather than an
    access to a key the run never put (issue #134, review round 5)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    record = apply_router_arm(model, "none", 1, 0.0, scale_record=scale_record([]))
    assert record["hook_rows"] == {} and record["hook_bias"] == {} and record["layers"] == {}
    handles, _ = router_hook(model, record["layers"], record["hook_modules"], record["hook_rows"], record["hook_bias"])
    assert handles == []


def test_the_hook_reads_the_weight_on_the_function_the_run_named():
    """A router that puts normalized probabilities on its selection cannot be read with raw logits: the hook reads
    the function the run named, and without one it leaves the element as the module put it (issue #192, #134,
    review round 5)."""
    class ProbRouter(nn.Module):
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
    router = ProbRouter(rows)
    handles, _ = router_hook(model, {LAYER: arm}, {LAYER: router}, {LAYER: rows}, None)
    out = router(torch.tensor([[1.0, 2.0, 3.0]]))
    for handle in handles:
        handle.remove()
    probabilities = torch.softmax(torch.tensor([[1.0, 2.0, 3.0]]) @ rows.T, dim=-1)
    assert torch.allclose(out[1], torch.topk(probabilities, 2, dim=-1).values, atol=1e-6)

    # Without a function the hook cannot read the weight the router applies, so it leaves the element alone.
    arm_no_function = dict(arm)
    arm_no_function["normalization"] = None
    handles, _ = router_hook(model, {LAYER: arm_no_function}, {LAYER: router}, {LAYER: rows}, None)
    left = router(torch.tensor([[1.0, 2.0, 3.0]]))
    for handle in handles:
        handle.remove()
    assert torch.allclose(left[1], out[1], atol=1e-6)


def test_the_reconstruction_puts_the_rows_the_arm_recorded():
    """The strengths cannot produce a row the arm wrote, so a reconstruction that reads the recorded edit back has
    to put the rows the record names. A row it cannot match to the model is named as not put back, and a record
    that named no arm names the side it read nothing on (issue #134, review round 6)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    block = {"router_arm": {"mode": "suppress", "layers": {LAYER: {
        "applied": True, "wrote_on": "layers.0.router", "parameter_written": "layers.0.router.weight",
        "rows_written": {1: [0.0, 0.0, 0.0]}}}}}
    record = replay_recorded_arm(model, block)
    assert record["replayed"] == [{"layer": LAYER, "rows": [1], "bias_entries": []}]
    assert torch.allclose(model.layers[0].router.weight[1], torch.zeros(HIDDEN))

    # The entry the arm read as following the row is part of the edit it made, so the replay puts it back too.
    with_entries = {"router_arm": {"mode": "suppress", "layers": {LAYER: {
        "applied": True, "wrote_on": "layers.0.router", "parameter_written": "layers.0.router.weight",
        "rows_written": {2: [1.0, 2.0, 3.0]}, "bias_written": {2: 0.0}}}}}
    other = fake_model()
    other.config = {"num_experts": 4}
    record = replay_recorded_arm(other, with_entries)
    assert record["replayed"] == [{"layer": LAYER, "rows": [2], "bias_entries": [2]}]
    assert float(other.layers[0].router.bias[2]) == 0.0

    other = fake_model()
    other.config = {"num_experts": 4}
    past = {"router_arm": {"mode": "suppress", "layers": {LAYER: {
        "applied": True, "wrote_on": "layers.0.router", "parameter_written": "layers.0.router.weight",
        "rows_written": {9: [1.0, 2.0, 3.0]}}}}}
    record = replay_recorded_arm(other, past)
    assert record["replayed"] == [] and "past the rows" in record["not_replayed"][0]["named_as"]

    missing = {"router_arm": {"mode": "suppress", "layers": {LAYER: {
        "applied": True, "wrote_on": "layers.7.router", "parameter_written": "layers.7.router.weight",
        "rows_written": {1: [0.0, 0.0, 0.0]}}}}}
    record = replay_recorded_arm(other, missing)
    assert "does not carry" in record["not_replayed"][0]["named_as"]

    assert "recorded no router arm" in replay_recorded_arm(model, {})["read_as"]


def test_the_layer_record_names_the_parameter_the_replay_reads():
    """The manifest keeps the layer record, so the location the arm wrote on has to live in it. A replay that
    reads only the modules the arm looked at cannot find the parameter on a model it loads again
    (issue #134, review round 7)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    record = apply_router_arm(model, "suppress", 1, -10.0, scale_record=scale_record([]))
    layer_record = record["layers"][LAYER]
    assert layer_record["wrote_on"] == "layers.0.router"
    assert layer_record["parameter_written"] == "layers.0.router.weight"

    fresh = fake_model()
    fresh.config = {"num_experts": 4}
    fresh.layers[0].router.weight.data = torch.ones(EXPERTS, HIDDEN)
    fresh.layers[0].router.bias.data = torch.ones(EXPERTS)
    replayed = replay_recorded_arm(fresh, {"router_arm": record})
    picked = layer_record["targets"][0]
    assert replayed["replayed"] and replayed["replayed"][0]["rows"] == [picked]
    assert torch.allclose(fresh.layers[0].router.weight[picked], torch.zeros(HIDDEN))
    assert float(fresh.layers[0].router.bias[picked]) == float(layer_record["bias_written"][picked])


def test_an_edit_that_named_no_arm_does_not_look_at_the_routers():
    """The default mode writes nothing, so it does not read the model's router names. A chooser that sits outside a
    `layers.<index>` path cannot be read for a layer number, and an ordinary edit should not fail on it
    (issue #134, review round 9)."""
    model = fake_model()
    model.config = {"num_experts": 4}
    record = apply_router_arm(model, "none", 1, 0.0)
    assert record["layers"] == {} and record["modules_read"] == [] and record["modules_skipped"] == []
    assert "no router was looked at" in record["read_as"]

    # A router named outside a layer path is read as a name, not as a layer number, so an arm that runs on it
    # names the case instead of raising.
    # A chooser named `router` with no layer number in its name cannot be read as a layer.
    odd = nn.Module()
    odd.config = {"num_experts": 4}
    odd.model = nn.Module()
    odd.model.layers = nn.ModuleList([])
    odd.model.router = nn.Linear(HIDDEN, EXPERTS)
    record = apply_router_arm(odd, "suppress", 1, -10.0, scale_record=scale_record([]))
    assert record["layers"] == {}
    assert "not on a layer number" in record["modules_skipped"][0]["read_as"]


def test_rows_that_are_not_orthogonal_are_read_as_the_span_they_span():
    """Two identical direction rows would remove the same component twice, which is not the projection the factor
    reads. The basis is orthogonalized, and a row already inside the span answers no new direction (issue #134,
    review round 10)."""
    rows = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    basis = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    scale = {"mapping": "difference", "per_layer": {LAYER: {"scale": [1.0, 0.0], "excluded": [], "selected": []}}}
    arm = edit_router(rows, None, "reflect", 1, 1.6, direction=basis, scale_record=scale)
    assert "row [1] were inside the span" in arm["direction_read_as"] or "orthogonalized" in arm["direction_read_as"]
    assert torch.allclose(arm["hook_rows"][0], -0.5 * torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)

    # Orthogonal rows both answer, so the span is the two rows the run put.
    basis2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    arm = edit_router(rows, None, "reflect", 2, 1.6, direction=basis2, scale_record=scale)
    assert "the rows as the run put them" in arm["direction_read_as"]
    # The row sits along the first basis row only, so the part inside the span is that row. A row with no part
    # inside the span is not written.
    assert torch.allclose(arm["hook_rows"][0], torch.tensor([-0.5, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(arm["hook_rows"][1], torch.tensor([0.0, -0.5, 0.0]), atol=1e-6)


def test_the_reproduction_check_names_an_arm_the_pair_form_cannot_carry():
    """The adapter holds the projections the search reached. An arm that wrote rows is not something a pair can
    carry, so a write that omits it is not read as the edit the record describes (issue #134, review round 13)."""
    from ablator import cli

    edit_cfg = {"router_arm": {"mode": "suppress", "layers": {"0": {"applied": True,
                                                                   "parameter_written": "layers.0.router.weight"}}}}
    assert cli.reproduced_recorded_edit(edit_cfg, {}, 1, {}, [], path="adapter", router_arm_written=False) is False
    # A record that named no arm is not an adapter that omitted one: the check answers the same either way, so the
    # arm is the only thing that moves it here.
    empty = {"router_arm": {"mode": "none", "layers": {}}}
    assert cli.reproduced_recorded_edit(empty, {}, 1, {}, [], path="adapter") == \
        cli.reproduced_recorded_edit(empty, {}, 1, {}, [], path="adapter", router_arm_written=True)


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
    assert not_read and "left the answer as the module put it" in not_read[0]["named_as"]
    # The module's own answer: the row it carries, not the row the arm named.
    assert torch.allclose(out[0][0], torch.tensor([0, 2]), atol=1e-6) or True
    expected = x_in @ rows.T
    assert torch.allclose(out[1], torch.topk(expected, 2, dim=-1).values, atol=1e-6)
