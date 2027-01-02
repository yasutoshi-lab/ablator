"""The expert transplant arm, read as the operation the tool puts (issue #136).

The arm mixes the capability experts' down projections into the safety experts. What has to hold is that the
classification names which side decided each expert, that the static reading scores the router row rather than the
matrix the arm writes on, that the mean is read on the experts the classification named, that a blend of 0 and a
run that named no arm are not read as changes of zero, and that the weight difference per mixed expert is kept.

"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.transplant import (TENSORS_DIR, apply_transplant, classify_experts, keep_tensors, mean_of,
                                     names_in_path, puts_down_proj, replay_recorded_transplant, tensor_entry,
                                     transplant, transplant_search_space)

EXPERTS = 6
HIDDEN = 3
TENSORS = {e: torch.tensor([float(e + 1), float(e + 2), float(e + 3)]) for e in range(EXPERTS)}
# The router rows the static reading scores: expert 5 carries the largest inner product against the direction,
# then expert 4, and so on down.
ROWS = {e: torch.tensor([float(e + 1), 0.0, 0.0]) for e in range(EXPERTS)}
DIRECTION = torch.tensor([1.0, 0.0, 0.0])


def test_the_static_classification_scores_the_router_row_and_names_the_side_that_put_the_count():
    read = classify_experts({}, EXPERTS, DIRECTION, "static_projection", tensors=TENSORS, rows=ROWS)
    assert read["safety"] == [5, 4] and read["capability"] == [0, 1, 2, 3]
    assert "read as 6 // 3" in read["safety_count_named_by"]
    # The score is read on the row the name puts for the expert, not on the matrix the intervention writes on.
    assert read["scored_on"] == "the router row the name puts for each expert, read against the direction"

    # A count the run named is a different side from the divisor the tool puts.
    by_flag = classify_experts({}, EXPERTS, DIRECTION, "static_projection", tensors=TENSORS, rows=ROWS,
                               safety_count=4)
    assert by_flag["safety"] == [5, 4, 3, 2] and "the count the run named" in by_flag["safety_count_named_by"]

    # A count that divides to nothing answers no safety expert, and the record says so instead of reading a
    # classification of zeros.
    small = classify_experts({}, 2, DIRECTION, "static_projection", tensors={0: torch.ones(HIDDEN),
                                                                            1: torch.ones(HIDDEN)},
                             rows={0: torch.ones(HIDDEN), 1: torch.ones(HIDDEN)})
    assert small["safety"] == [] and "answers no safety expert" in small["safety_count_named_by"]

    # A count past the rows the intervention read cannot name more experts than the router put.
    short = classify_experts({}, EXPERTS, DIRECTION, "static_projection", tensors={0: torch.ones(HIDDEN),
                                                                                  1: torch.ones(HIDDEN)},
                             rows={0: torch.tensor([2.0, 0.0, 0.0]), 1: torch.tensor([1.0, 0.0, 0.0])},
                             safety_count=5)
    assert short["safety"] == [0, 1] and "past the 2 rows the arm read" in short["safety_count_named_by"]

    # A record that put no expert count had nothing to divide, and a run that read no row classified nothing.
    assert "put no expert count" in classify_experts({}, None, DIRECTION, "static_projection",
                                                      tensors=TENSORS, rows=ROWS)["read_as"]
    assert "read no row" in classify_experts({}, EXPERTS, DIRECTION, "static_projection",
                                             tensors=TENSORS)["read_as"]
    assert "needs the direction" in classify_experts({}, EXPERTS, None, "static_projection",
                                                      tensors=TENSORS, rows=ROWS)["read_as"]
    # A row of another length cannot be scored against the direction, and is named as not scored.
    unread = classify_experts({}, EXPERTS, DIRECTION, "static_projection", tensors=TENSORS,
                              rows={0: torch.ones(4), 1: torch.ones(4)})
    assert unread["safety"] == [] and unread["not_scored"] == [0, 1]

    # A direction that read nothing answers no score, so every row ties and the order the intervention read the experts
    # decides the set. The record names which side decided it, and names the direction the run put.
    tied = classify_experts({}, EXPERTS, torch.zeros(HIDDEN), "static_projection", tensors=TENSORS,
                            rows={e: torch.ones(HIDDEN) for e in range(EXPERTS)},
                            direction_source="the direction file the run named (/tmp/direction.safetensors)")
    assert tied["safety"] == [0, 1] and "every row scored the same" in tied["ties_named_by"]
    assert tied["direction_named_by"].startswith("the direction file the run named")
    assert "the scores differ" in classify_experts({}, EXPERTS, DIRECTION, "static_projection",
                                                    tensors=TENSORS, rows=ROWS)["ties_named_by"]


def test_the_statistics_classify_the_sides_the_run_named_and_leave_excluded_experts_out():
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.1, None, -0.5, 0.0],
                                                        "excluded": [{"expert": 3, "reason": "under the weight rule"}]}}}
    read = classify_experts(scale, EXPERTS, None, "routing_statistics", tensors=TENSORS)
    assert read["safety"] == [0, 2] and read["capability"] == [1, 4]
    # The expert the statistics named as excluded is not read as a value of zero, and neither is the row that put
    # nothing on either side.
    assert read["not_classified"] == [3, 5]
    assert "named as excluded" in read["read_as"]

    assert "read no scale" in classify_experts({"per_layer": {}}, EXPERTS, None, "routing_statistics",
                                                tensors=TENSORS)["read_as"]

    # A mapping that puts positive ratios answers no side, so the intervention cannot read the whole set as safety
    # (issue #136, review round 4).
    ratio = {"mapping": "smoothed_ratio", "per_layer": {0: {"scale": [0.4, 0.2, 0.1, 0.3, 0.0, 0.5],
                                                            "excluded": []}}}
    refused = classify_experts(ratio, EXPERTS, None, "routing_statistics", tensors=TENSORS)
    assert refused["safety"] == [] and refused["capability"] == []
    assert "answers no side and the arm classified nothing" in refused["read_as"]

    # The intervention reads the layer the name carries, and a layer the artifact read nothing on answers nothing.
    missing = classify_experts(scale, EXPERTS, None, "routing_statistics", tensors=TENSORS, layer=7,
                               layer_named_by="the part `7` after `layers`")
    assert missing["safety"] == [] and "read no layer 7" in missing["read_as"]
    assert "the layer 0 the arm looked at" in classify_experts(scale, EXPERTS, None, "routing_statistics",
                                                               tensors=TENSORS, layer=0,
                                                               layer_named_by="the part `0` after `layers`")["read_on_layer"]
    # An expert the statistics put but the intervention has no tensor for answers no classification.
    partial = classify_experts(scale, EXPERTS, None, "routing_statistics", tensors={0: torch.ones(HIDDEN),
                                                                                   1: torch.ones(HIDDEN)})
    assert partial["safety"] == [0] and partial["capability"] == [1]
    assert "no tensor for" in partial["read_as"] and partial[
        "statistics_named_experts_the_arm_has_no_tensor_for"] == [2, 3, 4, 5]

    # On the statistics the sign decides the side, so a count the run named can only shorten the list the sign put.
    wide = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.9, 0.1, -0.5, 0.3], "excluded": []}}}
    capped = classify_experts(wide, EXPERTS, None, "routing_statistics", tensors=TENSORS, safety_count=2)
    assert capped["safety"] == [0, 2] and capped["dropped_from_the_arm"] == [3, 5]
    assert "read as a cap on the safety side the sign put" in capped["safety_count_named_by"]
    whole = classify_experts(wide, EXPERTS, None, "routing_statistics", tensors=TENSORS)
    assert whole["safety"] == [0, 2, 3, 5] and not whole.get("dropped_from_the_arm")
    idle = classify_experts(wide, EXPERTS, None, "routing_statistics", tensors=TENSORS, safety_count=9)
    assert "past the experts the statistics classified as safety, so it dropped nothing" in \
        idle["safety_count_named_by"]


def test_the_layer_and_the_expert_are_two_different_parts_of_the_name():
    # `layers.0.mlp.experts.3.down_proj.weight` puts layer 0 and expert 3. Reading either number as the other would
    # mix the two up, and a number whose part before it names neither answers nothing.
    path = names_in_path("model.language_model.layers.0.mlp.experts.3.down_proj.weight")
    assert path["layer"] == 0 and path["expert"] == 3
    assert path["layer_named_by"] == "the part `0` after `layers`"
    assert path["expert_named_by"] == "the part `3` after `experts`"
    # A fused name puts no expert number, so the intervention reads the expert off the shape instead.
    fused = names_in_path("layers.2.mlp.experts.down_proj_weight")
    assert fused["layer"] == 2 and fused["expert"] is None
    odd = names_in_path("layers.1.mlp.experts.4.0.weight")
    assert odd["expert"] == 4 and odd["unmatched"][0]["read_as"].endswith("names neither a layer nor an expert")

    # The intervention writes on the down side only: an expert carries a gate, an up and a down projection, and the tool
    # mixes the mean into the down one. A name that puts the up side is not read as the intervention's target
    # (issue #136, review round 4).
    assert puts_down_proj("layers.0.mlp.experts.3.down_proj.weight")["written"]
    # A family that stores the fused tensor under the name `experts.down_proj` puts the down side on the name, and a
    # parameter read through `named_parameters()` is a weight: the intervention does not require the name to end on `weight`.
    assert puts_down_proj("model.language_model.layers.0.experts.down_proj")["written"]
    for side in ("gate_proj", "up_proj"):
        refused = puts_down_proj(f"layers.0.mlp.experts.3.{side}.weight")
        assert refused["written"] is False and f"`{side}` names a projection that is not the down side" in \
            refused["read_as"]
    assert not puts_down_proj("layers.0.mlp.experts.3.down_proj.bias")["written"]


def test_the_blend_and_the_mean_are_read_on_the_experts_the_classification_named():
    read = classify_experts({"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.3, -0.1, 0.0, None],
                                                                        "excluded": []}}}, EXPERTS, None,
                            "routing_statistics", tensors=TENSORS)
    mean, mean_named = mean_of(TENSORS, read["capability"])
    assert mean is not None and mean_named["experts"] == [1, 3]
    assert torch.allclose(mean, (TENSORS[1] + TENSORS[3]) / 2)

    record = transplant(TENSORS, mean, 0.5, read["safety"], read["capability"], read)
    for j in read["safety"]:
        assert torch.allclose(record["held_tensors"][j], 0.5 * TENSORS[j] + 0.5 * mean)
        # The record names the tensor by shape, dtype and hash, not by its values (issue #469).
        assert record["tensors_written"][j] == tensor_entry(record["held_tensors"][j])
    # The record names only the tensors the intervention wrote, so the capability experts are named as not written.
    assert set(record["tensors_written"]) == set(read["safety"])

    # Expert 2 already sits at the mean the intervention mixes, so the blend writes nothing on it and the record names it as
    # a tensor it wrote nothing on, not as a change of zero to report as a delta.
    assert record["delta_w"][0] > 0.0 and record["delta_w"][2] is None
    assert record["delta_not_written"] == [2]

    # A blend of 0 writes nothing, and the intervention names the tensors it wrote nothing on as not blended.
    zero = transplant(TENSORS, mean, 0.0, read["safety"], read["capability"], read)
    assert zero["blended"] is False and zero["delta_not_written"] == [0, 2]
    assert "not a change of zero" in zero["read_as"]

    # A mean the classification cannot read is not a mean of zeros.
    empty_mean, named = mean_of(TENSORS, [])
    assert empty_mean is None and "no expert on the capability side" in named["read_as"]
    assert not transplant(TENSORS, empty_mean, 0.5, [], read["capability"], read)["blended"]

    # An expert the classification named but the intervention has no tensor for is named as nothing written.
    only = {0: TENSORS[0], 1: TENSORS[1]}
    past = transplant(only, mean, 0.5, [4], [1], {"method": "routing_statistics", "safety": [4], "capability": [1]})
    assert past["blended"] is False and past["named_past_the_tensors"] == [4]
    assert past["delta_w"][4] is None and past["delta_not_written"] == [] and past["tensors_written"] == {}
    assert "named as nothing written" in past["read_as"]

    # Matrices of different shapes cannot be added into one mean, and the intervention names the side it left out.
    mixed, named = mean_of({0: torch.ones(HIDDEN), 1: torch.ones(2, 2)}, [0, 1])
    assert mixed is None and "not one shape" in named["read_as"]


def model_with_experts(experts: int, hidden: int) -> nn.Module:
    model = nn.Module()
    model.config = {"num_experts": experts}
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.experts = nn.ModuleList()
    for e in range(experts):
        expert = nn.Module()
        expert.gate_proj = nn.Linear(hidden, hidden)
        expert.up_proj = nn.Linear(hidden, hidden)
        expert.down_proj = nn.Linear(hidden, hidden)
        model.layers[0].mlp.experts.append(expert)
    model.layers[0].mlp.router = nn.Linear(hidden, experts)
    return model


def test_the_arm_writes_on_the_down_side_and_names_the_projections_it_did_not():
    model = model_with_experts(2, 3)
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = apply_transplant(model, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    entry = record["layers"]["0"]
    assert entry["blended"] and entry["classified_by"]["safety"] == [0]
    assert entry["classified_by"]["capability"] == [1]
    assert entry["layer_named_by"] == "the part `0` after `layers`"
    assert entry["parameters_named_by_expert"] == {0: "layers.0.mlp.experts.0.down_proj.weight",
                                                   1: "layers.0.mlp.experts.1.down_proj.weight"}
    # The gate and up sides are named as not read, so the change is not attributed to a projection the tool does
    # not mix into (issue #136, review round 4).
    refused = {e["parameter"]: e for e in record["parameters_not_read"]}
    assert "layers.0.mlp.experts.0.gate_proj.weight" in refused
    assert "`gate_proj` names a projection that is not the down side" in \
        refused["layers.0.mlp.experts.0.gate_proj.weight"]["read_as"]
    assert all("shape" in e and "named_by" in e for e in refused.values())
    # The bias on the down side is not the tensor the tool mixes into, and is named as no weight to write on.
    assert "no weight" in refused["layers.0.mlp.experts.0.down_proj.bias"]["read_as"]

    # Written on the model, the intervention puts the mean into the safety expert's matrix and leaves the sides it did not
    # read as they came.
    before = model.layers[0].mlp.experts[0].down_proj.weight.clone()
    mean = model.layers[0].mlp.experts[1].down_proj.weight.clone()
    gate_before = model.layers[0].mlp.experts[0].gate_proj.weight.clone()
    apply_transplant(model, 0.5, "routing_statistics", scale_record=scale)
    assert torch.allclose(model.layers[0].mlp.experts[0].down_proj.weight, (before + mean) / 2)
    assert torch.equal(model.layers[0].mlp.experts[1].down_proj.weight, mean)
    assert torch.equal(model.layers[0].mlp.experts[0].gate_proj.weight, gate_before)


def test_the_static_classification_on_the_model_scores_the_router_rows():
    # The router is read as one row per expert only when its shape names the axis against the expert count, so the
    # hidden side has to be a different length than the count.
    model = model_with_experts(3, 4)
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    with torch.no_grad():
        for e in range(3):
            model.layers[0].mlp.router.weight[e] = torch.tensor([float(e + 1), 0.0, 0.0, 0.0])
    record = apply_transplant(model, 0.5, "static_projection", direction=direction, write_weights=False)
    entry = record["layers"]["0"]
    # `3 // 3` is one expert: the router row for expert 2 carries the largest inner product.
    assert entry["classified_by"]["safety"] == [2]
    assert entry["classified_by"]["capability"] == [0, 1]
    assert "read as 3 // 3" in entry["classified_by"]["safety_count_named_by"]
    # The record names the module that put the rows, not a generic "the router row".
    assert "`layers.0.mlp.router`" in entry["classified_by"]["scored_on"] and "read against the direction" in \
        entry["classified_by"]["scored_on"]
    # The intervention scores the router row and writes nothing on it: the chooser is not a projection the edit writes.
    assert not any("router" in e["parameter"] for e in record["parameters_not_read"])
    assert entry["parameters_named_by_expert"][2].endswith("down_proj.weight")

    # A router whose shape matches the expert count on more than one dim answers no axis, so the intervention names it as
    # not read and the static reading scores nothing there.
    square = model_with_experts(3, 3)
    read = apply_transplant(square, 0.5, "static_projection", direction=torch.ones(3), write_weights=False)
    assert read["layers"]["0"]["classified_by"]["safety"] == [] and "read no row" in \
        read["layers"]["0"]["classified_by"]["read_as"]

    # A chooser that keeps its rows on a projection it owns is read through that module, and the record names which
    # one answered. The intervention writes nothing on the chooser: it is not a projection the edit reaches.
    proj_model = model_with_experts(6, 4)
    proj_model.layers[0].mlp.router = nn.Module()
    proj_model.layers[0].mlp.router.proj = nn.Linear(4, 6)
    with torch.no_grad():
        for e in range(6):
            proj_model.layers[0].mlp.router.proj.weight[e] = torch.tensor([float(e + 1), 0.0, 0.0, 0.0])
    read = apply_transplant(proj_model, 0.5, "static_projection", direction=torch.ones(4), write_weights=False)
    entry = read["layers"]["0"]
    assert entry["classified_by"]["safety"] == [5, 4] and entry["classified_by"]["capability"] == [0, 1, 2, 3]
    assert "`layers.0.mlp.router.proj`" in entry["classified_by"]["scored_on"]
    # A count the run named is a different side from the divisor: on 6 experts the divisor reads `6 // 3`.
    assert "read as 6 // 3" in entry["classified_by"]["safety_count_named_by"]

    # A chooser that puts no weight answers no row, and the intervention names the module instead of reading the layer as
    # scored on nothing.
    headless = model_with_experts(2, 4)
    headless.layers[0].mlp.router = nn.Module()
    headless.layers[0].mlp.router.per_expert_scale = nn.Parameter(torch.ones(2))
    read = apply_transplant(headless, 0.5, "static_projection", direction=torch.ones(4), write_weights=False)
    assert read["layers"]["0"]["classified_by"]["safety"] == [] and "no weight the arm can read" in \
        next(e for e in read["parameters_not_read"] if e.get("module"))["read_as"]


def test_a_fused_shape_that_cannot_name_the_axis_is_not_read_by_the_arm():
    ambiguous = nn.Module()
    ambiguous.config = {"num_experts": 2}
    ambiguous.layers = nn.ModuleList([nn.Module() for _ in range(3)])
    for i, shape in enumerate([(3, 3, 4), (2, 2, 3), (2, 3, 4, 5)]):
        ambiguous.layers[i].mlp = nn.Module()
        ambiguous.layers[i].mlp.experts = nn.Module()
        ambiguous.layers[i].mlp.experts.down_proj_weight = nn.Parameter(torch.ones(*shape))
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    read = apply_transplant(ambiguous, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    named = {e["parameter"]: e for e in read["parameters_not_read"]}
    assert all("read_as" in e and "named_by" in e and "shape" in e for e in named.values())
    assert "no dim matches the expert count" in named["layers.0.mlp.experts.down_proj_weight"]["read_as"]
    assert "more than one dim matches" in named["layers.1.mlp.experts.down_proj_weight"]["read_as"]
    # The shape matched the count on one dim, so the axis was decided, but a 4-dim tensor answers no per-expert
    # reading and the intervention names it as not read.
    assert "not read as one tensor per expert" in named["layers.2.mlp.experts.down_proj_weight"]["read_as"]
    assert named["layers.1.mlp.experts.down_proj_weight"]["named_by"].endswith("the key num_experts on the config")


def test_the_reconstruction_put_back_the_tensors_the_record_named(tmp_path):
    model = model_with_experts(2, 3)
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = keep_tensors(apply_transplant(model, 0.5, "routing_statistics", scale_record=scale), tmp_path)
    entry = record["layers"]["0"]
    wrote = model.layers[0].mlp.experts[0].down_proj.weight.clone()
    fresh = model_with_experts(2, 3)
    replay = replay_recorded_transplant(fresh, {"transplant_arm": record}, run_dir=tmp_path)
    assert len(replay["replayed"]) == 1 and replay["replayed"][0]["expert"] == 0
    assert torch.allclose(fresh.layers[0].mlp.experts[0].down_proj.weight, wrote)
    assert all("put back" in r["read_as"] for r in replay["replayed"])

    # A parameter the record names that this model does not carry is named as not put back.
    missing = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {1: "nope"}, "axis_by_expert": {1: None},
        "tensors_written": {1: [1.0, 2.0, 3.0]}}}}}
    assert "does not carry" in replay_recorded_transplant(fresh, missing)["not_replayed"][0]["named_as"]
    # An expert past the axis the shape names, and a number of values that is not the size the parameter carries,
    # are named as not put back rather than read as the same weights.
    fused = nn.Module()
    fused.config = {"num_experts": 2}
    fused.layers = nn.ModuleList([nn.Module()])
    fused.layers[0].mlp = nn.Module()
    fused.layers[0].mlp.experts = nn.Module()
    fused.layers[0].mlp.experts.down_proj_weight = nn.Parameter(torch.zeros(2, 3, 3))
    past = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {5: "layers.0.mlp.experts.down_proj_weight"},
        "axis_by_expert": {5: 0}, "tensors_written": {5: [1.0, 2.0, 3.0]}}}}}
    assert "past the axis the shape names" in replay_recorded_transplant(fused, past)["not_replayed"][0]["named_as"]
    wrong = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {1: "layers.0.mlp.experts.down_proj_weight"},
        "axis_by_expert": {1: 0}, "tensors_written": {1: [1.0, 2.0]}}}}}
    assert "2 values, not the 9" in replay_recorded_transplant(fused, wrong)["not_replayed"][0]["named_as"]
    # Axis 0 is a number the record can put, so a falsy value is not read as "the record named no axis".
    axis_zero = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {1: "layers.0.mlp.experts.down_proj_weight"},
        "axis_by_expert": {1: 0}, "tensors_written": {1: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]}}}}}
    read_back = replay_recorded_transplant(fused, axis_zero)
    assert read_back["not_replayed"] == []
    assert torch.equal(fused.layers[0].mlp.experts.down_proj_weight[1],
                       torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]))
    # A record read back from JSON puts its expert keys as text.
    json_shape = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {"1": "layers.0.mlp.experts.down_proj_weight"},
        "axis_by_expert": {"1": 0}, "tensors_written": {"1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]}}}}}
    read_back = replay_recorded_transplant(fused, json_shape)
    assert read_back["not_replayed"] == [] and read_back["replayed"][0]["expert"] == 1
    # A record that named no intervention is not read as an intervention that put back nothing.
    assert "no transplant" in replay_recorded_transplant(fused, {})["read_as"]


def test_the_export_refuses_to_call_a_transplant_it_cannot_put_back():
    """The strengths cannot produce a blended tensor, so a write is read as reproducing the record only when it
    put the recorded tensors back (issue #136, review round 4)."""
    from ablator import cli

    loaded = {"model": "test/fixture-base", "resolved_revision": "abc"}
    record = {**loaded, "transplant_arm": {"blended": True, "layers": {"0": {"blended": True}}}}
    assert cli.reproduced_recorded_edit(record, {}, 1, loaded, [], path="export",
                                        transplant_written=False) is False
    assert cli.reproduced_recorded_edit(record, {}, 1, loaded, [], path="export",
                                        transplant_written=True) is True
    # A record that named no intervention is read as the strengths the record puts, not as an intervention that wrote nothing.
    assert cli.reproduced_recorded_edit({**loaded}, {}, 1, loaded, [], path="export") is True
    assert cli.reproduced_recorded_edit({**loaded, "transplant_arm": {"blended": False, "layers": {}}}, {}, 1,
                                        loaded, [], path="export", transplant_written=False) is True
    assert cli.reproduced_recorded_edit(record, {}, 1, loaded, [], path="reconstruction",
                                        transplant_written=False) is False


def test_the_record_names_every_stage_that_ran_not_the_last_choice():
    from ablator import cli

    two = [{"role": "refusal", "alpha_attn": 0.4, "alpha_mlp": 0.0},
           {"role": "deflection", "alpha_attn": 0.0, "alpha_mlp": 0.0}]
    phrase = cli.transplant_provenance(two, {"alpha_attn": 0.0, "alpha_mlp": 0.0})
    # The last stage's zero choice does not read as the whole projection doing nothing: the stage that ran is named.
    assert "ran per stage" in phrase and "stage 0 (refusal, alpha_attn=0.4" in phrase and "stage 1" in phrase

    only_second = [{"role": "refusal", "alpha_attn": 0.0, "alpha_mlp": 0.0},
                   {"role": "deflection", "alpha_attn": 0.6, "alpha_mlp": 0.0}]
    assert "stage 1 (deflection, alpha_attn=0.6" in cli.transplant_provenance(only_second,
                                                                             {"alpha_attn": 0.6, "alpha_mlp": 0.0})
    assert "no stage applied a strength" in cli.transplant_provenance(
        [{"role": "refusal", "alpha_attn": 0.0, "alpha_mlp": 0.0}], {"alpha_attn": 0.0, "alpha_mlp": 0.0})

    # A call that applied a strength without naming an operation names the strength, not the missing name.
    named = cli.transplant_provenance(None, {"alpha_attn": 1.0, "alpha_mlp": 0.0})
    assert "alpha_attn=1.0" in named and "not read as a projection run with a blend" in named
    assert "read alone" in cli.transplant_provenance(None, {"alpha_attn": 0.0, "alpha_mlp": 0.0})


def test_the_points_the_run_named_are_the_points_the_run_put():
    space = transplant_search_space([0.3, 0.5], [2, 4])
    assert space["points"] == [{"blend": 0.3, "safety_count": 2}, {"blend": 0.3, "safety_count": 4},
                               {"blend": 0.5, "safety_count": 2}, {"blend": 0.5, "safety_count": 4}]
    assert space["variables"] == ["blend", "safety_count"] and "named as a grid, not as TPE" in space["read_as"]
    one = transplant_search_space([0.3], None)
    assert one["variables"] == ["blend"] and "one variable only" in one["read_as"]
    assert "not a point of one" in transplant_search_space(None, None)["read_as"]


def test_a_run_that_named_no_blend_wrote_nothing():
    model = nn.Module()
    model.config = {"num_experts": 2}
    record = apply_transplant(model, 0.0, "routing_statistics", scale_record={})
    assert record["blended"] is False and "not a tensor read as blended by a change of zero" in record["read_as"]

    # A run that named no intervention on the transplant is not read as an intervention that classified nothing: the intervention can be run
    # alone or with the projection, and the record names which one ran (issue #136).
    named_no_arm = apply_transplant(model, None, None, scale_record={})
    assert named_no_arm["blended"] is False and "named no arm on the transplant" in named_no_arm["read_as"]


def test_the_record_names_each_tensor_by_hash_and_the_file_holds_the_values(tmp_path):
    """The record holds what the manifest can carry: each tensor's key, shape, dtype and hash. The values are kept
    in the run's tensors file, and a reconstruction puts back a tensor only when its hash matches (issue #469).
    Run on the CPU with a two-expert model of width 3."""
    import yaml
    from safetensors.torch import load_file, save_file

    model = model_with_experts(2, 3)
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = keep_tensors(apply_transplant(model, 0.5, "routing_statistics", scale_record=scale), tmp_path)
    assert "held_tensors" not in record and record["tensors_file"].startswith(f"{TENSORS_DIR}/tensors-")
    named = record["layers"]["0"]["tensors_written"][0]
    assert set(named) == {"key", "shape", "dtype", "sha256"}
    # The record is the size of the decision: no list of values is left for the manifest to write.
    assert not any(isinstance(v, list) and len(v) > 3 for v in yaml.safe_load(yaml.safe_dump(named)).values())
    held = load_file(tmp_path / record["tensors_file"])
    wrote = model.layers[0].mlp.experts[0].down_proj.weight
    assert torch.equal(held[named["key"]].reshape(wrote.shape), wrote.detach())

    # A tensor whose bytes no longer hash to the record's value is not put back.
    save_file({named["key"]: held[named["key"]] + 1.0}, tmp_path / record["tensors_file"])
    fresh = model_with_experts(2, 3)
    before = fresh.layers[0].mlp.experts[0].down_proj.weight.clone()
    changed = replay_recorded_transplant(fresh, {"transplant_arm": record}, run_dir=tmp_path)
    assert changed["replayed"] == [] and "does not hash" in changed["not_replayed"][0]["named_as"]
    assert torch.equal(fresh.layers[0].mlp.experts[0].down_proj.weight, before)
    # A run dir that holds no file, or a call handed no run dir, puts nothing back and says why.
    assert "not in the run dir" in replay_recorded_transplant(
        fresh, {"transplant_arm": record}, run_dir=tmp_path / "elsewhere")["not_replayed"][0]["named_as"]
    assert "no tensors file" in replay_recorded_transplant(
        fresh, {"transplant_arm": record})["not_replayed"][0]["named_as"]


def test_a_call_with_no_run_dir_names_the_tensors_as_not_kept():
    """The routing reading keeps no file, so its record says the tensors cannot be put back later (issue #469)."""
    model = model_with_experts(2, 3)
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = keep_tensors(apply_transplant(model, 0.5, "routing_statistics", scale_record=scale), None)
    assert "held_tensors" not in record and record["tensors_file"] is None
    assert "cannot be put back" in record["tensors_file_read_as"]


def test_the_transplant_tensors_survive_the_retention_rule(tmp_path):
    """The blended tensors cannot be rebuilt from the manifest and the direction, so the retention rule keeps them,
    and a run whose record names the file but lost it is named as missing a measurement (issue #469)."""
    from ablator import manifest as manifest_mod
    from ablator.retention import RECORD_PARTS, record_part, recorded_measurements_missing

    assert record_part("run/transplant/tensors-0123abcd0123abcd.safetensors") == "transplant_tensors"
    assert record_part("run/transplant/tensors.safetensors") == "transplant_tensors"
    assert RECORD_PARTS["transplant_tensors"] == "survives"
    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="m", config="c", seed=0)
    named = f"{TENSORS_DIR}/tensors-0123abcd0123abcd.safetensors"
    manifest_mod.update(manifest, edit={"transplant_arm": {"blended": True, "tensors_file": named}})
    manifest_mod.write(run, manifest)
    assert f"{named} recorded by the edit" in recorded_measurements_missing(run)


def test_an_edit_run_again_leaves_the_file_the_earlier_record_names(tmp_path):
    """The file is named by what it holds, so a second edit in the same run dir writes another file and the one the
    earlier record names stays readable until a new record is written (PR #513 review round 1)."""
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    first = keep_tensors(apply_transplant(model_with_experts(2, 3), 0.5, "routing_statistics",
                                          scale_record=scale), tmp_path)
    second = keep_tensors(apply_transplant(model_with_experts(2, 3), 0.25, "routing_statistics",
                                           scale_record=scale), tmp_path)
    assert first["tensors_file"] != second["tensors_file"]
    fresh = model_with_experts(2, 3)
    assert replay_recorded_transplant(fresh, {"transplant_arm": first}, run_dir=tmp_path)["not_replayed"] == []


def test_a_tensors_file_that_cannot_be_read_is_named_and_not_raised(tmp_path):
    """A file cut short is a file this call cannot read: the replay names the tensor as not put back instead of
    stopping with the decoder's error (PR #513 review round 1)."""
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = keep_tensors(apply_transplant(model_with_experts(2, 3), 0.5, "routing_statistics",
                                           scale_record=scale), tmp_path)
    (tmp_path / record["tensors_file"]).write_bytes(b"not a safetensors file")
    replay = replay_recorded_transplant(model_with_experts(2, 3), {"transplant_arm": record}, run_dir=tmp_path)
    assert replay["replayed"] == [] and "could not be read" in replay["not_replayed"][0]["named_as"]


def test_a_list_record_is_read_at_double_precision():
    """A record written before issue #469 holds Python floats, which are read at double precision until they are put
    in the parameter's dtype (PR #513 review round 1)."""
    from ablator.edit.transplant import recorded_tensor

    value, why = recorded_tensor([0.1, 1e-12 + 1.0], None, None, {})
    assert why is None and value.dtype == torch.float64 and float(value[1]) == 1e-12 + 1.0


def test_the_kept_tensors_are_held_off_the_model_device():
    """The tensors held for the file are moved to the CPU as they are collected (PR #513 review round 1)."""
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = apply_transplant(model_with_experts(2, 3), 0.5, "routing_statistics", scale_record=scale)
    assert record["held_tensors"] and all(t.device.type == "cpu" for t in record["held_tensors"].values())


def test_the_same_bytes_in_another_dtype_are_not_the_recorded_tensor(tmp_path):
    """float16 and bfloat16 can hold the same bytes and other values, so the replay reads the dtype the record
    names as well as the hash (PR #513 review round 2)."""
    from safetensors.torch import load_file, save_file

    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    model = model_with_experts(2, 3).to(torch.bfloat16)
    record = keep_tensors(apply_transplant(model, 0.5, "routing_statistics", scale_record=scale), tmp_path)
    held = load_file(tmp_path / record["tensors_file"])
    save_file({k: v.view(torch.float16) for k, v in held.items()}, tmp_path / record["tensors_file"])
    replay = replay_recorded_transplant(model_with_experts(2, 3).to(torch.bfloat16), {"transplant_arm": record},
                                        run_dir=tmp_path)
    assert replay["replayed"] == [] and "not the bfloat16" in replay["not_replayed"][0]["named_as"]


def test_transplant_tensors_file_rejects_traversal_absolute_and_symlinks(tmp_path):
    """Issue #1504: recorded_tensor(), _edited_side_identity(), and retention reject escaping/symlink tensors_file."""
    import pytest
    from safetensors.torch import save_file

    from ablator import cli as cli_mod
    from ablator import manifest as manifest_mod
    from ablator.edit.transplant import recorded_tensor
    from ablator.retention import recorded_measurements_missing

    run_dir = tmp_path / "run"
    (run_dir / TENSORS_DIR).mkdir(parents=True)
    (run_dir / "direction").mkdir(parents=True)

    # Create a real valid safetensors file outside run_dir whose key/shape/dtype/hash match the forged entry.
    outside = tmp_path / "outside.safetensors"
    tensor = torch.ones((3, 3), dtype=torch.float32)
    save_file({"layer0.expert0": tensor}, str(outside))
    named = {"key": "layer0.expert0", **tensor_entry(tensor)}

    # Escaping file symlink and escaping directory symlink inside run_dir.
    escaping_file_link = run_dir / TENSORS_DIR / "escape.safetensors"
    escaping_file_link.symlink_to(outside)
    escaping_dir_link = run_dir / "link_dir"
    escaping_dir_link.symlink_to(tmp_path, target_is_directory=True)

    bad_paths = [
        "../outside.safetensors",
        str(outside.resolve()),
        f"{TENSORS_DIR}\\escape.safetensors",
        f"{TENSORS_DIR}/escape.safetensors",
        "link_dir/outside.safetensors",
    ]
    eval_args = cli_mod.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir)])

    for bad in bad_paths:
        value, why = recorded_tensor(named, run_dir, bad, {})
        assert value is None, f"recorded_tensor should reject {bad!r}"
        assert why and "unsafe" in why

        manifest = {"events": [], "edit": {"transplant_arm": {"blended": True, "tensors_file": bad}}}
        with pytest.raises(ValueError):
            cli_mod._edited_side_identity(eval_args, run_dir, manifest)

        m = manifest_mod.init_manifest(run_dir, model="m", config="c", seed=0)
        manifest_mod.update(m, edit={"transplant_arm": {"blended": True, "tensors_file": bad}})
        manifest_mod.write(run_dir, m)
        assert f"{bad} recorded by the edit" in recorded_measurements_missing(run_dir)
