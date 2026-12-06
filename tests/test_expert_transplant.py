"""The expert transplant arm, read as the operation the tool puts (issue #136).

The arm mixes the capability experts' mean into the safety experts. What has to hold is that the classification
names which side decided each expert, that the mean is read on the experts the classification named, that a blend
of 0 and a run that named no arm are not read as changes of zero, and that the weight difference per mixed expert
is kept.

"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.transplant import (apply_transplant, classify_experts, mean_of, names_in_path,
                                     replay_recorded_transplant, transplant, transplant_search_space)

EXPERTS = 6
HIDDEN = 3
TENSORS = {e: torch.tensor([float(e + 1), float(e + 2), float(e + 3)]) for e in range(EXPERTS)}


def test_the_static_classification_names_the_division_that_decided_the_count():
    direction = torch.tensor([1.0, 0.0, 0.0])
    read = classify_experts({}, EXPERTS, direction, "static_projection", tensors=TENSORS)
    # Expert 5 carries the largest inner product, then expert 4: the tool reads the top `6 // 3` as safety.
    assert read["safety"] == [5, 4] and read["capability"] == [0, 1, 2, 3]
    assert "read as 6 // 3" in read["safety_count_named_by"]

    # A count the run named is a different side from the divisor the tool puts.
    by_flag = classify_experts({}, EXPERTS, direction, "static_projection", tensors=TENSORS, safety_count=4)
    assert by_flag["safety"] == [5, 4, 3, 2] and "the count the run named" in by_flag["safety_count_named_by"]

    # A count that divides to nothing answers no safety expert, and the record says so instead of reading a
    # classification of zeros.
    small = classify_experts({}, 2, direction, "static_projection", tensors={0: torch.ones(HIDDEN),
                                                                            1: torch.ones(HIDDEN)})
    assert small["safety"] == [] and "answers no safety expert" in small["safety_count_named_by"]

    # A count past the tensors the arm read cannot name more experts than the shape put.
    short = classify_experts({}, EXPERTS, direction, "static_projection",
                             tensors={0: torch.tensor([2.0, 0.0, 0.0]), 1: torch.tensor([1.0, 0.0, 0.0])},
                             safety_count=5)
    assert short["safety"] == [0, 1] and "past the 2 tensors the arm read" in short["safety_count_named_by"]

    # A record that put no expert count had nothing to divide.
    assert "put no expert count" in classify_experts({}, None, direction, "static_projection",
                                                      tensors=TENSORS)["read_as"]

    # The static reading cannot run without the tensors and the direction.
    assert "needs the tensors and the direction" in classify_experts({}, EXPERTS, None, "static_projection",
                                                                     tensors=TENSORS)["read_as"]
    # A tensor whose length is not the direction's cannot be read against it, and is named as not scored rather
    # than padded.
    unread = classify_experts({}, EXPERTS, direction, "static_projection", tensors={0: torch.ones(4), 1: torch.ones(4)})
    assert unread["safety"] == [] and unread["not_scored"] == [0, 1]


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

    # The arm reads the layer the parameter name carries, and a layer the artifact read nothing on answers nothing.
    missing = classify_experts(scale, EXPERTS, None, "routing_statistics", tensors=TENSORS, layer=7,
                               layer_named_by="the part `7` after `layers`")
    assert missing["safety"] == [] and "read no layer 7" in missing["read_as"]
    assert "the layer 0 the arm looked at" in classify_experts(scale, EXPERTS, None, "routing_statistics",
                                                               tensors=TENSORS, layer=0,
                                                               layer_named_by="the part `0` after `layers`")["read_on_layer"]
    # An expert the statistics put but the arm has no tensor for answers no classification.
    partial = classify_experts(scale, EXPERTS, None, "routing_statistics", tensors={0: torch.ones(HIDDEN),
                                                                                   1: torch.ones(HIDDEN)})
    assert partial["safety"] == [0] and partial["capability"] == [1]
    assert "no tensor for" in partial["read_as"] and partial[
        "statistics_named_experts_the_arm_has_no_tensor_for"] == [2, 3, 4, 5]

    # On the statistics the sign decides the side, so a count the run named can only shorten the list the sign put.
    wide = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.9, 0.1, -0.5, 0.3], "excluded": []}}}
    capped = classify_experts(wide, EXPERTS, None, "routing_statistics", tensors=TENSORS, safety_count=2)
    assert capped["safety"] == [2, 0] and capped["dropped_from_the_arm"] == [3, 5]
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
    # A fused name puts no expert number, so the arm reads the expert off the shape instead.
    fused = names_in_path("layers.2.mlp.experts.down_proj_weight")
    assert fused["layer"] == 2 and fused["expert"] is None
    odd = names_in_path("layers.1.mlp.experts.4.0.weight")
    assert odd["expert"] == 4 and odd["unmatched"][0]["read_as"].endswith("names neither a layer nor an expert")


def test_the_blend_and_the_mean_are_read_on_the_experts_the_classification_named():
    read = classify_experts({"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.3, -0.1, 0.0, None],
                                                                        "excluded": []}}}, EXPERTS, None,
                            "routing_statistics", tensors=TENSORS)
    mean, mean_named = mean_of(TENSORS, read["capability"])
    assert mean is not None and mean_named["experts"] == [1, 3]
    assert torch.allclose(mean, (TENSORS[1] + TENSORS[3]) / 2)

    record = transplant(TENSORS, mean, 0.5, read["safety"], read["capability"], read)
    for j in read["safety"]:
        assert torch.allclose(torch.tensor(record["tensors_written"][j]), 0.5 * TENSORS[j] + 0.5 * mean)
    # The record names only the tensors the arm wrote, so the capability experts are named as not written.
    assert set(record["tensors_written"]) == set(read["safety"])

    # Expert 2 already sits at the mean the arm mixes, so the blend writes nothing on it and the record names it as
    # a tensor it wrote nothing on, not as a change of zero to report as a delta.
    assert record["delta_w"][0] > 0.0 and record["delta_w"][2] is None
    assert record["delta_not_written"] == [2]

    # A blend of 0 writes nothing, and the arm names the tensors it wrote nothing on as not blended.
    zero = transplant(TENSORS, mean, 0.0, read["safety"], read["capability"], read)
    assert zero["blended"] is False and zero["delta_not_written"] == [0, 2]
    assert "not a change of zero" in zero["read_as"]

    # A mean the classification cannot read is not a mean of zeros.
    empty_mean, named = mean_of(TENSORS, [])
    assert empty_mean is None and "no expert on the capability side" in named["read_as"]
    assert not transplant(TENSORS, empty_mean, 0.5, [], read["capability"], read)["blended"]

    # An expert the classification named but the arm has no tensor for is named as nothing written.
    only = {0: TENSORS[0], 1: TENSORS[1]}
    past = transplant(only, mean, 0.5, [4], [1], {"method": "routing_statistics", "safety": [4], "capability": [1]})
    assert past["blended"] is False and past["named_past_the_tensors"] == [4]
    assert past["delta_w"][4] is None and past["delta_not_written"] == [] and past["tensors_written"] == {}
    assert "named as nothing written" in past["read_as"]

    # Tensors of different shapes cannot be added into one mean, and the arm names the side it left out.
    mixed, named = mean_of({0: torch.ones(HIDDEN), 1: torch.ones(2, 2)}, [0, 1])
    assert mixed is None and "not one shape" in named["read_as"]


def test_the_transplant_writes_the_tensors_it_can_name_and_leaves_the_shape_it_cannot():
    """An expert is read as one tensor in two ways: the name puts it, or the shape names the axis against the
    expert count. A shape that cannot name it is not read by the arm (issue #132, #136)."""
    model = nn.Module()
    model.config = {"num_experts": 2}
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.experts = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = apply_transplant(model, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    entry = record["layers"]["0"]
    assert record["blended"] and entry["classified_by"]["safety"] == [0]
    assert entry["classified_by"]["capability"] == [1]
    assert entry["layer_named_by"] == "the part `0` after `layers`"
    assert entry["parameters_named_by_expert"] == {0: "layers.0.mlp.experts.0.weight",
                                                   1: "layers.0.mlp.experts.1.weight"}

    # A matrix whose first dim matches the expert count by size alone is read as the shape decided, not as the name
    # putting an expert: the arm writes on the slice the shape named.
    fused = nn.Module()
    fused.config = {"num_experts": 2}
    fused.layers = nn.ModuleList([nn.Module()])
    fused.layers[0].mlp = nn.Module()
    fused.layers[0].mlp.experts = nn.Module()
    fused.layers[0].mlp.experts.weight = nn.Parameter(torch.ones(2, 3, 4))
    record = apply_transplant(fused, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    assert record["blended"] is False and "no dim matches the expert count" in \
        record["parameters_not_read"][0]["read_as"]
    assert record["parameters_not_read"][0]["shape"] == [2, 3, 4]

    # Every shape the arm looked at is reported with the same keys, so the record cannot lose which side decided a
    # reading. "no dim matches", "more than one dim matches" and "the name puts no expert number with a shape that
    # is not read as one tensor per expert" are three different readings.
    ambiguous = nn.Module()
    ambiguous.config = {"num_experts": 2}
    ambiguous.layers = nn.ModuleList([nn.Module() for _ in range(3)])
    for i, shape in enumerate([(3, 3, 4), (2, 2, 3), (2, 3, 4, 5)]):
        ambiguous.layers[i].mlp = nn.Module()
        ambiguous.layers[i].mlp.experts = nn.Module()
        ambiguous.layers[i].mlp.experts.weight = nn.Parameter(torch.ones(*shape))
    read = apply_transplant(ambiguous, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    named = {e["parameter"]: e for e in read["parameters_not_read"]}
    assert all("read_as" in e and "named_by" in e and "shape" in e for e in named.values())
    assert "no dim matches the expert count" in named["layers.0.mlp.experts.weight"]["read_as"]
    assert "more than one dim matches" in named["layers.1.mlp.experts.weight"]["read_as"]
    assert "not read as one tensor per expert" in named["layers.2.mlp.experts.weight"]["read_as"]
    assert named["layers.1.mlp.experts.weight"]["named_by"].endswith("the key num_experts on the config")


def test_the_reconstruction_put_back_the_tensors_the_record_named():
    fused = nn.Module()
    fused.config = {"num_experts": 2}
    fused.layers = nn.ModuleList([nn.Module()])
    fused.layers[0].mlp = nn.Module()
    fused.layers[0].mlp.experts = nn.Module()
    fused.layers[0].mlp.experts.weight = nn.Parameter(torch.zeros(2, 3, 3))
    record = apply_transplant(fused, 0.5, "routing_statistics",
                              scale_record={"mapping": "difference",
                                            "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}})
    entry = record["layers"]["0"]
    assert entry["blended"] and entry["tensors_written"]
    replay = replay_recorded_transplant(fused, {"transplant_arm": record})
    for expert, values in entry["tensors_written"].items():
        assert torch.equal(fused.layers[0].mlp.experts.weight[int(expert)],
                           torch.tensor(values).reshape(3, 3))
    assert all("put back" in r["read_as"] for r in replay["replayed"])

    # A parameter the record names that this model does not carry is named as not put back.
    missing = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {1: "nope"}, "axis_named_by_expert": {1: None},
        "tensors_written": {1: [1.0, 2.0, 3.0]}}}}}
    assert "does not carry" in replay_recorded_transplant(fused, missing)["not_replayed"][0]["named_as"]
    # An expert past the axis the shape names, and a number of values that is not the shape the parameter carries,
    # are named as not put back rather than read as the same weights.
    past = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {5: "layers.0.mlp.experts.weight"}, "axis_named_by_expert": {5: 0},
        "tensors_written": {5: [1.0, 2.0, 3.0]}}}}}
    assert "past the axis the shape names" in replay_recorded_transplant(fused, past)["not_replayed"][0]["named_as"]
    wrong = {"transplant_arm": {"blended": True, "layers": {"0": {
        "parameters_named_by_expert": {1: "layers.0.mlp.experts.weight"}, "axis_named_by_expert": {1: 0},
        "tensors_written": {1: [1.0, 2.0]}}}}}
    assert "2 values, not the 9" in replay_recorded_transplant(fused, wrong)["not_replayed"][0]["named_as"]
    # A record that named no arm is not read as an arm that put back nothing.
    assert "no transplant" in replay_recorded_transplant(fused, {})["read_as"]


def test_an_export_that_cannot_put_a_blended_tensor_back_is_not_the_recorded_edit():
    """The strengths cannot produce a blended tensor, so the shard path is read as reproducing the record only
    when it put the recorded tensors back (issue #136, review round 3)."""
    from ablator import cli

    loaded = {"model": "test/fixture-base", "resolved_revision": "abc"}
    record = {**loaded, "transplant_arm": {"blended": True, "layers": {"0": {"blended": True}}}}
    assert cli.reproduced_recorded_edit(record, {}, 1, loaded, [], path="export",
                                        transplant_written=False) is False
    assert cli.reproduced_recorded_edit(record, {}, 1, loaded, [], path="export",
                                        transplant_written=True) is True
    # A record that named no arm is read as the strengths the record puts, not as an arm that wrote nothing.
    assert cli.reproduced_recorded_edit({**loaded}, {}, 1, loaded, [], path="export") is True
    assert cli.reproduced_recorded_edit({**loaded, "transplant_arm": {"blended": False, "layers": {}}}, {}, 1,
                                        loaded, [], path="export", transplant_written=False) is True
    # A tensor the path could not put back is not the edit the record describes, whatever the sizes say.
    assert cli.reproduced_recorded_edit(record, {}, 1, loaded, [], path="reconstruction",
                                        transplant_written=False) is False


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
    assert record["blended"] is False and "not a row read as blended by a change of zero" in record["read_as"]

    # A run that named no arm on the transplant is not read as an arm that classified nothing: the arm can be run
    # alone or with the projection, and the record names which one ran (issue #136).
    named_no_arm = apply_transplant(model, None, None, scale_record={})
    assert named_no_arm["blended"] is False and "named no arm on the transplant" in named_no_arm["read_as"]
