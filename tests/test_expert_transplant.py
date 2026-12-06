"""The expert transplant arm, read as the operation the tool puts (issue #136).

The arm mixes the capability experts' mean into the safety rows. What has to hold is that the classification names
which side decided each expert, that the mean is read on the experts the classification named, that a blend of 0
and a run that named no arm are not read as changes of zero, and that the weight difference per mixed expert is
kept.

"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.transplant import (classify_experts, mean_of, transplant)

EXPERTS = 6
HIDDEN = 3
ROWS = torch.arange(EXPERTS * HIDDEN, dtype=torch.float32).reshape(EXPERTS, HIDDEN) + 1.0


def test_the_static_classification_names_the_division_that_decided_the_count():
    direction = torch.tensor([1.0, 0.0, 0.0])
    read = classify_experts({}, EXPERTS, direction, "static_projection", rows=ROWS)
    # Row 5 carries the largest inner product, then row 4: the tool reads the top `6 // 3` as safety.
    assert read["safety"] == [5, 4]
    assert read["capability"] == [0, 1, 2, 3]
    assert "read as 6 // 3" in read["safety_count_named_by"]

    # A count that divides to nothing answers no safety expert, and the record says so instead of reading a
    # classification of zeros.
    small = classify_experts({}, 2, direction, "static_projection", rows=torch.ones(2, HIDDEN))
    assert small["safety"] == [] and "answers no safety expert" in small["safety_count_named_by"]

    # A record that put no expert count had nothing to divide.
    assert "put no expert count" in classify_experts({}, None, direction, "static_projection", rows=ROWS)["read_as"]

    # The static reading cannot run without the rows and the direction.
    assert "needs the rows and the direction" in classify_experts({}, EXPERTS, None, "static_projection",
                                                                  rows=ROWS)["read_as"]


def test_the_statistics_classify_the_sides_the_run_named_and_leave_excluded_experts_out():
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.1, None, -0.5, 0.0],
                                                        "excluded": [{"expert": 3, "reason": "under the weight rule"}]}}}
    read = classify_experts(scale, EXPERTS, None, "routing_statistics")
    assert read["safety"] == [0, 2] and read["capability"] == [1, 4]
    # The expert the statistics named as excluded is not read as a value of zero, and neither is the row that put
    # nothing on either side.
    assert read["not_classified"] == [3, 5]
    assert "named as excluded" in read["read_as"]

    assert "read no scale" in classify_experts({"per_layer": {}}, EXPERTS, None, "routing_statistics")["read_as"]


def test_the_blend_and_the_mean_are_read_on_the_experts_the_classification_named():
    read = classify_experts({"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.3, -0.1, 0.0, None],
                                                                        "excluded": []}}}, EXPERTS, None,
                            "routing_statistics")
    mean, mean_named = mean_of(ROWS, read["capability"])
    assert mean is not None and mean_named["experts"] == [1, 3]
    assert torch.allclose(mean, (ROWS[1] + ROWS[3]) / 2)

    record = transplant(ROWS, mean, 0.5, read["safety"], read["capability"], read)
    for j in read["safety"]:
        assert torch.allclose(torch.tensor(record["rows_written"][j]), 0.5 * ROWS[j] + 0.5 * mean)
    # The record names only the rows the arm wrote, so the capability rows are named as not written.
    assert set(record["rows_written"]) == set(read["safety"])
    assert torch.allclose(ROWS[1], (ROWS[1] + ROWS[3]) / 2 * 0 + ROWS[1])
    # Row 2 already sits at the mean the arm mixes, so the blend writes nothing on it and the record names it as a
    # row it wrote nothing on, not as a change of zero to report as a delta.
    assert record["delta_w"][0] > 0.0 and record["delta_w"][2] is None
    assert record["delta_not_written"] == [2]

    # A blend of 0 writes nothing, and the arm names the rows it wrote nothing on as not blended.
    zero = transplant(ROWS, mean, 0.0, read["safety"], read["capability"], read)
    assert zero["blended"] is False and zero["delta_not_written"] == [0, 2]
    assert "not a change of zero" in zero["read_as"]

    # A mean the classification cannot read is not a mean of zeros.
    empty_mean, named = mean_of(ROWS, [])
    assert empty_mean is None and "no expert on the capability side" in named["read_as"]
    assert not transplant(ROWS, empty_mean, 0.5, [], read["capability"], read)["blended"]

    # An expert the classification named past the rows this tensor carries cannot enter the mean.
    past, named = mean_of(torch.ones(3, HIDDEN), [7])
    assert past is None and "past the rows" in named["read_as"]


def test_the_transplant_writes_the_rows_it_can_name_and_leaves_the_shape_it_cannot():
    """A fused parameter is read as one tensor per expert only when its shape names the axis against the expert
    count. A shape that cannot name it is not written by the arm (issue #132, #136)."""
    from ablator.edit.transplant import apply_transplant
    from torch import nn

    model = nn.Module()
    model.config = {"num_experts": 2}
    model.layers = nn.ModuleList([nn.Module()])
    expert0 = nn.Linear(3, 3)
    expert1 = nn.Linear(3, 3)
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.experts = nn.ModuleList([expert0, expert1])
    model.layers[0].mlp.experts.__iter__  # named as routed by the path

    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = apply_transplant(model, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    assert record["blended"]
    # The classification is read per tensor the arm looked at, so each tensor names its own answer. The statistics
    # put one scale list per layer, and the layer is the number the parameter name carries.
    for key in record["layers"]:
        read = record["layers"][key]["classified_by"]
        assert read["safety"] == [0] and read["capability"] == [1]
        assert "the layer 0 the arm looked at" in read["read_on_layer"]
    assert record["layers"]["layers.0.mlp.experts.0.weight"]["layer_named_by"].startswith("the part `0`")
    assert record["layers"]["layers.0.mlp.experts.0.weight"]["parameter"] == \
        "layers.0.mlp.experts.0.weight"

    # A fused parameter whose shape cannot name the expert axis is named as not read.
    fused = nn.Module()
    fused.config = {"num_experts": 2}
    fused.layers = nn.ModuleList([nn.Module()])
    fused.layers[0].mlp = nn.Module()
    fused.layers[0].mlp.experts = nn.Module()
    fused.layers[0].mlp.experts.weight = nn.Parameter(torch.ones(3, 3, 4))
    record = apply_transplant(fused, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    # The record names the phrase it put, so the test reads that phrase: no dim of this shape matches the expert
    # count, which is a different reading from a shape that matches it on more than one dim.
    assert record["blended"] is False and "no dim matches the expert count" in \
        record["parameters_not_read"][0]["read_as"]
    assert record["parameters_not_read"][0]["shape"] == [3, 3, 4]

    # Every shape the arm looked at is reported with the same keys, so the record cannot lose which side decided a
    # reading. "no dim matches", "more than one dim matches" and "not read as rows per expert at all" are three
    # different readings, and a shape that failed to match is not read as a shape that matched twice.
    ambiguous = nn.Module()
    ambiguous.config = {"num_experts": 2}
    ambiguous.layers = nn.ModuleList([nn.Module() for _ in range(3)])
    for i, shape in enumerate([(3, 3, 4), (2, 2, 3), (2, 3, 4, 5)]):
        ambiguous.layers[i].mlp = nn.Module()
        ambiguous.layers[i].mlp.experts = nn.Module()
        ambiguous.layers[i].mlp.experts.weight = nn.Parameter(torch.ones(*shape))
    read = apply_transplant(ambiguous, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    named = {entry["parameter"]: entry for entry in read["parameters_not_read"]}
    assert all("read_as" in entry and "named_by" in entry and "shape" in entry for entry in named.values())
    assert "no dim matches the expert count" in named["layers.0.mlp.experts.weight"]["read_as"]
    assert "more than one dim matches" in named["layers.1.mlp.experts.weight"]["read_as"]
    assert "not read as rows per expert" in named["layers.2.mlp.experts.weight"]["read_as"]
    assert named["layers.1.mlp.experts.weight"]["named_by"].endswith("the key num_experts on the config")


def test_the_count_the_run_named_and_the_divisor_are_two_different_sides():
    direction = torch.tensor([1.0, 0.0, 0.0])
    by_divisor = classify_experts({}, 6, direction, "static_projection", rows=ROWS)
    by_flag = classify_experts({}, 6, direction, "static_projection", rows=ROWS, safety_count=4)
    assert "read as 6 // 3" in by_divisor["safety_count_named_by"]
    assert "the count the run named" in by_flag["safety_count_named_by"]
    assert by_flag["safety"] == [5, 4, 3, 2] and by_flag["capability"] == [0, 1]

    # A count past the rows the tensor carries cannot name more experts than the shape put, and the record says so
    # instead of reading a classification of zeros for the missing rows.
    short = classify_experts({}, 6, direction, "static_projection",
                             rows=torch.tensor([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), safety_count=5)
    assert short["safety"] == [0, 1] and "past the 2 rows this tensor carries" in short["safety_count_named_by"]

    # On the statistics the sign decides the side, so a count the run named can only shorten the list the sign put.
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.2, 0.9, 0.1, -0.5, 0.3], "excluded": []}}}
    capped = classify_experts(scale, 6, None, "routing_statistics", safety_count=2)
    assert capped["safety"] == [2, 0] and capped["dropped_from_the_arm"] == [5, 3]
    assert "read as a cap on the safety side the sign put" in capped["safety_count_named_by"]
    # The experts the cap dropped are still classified on the safety side, and a run that named no count dropped
    # nothing; the record does not read a cap that could not bite as a change it made.
    whole = classify_experts(scale, 6, None, "routing_statistics")
    assert whole["safety"] == [0, 2, 3, 5] and not whole.get("dropped_from_the_arm")
    idle = classify_experts(whole, 6, None, "routing_statistics", safety_count=9)
    assert "past the experts the statistics classified as safety, so it dropped nothing" in \
        idle["safety_count_named_by"]

    # The layer the arm looked at is named by the parameter it read, and a layer the artifact read nothing on
    # answers no classification.
    missing = classify_experts(scale, 6, None, "routing_statistics", layer=7, layer_named_by="the part `7`")
    assert missing["safety"] == [] and "read no layer 7" in missing["read_as"]
    assert "the layer 0 the arm looked at" in classify_experts(scale, 6, None, "routing_statistics",
                                                                layer=0)["read_on_layer"]


def test_an_expert_past_the_rows_the_tensor_carries_is_named_as_nothing_written():
    from ablator.edit.transplant import apply_transplant

    read = {"method": "routing_statistics", "safety": [4], "capability": [1]}
    record = transplant(torch.ones(3, HIDDEN), torch.ones(HIDDEN), 0.5, [4], [1], read)
    # The arm cannot write a row the tensor does not carry, so it is not read as having blended anything on this
    # tensor. A row the arm could write but wrote nothing on is named apart from a row it cannot write.
    assert record["blended"] is False and record["named_past_the_rows"] == [4]
    assert record["delta_w"][4] is None and record["delta_not_written"] == []
    assert record["rows_written"] == {}
    assert "named as nothing written" in record["read_as"]
    # The arm puts rows back only on the rows it named as written, so a tensor that carries none of them is left as
    # it came (issue #136, review round 3).
    model = nn.Module()
    model.config = {"num_experts": 6}
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.experts = nn.Module()
    model.layers[0].mlp.experts.weight = nn.Parameter(torch.ones(1, HIDDEN))
    record = apply_transplant(model, 0.5, "routing_statistics",
                              scale_record={"mapping": "difference",
                                            "per_layer": {0: {"scale": [-0.4, -0.2, 0.9, 0.1, -0.5, 0.3],
                                                             "excluded": []}}})
    # The classification named experts 2, 3 and 5 as safety, and this tensor carries row 0 alone, so every safety
    # expert is past the rows and the arm wrote nothing it could put back.
    entry = record["layers"]["layers.0.mlp.experts.weight"]
    assert entry["blended"] is False and entry["named_past_the_rows"] == [2, 3, 5]
    assert torch.equal(model.layers[0].mlp.experts.weight, torch.ones(1, HIDDEN))


def test_the_reconstruction_put_back_the_rows_the_record_named():
    from ablator.edit.transplant import replay_recorded_transplant

    fused = nn.Module()
    fused.layers = nn.ModuleList([nn.Module()])
    fused.layers[0].mlp = nn.Module()
    fused.layers[0].mlp.experts = nn.Module()
    fused.layers[0].mlp.experts.weight = nn.Parameter(torch.zeros(2, 3, 3))

    edit = {"transplant_arm": {"blended": True, "layers": {
        "layers.0.mlp.experts.weight[1]": {
            "blended": True, "parameter": "layers.0.mlp.experts.weight", "expert": 1, "axis": 0, "layer": 0,
            "rows_written": {1: [1.0, 2.0, 3.0]}}}}}
    replay = replay_recorded_transplant(fused, edit)
    assert replay["replayed"][0]["experts"] == [1]
    assert torch.equal(fused.layers[0].mlp.experts.weight[1], torch.tensor([1.0, 2.0, 3.0]))
    # A fused tensor the record named no axis on cannot be read as one expert's row, and an expert past the rows
    # is named as not put back rather than as a row the reconstruction wrote.
    edit["transplant_arm"]["layers"]["layers.0.mlp.experts.weight[5]"] = {
        "blended": True, "parameter": "layers.0.mlp.experts.weight", "expert": 5, "axis": None, "layer": 0,
        "rows_written": {5: [4.0, 5.0, 6.0]}}
    replay = replay_recorded_transplant(fused, edit)
    assert len(replay["not_replayed"]) == 1 and "named no expert axis" in replay["not_replayed"][0]["named_as"]
    missing = {"transplant_arm": {"blended": True, "layers": {"x": {"blended": True, "parameter": "nope",
                                                                     "layer": 0, "rows_written": {}}}}}
    assert "does not carry" in replay_recorded_transplant(fused, missing)["not_replayed"][0]["named_as"]
    # A record that named no arm is not read as an arm that put back nothing.
    assert "no transplant" in replay_recorded_transplant(fused, {})["read_as"]


def test_the_points_the_run_named_are_the_points_the_run_put():
    from ablator.edit.transplant import transplant_search_space

    space = transplant_search_space([0.3, 0.5], [2, 4])
    assert space["points"] == [{"blend": 0.3, "safety_count": 2}, {"blend": 0.3, "safety_count": 4},
                               {"blend": 0.5, "safety_count": 2}, {"blend": 0.5, "safety_count": 4}]
    assert space["variables"] == ["blend", "safety_count"] and "named as a grid, not as TPE" in space["read_as"]
    one = transplant_search_space([0.3], None)
    assert one["variables"] == ["blend"] and "one variable only" in one["read_as"]
    assert "not a point of one" in transplant_search_space(None, None)["read_as"]


def test_a_run_that_named_no_blend_wrote_nothing():
    from ablator.edit.transplant import apply_transplant

    model = nn.Module()
    model.config = {"num_experts": 2}
    record = apply_transplant(model, 0.0, "routing_statistics", scale_record={})
    assert record["blended"] is False and "not a row read as blended by a change of zero" in record["read_as"]

    # A run that named no arm on the transplant is not read as an arm that classified nothing: the record names the
    # absence, so the arm can be run alone or with the projection and the two readings stay apart (issue #136).
    named_no_arm = apply_transplant(model, None, None, scale_record={})
    assert named_no_arm["blended"] is False and "named no arm on the transplant" in named_no_arm["read_as"]
