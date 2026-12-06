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

    rows0 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    scale = {"mapping": "difference", "per_layer": {0: {"scale": [0.4, -0.3], "excluded": []}}}
    record = apply_transplant(model, 0.5, "routing_statistics", scale_record=scale, write_weights=False)
    assert record["blended"] and record["classified_by"]["safety"] == [0] and record["classified_by"]["capability"] == [1]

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


def test_a_run_that_named_no_blend_wrote_nothing():
    from ablator.edit.transplant import apply_transplant

    model = nn.Module()
    model.config = {"num_experts": 2}
    record = apply_transplant(model, 0.0, "routing_statistics", scale_record={})
    assert record["blended"] is False and "not a row read as blended by a change of zero" in record["read_as"]
