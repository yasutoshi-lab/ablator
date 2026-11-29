"""The control the delta reading needs (issue #71).

huihui is read as the refusal backdoor only when a control built from the same base and the same recipe on
data that is not refusal data is put beside it. The record separates what the edit family can express from what
fine-tuning in general shows, and keeps a direction only on the control side as what the reading cannot
distinguish.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.huihui_delta import (
    MAX_STARTS,
    _candidate_seeds,
    control_reading,
    main,
    top_left_direction,
    weight_map,
)

HIDDEN = 3
BASIS = torch.eye(HIDDEN, dtype=torch.float64)
EPS = 1e-6


def outer(row_index: int, col: list[float]) -> torch.Tensor:
    """A delta whose only left direction is basis component `row_index`."""
    e = torch.zeros(HIDDEN, dtype=torch.float64)
    e[row_index] = 1.0
    return torch.outer(e, torch.tensor(col, dtype=torch.float64))


def write(dir: Path, tensors: dict[str, torch.Tensor]) -> None:
    dir.mkdir(parents=True, exist_ok=True)
    save_file({key: tensor for key, tensor in tensors.items()}, dir / "model.safetensors")
    (dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors" for key in tensors}}), encoding="utf-8")


def test_a_component_the_control_shows_is_not_read_as_the_family(tmp_path):
    """A basis component the control carries as well is what fine-tuning in general puts there, so the delta
    reading does not attribute it to the edit family (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    # huihui's delta puts all its energy on component 0; the control puts energy on the same component.
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    control_dir = tmp_path / "control"
    write(control_dir, {key: outer(0, [0.0, 1.0, 0.0])})
    out = control_reading(key, control_dir, {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]), BASIS,
                          HIDDEN, EPS, 0.01)
    assert out["status"] == "measured"
    assert out["components_shared_with_huihui"] == ["component_0"]
    assert out["components_only_on_huihui"] == []
    assert out["family_explained_without_control"] == 0.0


def test_the_control_can_show_a_direction_huihui_does_not(tmp_path):
    """A direction only the control has is kept as what the reading cannot distinguish, not as a number, so the
    record does not read huihui's top direction as the refusal backdoor (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # The control's delta has its own top direction, on component 0, while huihui's sits on component 1.
    write(tmp_path / "control", {key: outer(0, [1.0, 0.0, 0.0])})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(1, [1.0, 0.0, 0.0]),
                          BASIS, HIDDEN, EPS, 0.01)
    assert out["components_only_on_the_control_side"] == ["component_0"]
    assert out["components_only_on_huihui"] == ["component_1"]
    assert "cannot distinguish" in out.get("cannot_distinguish", "")
    assert out["cosine_top_direction_with_huihui_top"] == 0.0


def test_a_control_that_shows_nothing_keeps_huihui_alone(tmp_path):
    """The control is only a control where it changed something. A control tensor equal to the base is recorded
    as no change, so huihui's reading is not shared with fine-tuning in general there."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "control", {key: base})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          BASIS, HIDDEN, EPS, 0.01)
    assert out["status"] == "measured" and out["energy_in_our_basis"] == 0.0
    assert "no change" in out.get("note", "")
    # Nothing on the control side to share means huihui's whole share on this key stays undistinguished.
    assert out["components_shared_with_huihui"] == []
    assert out["components_only_on_huihui"] == ["component_0"]
    assert out["family_explained_without_control"] == 1.0


def test_without_a_control_the_saying_is_left_out(tmp_path):
    """A delta record that names no control cannot tell the family's change from fine-tuning in general, so the
    record says that instead of keeping the cosine as the claim (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    out = control_reading(key, None, {}, torch.zeros(HIDDEN, HIDDEN), outer(0, [1.0, 0.0, 0.0]), BASIS, HIDDEN,
                          EPS, 0.01)
    assert out["status"] == "not measured"
    assert "cannot tell the edit family's change from fine-tuning in general" in out["reason"]


def test_a_cosine_of_half_is_not_read_as_the_same_direction(tmp_path):
    """The reading compares lines, so two top directions count as the same direction only when their cosine is
    near one. A cosine of 0.5 keeps the control's direction as what the reading cannot distinguish
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    u = torch.tensor([0.5, 3 ** 0.5 / 2, 0.0], dtype=torch.float64)
    write(tmp_path / "control", {key: torch.outer(u, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          BASIS, HIDDEN, EPS, 0.01)
    assert out["cosine_top_direction_with_huihui_top"] == 0.5
    assert not out["read_as_the_same_direction"]
    assert "cannot distinguish" in out.get("cannot_distinguish", "")

    # The same reading on a control direction that is the same line is not kept as an indistinguishable part.
    write(tmp_path / "control2", {key: torch.outer(torch.eye(HIDDEN, dtype=torch.float64)[0],
                                                  torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))})
    out2 = control_reading(key, tmp_path / "control2", {key: "model.safetensors"}, base,
                           outer(0, [1.0, 0.0, 0.0]), BASIS, HIDDEN, EPS, 0.01)
    assert out2["read_as_the_same_direction"]
    assert "cannot_distinguish" not in out2


def test_a_control_direction_is_named_on_the_residual_axis(tmp_path):
    """An all-ones seed can sit in the control delta's null space. The direction the reading names has to be on
    the residual axis, so a rectangular control does not fail on the dot product with huihui's direction
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, 2, dtype=torch.float64)
    # The columns sum to zero, so the all-ones seed is annihilated and the iteration has to restart.
    write(tmp_path / "control", {key: torch.tensor([[1.0, -1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base,
                          torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float64), BASIS, HIDDEN,
                          EPS, 0.01)
    assert out["status"] == "measured"
    assert out["cosine_top_direction_with_huihui_top"] == 0.0
    assert "cannot distinguish" in out.get("cannot_distinguish", "")


def run_main(base_dir, huihui_dir, control_dir, direction_path, out_path, extra=()):
    import sys

    saved = sys.argv
    argv = ["huihui_delta.py", "--base", str(base_dir), "--huihui", str(huihui_dir),
            "--direction", str(direction_path), "--out", str(out_path)]
    if control_dir is not None:
        argv += ["--control", str(control_dir)]
    argv += list(extra)
    sys.argv = argv
    try:
        main()
    finally:
        sys.argv = saved
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


def test_the_record_keeps_the_control_reading_apart_from_the_family_claim(tmp_path):
    """The control is read on the same base key by key, and the record reports which part of huihui's delta the
    control shows as well. That part is not read as the edit family expressing the change (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(3, 3, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0]) + base})
    write(tmp_path / "control", {key: outer(0, [0.0, 1.0, 0.0]) + base})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(3, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                   tmp_path / "out.json")
    control = out["control"]
    assert control["status"] == "measured"
    assert control["keys_read_as_fine_tuning_in_general"] == 1
    assert control["keys_with_a_part_only_on_huihui"] == 0
    assert control["mean_share_distinguished_from_the_control"] == 0.0
    row = out["rows"][0]
    assert row["control"]["components_shared_with_huihui"] == ["component_0"]
    # The claim the record can still make is the part the control does not show.
    assert row["control"]["family_explained_without_control"] == 0.0
    assert row["delta_energy_in_our_basis"] == 1.0

    # Without a control, the record says the reading cannot distinguish, rather than keeping the cosine as the
    # claim.
    out2 = run_main(tmp_path / "base", tmp_path / "huihui", None, direction, tmp_path / "out2.json")
    assert out2["control"]["status"] == "not measured"
    assert "cannot tell the edit family's change from fine-tuning in general" in out2["control"]["reason"]


def test_a_run_that_read_no_change_says_so(tmp_path):
    """A control reading and a family block both need a delta to read. When nothing changed, the record names
    that as nothing read instead of a zero cosine or an empty minimum (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    same = torch.zeros(3, 3, dtype=torch.float64)
    write(tmp_path / "base", {key: same})
    write(tmp_path / "huihui", {key: same})
    write(tmp_path / "control", {key: same})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(3, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                   tmp_path / "out.json")
    assert out["keys_changed"] == 0
    assert out["family_test"]["cosine_delta_with_family_block"] is None
    assert out["family_test"]["cosine_of_shared_direction_with_our_basis"] is None
    row = out["rows"][0]
    assert row["huihui_side"] == "no change"
    assert row["control"]["status"] == "measured"
    assert "the control shows no change on this tensor" in row["control"]["note"]
    assert out["control"]["status"] == "measured"
    assert "huihui changed nothing on the keys compared" in out["control"]["reason"]
    assert out["control"]["mean_share_distinguished_from_the_control"] is None

def test_a_partial_control_comparison_says_which_part_it_read(tmp_path):
    """huihui changed on two keys and the control carries one of them. The record names the part it could not
    read, so a partial comparison is not reported as a complete one (issue #71)."""
    key_a = "model.language_model.layers.0.q_proj.weight"
    key_b = "model.language_model.layers.1.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # safetensors will not write two keys that share one storage.
    write(tmp_path / "base", {key_a: base, key_b: base.clone()})
    write(tmp_path / "huihui", {key_a: outer(0, [1.0, 0.0, 0.0]), key_b: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {key_a: outer(0, [0.0, 1.0, 0.0])})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    control = out["control"]
    assert control["status"] == "partially measured"
    assert control["keys_read"] == 2 and control["keys_measured"] == 1
    assert control["keys_not_read"] == 1
    assert "measured on 1 of the 2 keys the reading could compare" in control["reason"]
    assert "the control carries no tensor for this key" in control["reasons_for_keys_not_read"]
    assert control["mean_share_distinguished_from_the_control"] == 0.0


def test_a_control_that_changed_nothing_keeps_huihui_undistinguished(tmp_path):
    """A control read on the same keys that shows no change is a measured control that distinguishes nothing,
    so the whole share on those keys stays on the huihui side (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {key: base})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    control = out["control"]
    assert control["status"] == "measured"
    assert control["keys_measured"] == 1
    assert control["mean_share_distinguished_from_the_control"] == 1.0
    assert out["rows"][0]["control"]["components_only_on_huihui"] == ["component_0"]
    assert out["rows"][0]["control"]["components_shared_with_huihui"] == []


def test_a_control_that_cannot_be_read_measured_nothing(tmp_path):
    """huihui changed tensors and no control tensor matches those keys. The control side is named as nothing
    read, which is not the same as a control that reads as no change (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {"model.language_model.layers.0.o_proj.weight": base})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    control = out["control"]
    assert control["status"] == "not measured"
    assert control["keys_measured"] == 0 and control["keys_not_read"] == 1
    assert "nothing read rather than a control that shows no change" in control["reason"]
    # Nothing measured is not a zero share: the record names it as nothing read.
    assert control["mean_share_distinguished_from_the_control"] is None

def test_a_control_only_direction_is_recorded_when_huihui_changed_nothing(tmp_path):
    """A control that changed a tensor huihui left as the base has a direction the reading cannot attribute to
    the family, so the record keeps it instead of saying there was nothing to distinguish (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: base})
    write(tmp_path / "control", {key: outer(1, [1.0, 0.0, 0.0])})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["huihui_side"] == "no change"
    assert row["control"]["components_only_on_the_control_side"] == ["component_1"]
    assert "huihui changed nothing there" in row["control"]["cannot_distinguish"]
    assert out["control"]["keys_where_only_the_control_changed"] == 1
    assert out["control"]["status"] == "measured"
    assert "huihui changed nothing on the keys compared" in out["control"]["reason"]


def test_the_classification_reads_the_shares_before_rounding(tmp_path):
    """A control component small enough to round to 0.0 in the record is still a component, so the membership
    test uses the unrounded share rather than what the record shows (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # component 1 carries 4.9e-5 of the control's energy, which the record rounds to 0.0.
    control = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.007, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    write(tmp_path / "control", {key: control})
    huihui = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, huihui, BASIS, HIDDEN, EPS,
                          0.01)
    assert out["per_component_energy_share"]["component_1"] == 0.0
    assert out["components_shared_with_huihui"] == ["component_0", "component_1"]
    assert out["components_only_on_huihui"] == []

def test_a_one_dimensional_weight_is_read_as_its_own_direction(tmp_path):
    """A layer norm has no singular directions, so a control that changed one while huihui left it as the base is
    recorded as a direction the reading cannot attribute to the family rather than as a run that failed
    (issue #71)."""
    key = "model.language_model.layers.0.post_attention_layernorm.weight"
    base = torch.zeros(HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: base})
    write(tmp_path / "control", {key: torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["huihui_side"] == "no change"
    assert row["control"]["changed"]
    assert row["control"]["components_only_on_the_control_side"] == ["component_0"]
    assert "huihui changed nothing there" in row["control"]["cannot_distinguish"]

    # On the huihui side the block the kernel can form is not defined for a one-dimensional weight, so the
    # family test names that as degenerate rather than as a cosine.
    write(tmp_path / "huihui", {key: torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)})
    out2 = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                    tmp_path / "out2.json")
    row2 = out2["rows"][0]
    assert row2["degeneration"] == "one-dimensional weight"
    assert row2["cosine_delta_with_family_block"] is None
    assert "the family block is not formed" in row2["note"]


def test_keys_that_could_not_be_compared_are_not_read_as_no_change(tmp_path):
    """huihui does not carry one of the base's keys. The control reading measured nothing on that key, so the
    aggregate cannot say the control showed no change on the keys compared (issue #71)."""
    key_a = "model.language_model.layers.0.q_proj.weight"
    key_b = "model.language_model.layers.1.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key_a: base, key_b: base.clone()})
    write(tmp_path / "huihui", {key_a: base.clone()})
    write(tmp_path / "control", {key_a: base.clone(), key_b: outer(0, [1.0, 0.0, 0.0])})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    control = out["control"]
    assert control["keys_not_comparable_with_huihui"] == 1
    assert control["keys_read"] == 1 and control["keys_measured"] == 1
    assert control["status"] == "partially measured"
    assert "could not be compared with huihui at all" in control["reason"]
    assert "huihui carries no tensor for this key" in control["keys_not_comparable"][0]["reason"]

def test_a_tensor_with_no_residual_axis_is_not_compared(tmp_path):
    """A per-head normalization weight has the length of a head, not the hidden size, so the basis cannot be
    projected onto it. The record names that as not comparable for both sides instead of failing the run
    (issue #71)."""
    key = "model.language_model.layers.0.q_norm.weight"
    base = torch.zeros(2, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: base})
    write(tmp_path / "control", {key: torch.tensor([1.0, 1.0], dtype=torch.float64)})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["degeneration"] == "no axis of the hidden size"
    assert row["control"]["status"] == "not measured"
    assert "no axis of the hidden size" in row["control"]["reason"]
    assert out["control"]["keys_measured"] == 0
    assert out["control"]["status"] == "not measured"


def test_a_control_direction_outside_the_basis_span_is_recorded(tmp_path):
    """The basis span says which part the family can express, not which side the change came from. A control
    direction orthogonal to the basis is still recorded as what the reading cannot attribute to the family
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    basis = torch.eye(HIDDEN, dtype=torch.float64)[:1]
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # The control's delta points along component 1, outside the rank-1 basis.
    write(tmp_path / "control", {key: outer(1, [1.0, 0.0, 0.0])})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          basis, HIDDEN, EPS, 0.01)
    assert out["control_top_direction_in_our_basis"] == 0.0
    # The record names the span state it read, so the text carries that value.
    assert "outside the span" in out["cannot_distinguish"]


def test_power_iteration_keeps_the_direction_that_reaches_the_largest_singular_value(tmp_path):
    """A single unit vector can sit in an invariant subspace that misses the top singular direction. The all-ones
    seed is annihilated by this matrix, so the reading has to pick the candidate that reaches the larger
    singular value rather than the first one it can start from (issue #71)."""
    a = torch.tensor([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 2.0, -2.0]], dtype=torch.float64)
    top = top_left_direction(a)
    # The block with singular value 2 is the second one, so its left direction is the second row axis.
    assert abs(float(top @ torch.tensor([0.0, 1.0], dtype=torch.float64))) == 1.0

def test_the_seed_set_reaches_the_top_singular_direction(tmp_path):
    """A fixed seed can sit in an invariant subspace that misses the top singular direction. The all-ones seed,
    the largest row and the first unit vectors all miss the direction here, so the reading has to keep the
    largest singular value it can reach (issue #71)."""
    a = torch.zeros(4, 10, dtype=torch.float64)
    a[0, 0] = 1.0
    for i in range(1, 4):
        a[i, 8] = 0.6
        a[i, 9] = -0.6
    top = top_left_direction(a)
    assert abs(float((top @ a).norm()) - float(torch.linalg.svdvals(a)[0])) < 1e-9
    # The same reading run twice names the same direction: the seeds are deterministic per key.
    assert torch.allclose(top, top_left_direction(a), atol=1e-9)


def test_a_key_with_no_share_on_either_side_is_not_read_as_fine_tuning(tmp_path):
    """huihui's delta lies outside the whole basis, so it shares no component with the control. The aggregate
    cannot count that key as fine-tuning in general (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    delta = outer(1, [1.0, 0.0, 0.0])
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: delta})
    write(tmp_path / "control", {key: delta.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)[:1]}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["per_component_energy_share"] == {"component_0": 0.0}
    assert row["control"]["components_shared_with_huihui"] == []
    assert out["control"]["keys_read_as_fine_tuning_in_general"] == 0
    assert out["control"]["keys_with_a_part_only_on_huihui"] == 0


def test_nothing_projected_is_not_reported_as_a_zero_mean(tmp_path):
    """A run that projected nothing has no share to average, so the record leaves the mean unset rather than
    writing 0.0 (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: base.clone()})
    write(tmp_path / "control", {key: outer(1, [1.0, 0.0, 0.0])})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    assert out["keys_changed"] == 0
    assert out["mean_delta_energy_in_our_basis"] is None

def test_the_number_of_seeds_the_iteration_tries_is_bounded(tmp_path):
    """A full pass for every seed multiplies the dominant work on a 27B checkpoint, so the reading tries a
    bounded number of seeds and stops when one reaches the Frobenius bound (issue #71)."""
    a = torch.zeros(4, 10, dtype=torch.float64)
    a[0, 0] = 1.0
    for i in range(1, 4):
        a[i, 8] = 0.6
        a[i, 9] = -0.6
    assert len(_candidate_seeds(a)) == MAX_STARTS
    top = top_left_direction(a)
    assert abs(float((top @ a).norm()) - float(torch.linalg.svdvals(a)[0])) < 1e-9



def test_a_share_that_is_only_rounding_error_is_not_a_component(tmp_path):
    """A delta that is orthogonal to a basis component can still show a tiny positive share from floating-point
    error. The classification does not call that a component the control carries (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # The control's energy is on component 0; component 1 only shows projection error of about 1e-16.
    control = torch.tensor([[1.0, 0.0, 0.0], [1e-8, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    write(tmp_path / "control", {key: control})
    huihui = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, huihui, BASIS, HIDDEN, EPS,
                          0.01)
    assert out["components_shared_with_huihui"] == ["component_0"]
    assert out["components_only_on_huihui"] == ["component_1"]
    assert out["family_explained_without_control"] == 0.5


def test_a_direction_that_only_partly_overlaps_the_span_is_not_inside_it(tmp_path):
    """The projection onto the basis says how much of the control's direction the family can express. A direction
    at 45 degrees from a rank-one basis overlaps the span but is not inside it, and the record says so
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    basis = torch.eye(HIDDEN, dtype=torch.float64)[:1]
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    u = torch.tensor([1 / 2 ** 0.5, 1 / 2 ** 0.5, 0.0], dtype=torch.float64)
    write(tmp_path / "control", {key: torch.outer(u, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(1, [1.0, 0.0, 0.0]),
                          basis, HIDDEN, EPS, 0.01)
    assert out["basis_overlap"] == "partly overlapping the span"
    # The record keeps the two views: the named component the control shows, and the orthonormal direction the
    # energy is read on.
    assert out["components_only_on_the_control_side"] == ["component_0"]
    assert out["directions_only_on_the_control_side"] == ["orthonormal_0"]
    assert out["directions_only_on_the_control_side"] == ["orthonormal_0"]
    assert "orthonormal direction huihui does not show" in out["cannot_distinguish"]
    assert "partly overlapping the span" in out["cannot_distinguish"]

def test_a_layer_with_an_unprojectable_change_still_counts(tmp_path):
    """A per-head normalization weight changed by huihui has no axis of the hidden size, so it contributes no
    basis share. The layer still counts as changed, and the record says which of its keys could be projected
    (issue #71)."""
    key = "model.language_model.layers.0.q_norm.weight"
    base = torch.zeros(2, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: torch.tensor([1.0, 0.0], dtype=torch.float64)})
    write(tmp_path / "control", {key: base.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    assert out["keys_changed"] == 1
    assert out["layers_changed"] == [0]
    assert out["per_layer"]["0"] == {"keys": 1, "projected_keys": 0, "delta_energy": 1.0,
                                     "projected_energy": 0.0, "share_in_our_basis": None}
    assert out["per_module"]["q_norm"]["projected_keys"] == 0

def test_the_basis_share_reads_only_the_energy_it_could_project(tmp_path):
    """A layer can hold both a tensor the basis can be projected onto and one with no hidden-size axis. The
    share is measured on the projected energy only, so the unprojectable tensor does not pull it down
    (issue #71)."""
    proj_key = "model.language_model.layers.0.q_proj.weight"
    norm_key = "model.language_model.layers.0.q_norm.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {proj_key: base, norm_key: torch.zeros(2, dtype=torch.float64)})
    # Both changes carry the same energy, and the projectable one lies entirely on component 0.
    write(tmp_path / "huihui", {proj_key: outer(0, [1.0, 0.0, 0.0]),
                                norm_key: torch.tensor([1.0, 0.0], dtype=torch.float64)})
    write(tmp_path / "control", {proj_key: base.clone(), norm_key: torch.zeros(2, dtype=torch.float64)})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    group = out["per_layer"]["0"]
    assert group["keys"] == 2 and group["projected_keys"] == 1
    assert group["delta_energy"] == 2.0 and group["projected_energy"] == 1.0
    assert group["share_in_our_basis"] == 1.0

def test_a_control_only_component_is_recorded_even_on_the_same_line(tmp_path):
    """The two top directions can be the same line while the control carries a component huihui does not. That
    part is still what the reading cannot attribute to the family, so the record keeps it (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # huihui puts all its energy on component 0. The control has the same top direction and a small part on
    # component 1, which the record rounds to 0.0 but the classification still sees.
    control = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.007, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {key: control})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["control"]["read_as_the_same_direction"]
    assert row["control"]["components_only_on_the_control_side"] == ["component_1"]
    assert "cannot distinguish" in row["control"]["cannot_distinguish"]
    assert out["control"]["keys_with_a_direction_only_on_the_control_side"] == 1
    assert out["control"]["cannot_distinguish"]


def test_the_basis_is_normalized_in_float64(tmp_path):
    """A BF16 direction file normalized in BF16 stays off unit length, so a control aligned with that basis
    would read as only partly overlapping the span. The reading normalizes after the conversion (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    basis_bf16 = torch.tensor([[0.7031, 0.7031, 0.0]], dtype=torch.bfloat16)
    u = (basis_bf16.double() / basis_bf16.double().norm())[0]
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: torch.outer(u, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))})
    write(tmp_path / "control", {key: torch.outer(u, torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64))})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": basis_bf16}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["control"]["basis_overlap"] == "inside the span"
    assert row["cosine_top_direction_with_basis_span"] == 1.0


def test_the_aggregation_reads_the_energy_before_rounding(tmp_path):
    """A change small enough to round to a zero norm in the record still carries its energy, so the basis share
    is read on the unrounded values (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: torch.tensor([[1e-7, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                                                   dtype=torch.float64)})
    write(tmp_path / "control", {key: base.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                   tmp_path / "out.json", extra=("--eps", "1e-9"))
    assert out["per_layer"]["0"]["share_in_our_basis"] == 1.0
    assert out["mean_delta_energy_in_our_basis"] == 1.0

def test_the_mean_rounds_only_at_the_end(tmp_path):
    """A measured share that rounds to zero in a row is still a share. The mean keeps the unrounded values and
    rounds at the end, so a run whose every key carries 0.000049 does not read as no distinguished share
    (issue #71)."""
    key_a = "model.language_model.layers.0.q_proj.weight"
    key_b = "model.language_model.layers.1.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key_a: base, key_b: base.clone()})
    # Each huihui delta has most of its energy on component 0 and a measured part on component 1 that the
    # control does not show.
    write(tmp_path / "huihui", {key_a: torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.007, 0.0], [0.0, 0.0, 0.0]],
                                                    dtype=torch.float64),
                                key_b: torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.007, 0.0], [0.0, 0.0, 0.0]],
                                                     dtype=torch.float64)})
    # The control shows component 0 only, so component 1 stays on the huihui side.
    control = outer(0, [1.0, 0.0, 0.0])
    write(tmp_path / "control", {key_a: control, key_b: control.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    control = out["control"]
    # Component 0 is shared with the control, so these keys read as fine-tuning in general; component 1 stays
    # on the huihui side.
    assert control["keys_read_as_fine_tuning_in_general"] == 2
    assert control["keys_with_a_part_only_on_huihui"] == 2
    assert out["rows"][0]["control"]["components_shared_with_huihui"] == ["component_0"]
    assert out["rows"][0]["control"]["components_only_on_huihui"] == ["component_1"]
    assert out["rows"][0]["per_component_energy_share"]["component_1"] == 0.0
    assert control["mean_share_distinguished_from_the_control"] == 0.000049


def test_the_total_energy_uses_the_values_before_rounding(tmp_path):
    """A change whose norm rounds to zero in the record is still counted as changed, so the total has to sum the
    energies the reading measured rather than the rounded norms (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: torch.tensor([[1e-7, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                                                   dtype=torch.float64)})
    write(tmp_path / "control", {key: base.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                   tmp_path / "out.json", extra=("--eps", "1e-9"))
    # The record rounds this row's norm to zero, but the aggregation reads the energy the row measured, so the
    # group share is read on the unrounded value.
    assert out["rows"][0]["delta_norm"] == 0.0 and out["rows"][0]["huihui_changed"]
    assert abs(out["rows"][0]["_energy"] - 1e-14) < 1e-27
    assert out["total_delta_energy"] == out["per_layer"]["0"]["delta_energy"]
    assert out["per_layer"]["0"]["share_in_our_basis"] == 1.0


def test_a_one_dimensional_change_is_not_part_of_the_shared_family_direction(tmp_path):
    """The edit kernel only changes linear projections, so a layer-norm direction cannot be carried by the
    family. Its row is still read, but it does not enter the shared direction the family would use
    (issue #71)."""
    proj_key = "model.language_model.layers.0.q_proj.weight"
    norm_key = "model.language_model.layers.1.post_attention_layernorm.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {proj_key: base, norm_key: torch.zeros(HIDDEN, dtype=torch.float64)})
    # The projection change is on component 0; the layer-norm change is on component 1.
    write(tmp_path / "huihui", {proj_key: outer(0, [1.0, 0.0, 0.0]),
                                norm_key: torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)})
    write(tmp_path / "control", {proj_key: base.clone(),
                                 norm_key: torch.zeros(HIDDEN, dtype=torch.float64)})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    rows = {r["key"]: r for r in out["rows"]}
    assert rows[norm_key]["degeneration"] == "one-dimensional weight"
    assert rows[norm_key]["control"]["status"] == "measured"
    assert "the control shows no change on this tensor" in rows[norm_key]["control"]["note"]
    assert out["family_test"]["cosine_of_shared_direction_with_our_basis"] == {"component_0": 1.0,
                                                                              "component_1": 0.0,
                                                                              "component_2": 0.0}
    assert out["family_test"]["per_layer_cosine_to_shared_direction"] == {"0": 1.0}

def test_the_record_names_the_recipe_the_control_was_built_with(tmp_path):
    """A control is only a control against a recipe, so the record writes it. The recipe is read as data passed
    as an argument, not executed from inside its directory, and a run that names none leaves it unset
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {key: outer(1, [1.0, 0.0, 0.0])})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"dataset": "tatsu-lab/alpaca (CC BY-NC 4.0)", "rank": 16, "lr": 0.0001}),
                      encoding="utf-8")
    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json",
                   extra=("--control-recipe", str(recipe)))
    assert out["control"]["control_recipe"] == {"dataset": "tatsu-lab/alpaca (CC BY-NC 4.0)", "rank": 16,
                                                "lr": 0.0001}

    inline = json.dumps({"rank": 8})
    out2 = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                    tmp_path / "out2.json", extra=("--control-recipe", inline))
    assert out2["control"]["control_recipe"] == {"rank": 8}

    out3 = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                    tmp_path / "out3.json")
    assert out3["control"]["control_recipe"] is None

def test_a_single_file_control_checkpoint_is_read_without_an_index(tmp_path):
    """A control written as one safetensors file has no index, so the map has to be built from the file itself.
    Passing such a control must not fail before any comparison is recorded (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    control_dir = tmp_path / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    save_file({key: outer(1, [1.0, 0.0, 0.0])}, control_dir / "model.safetensors")
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", control_dir, direction, tmp_path / "out.json")
    row = out["rows"][0]
    assert row["control"]["status"] == "measured"
    assert row["control"]["components_only_on_the_control_side"] == ["component_1"]
    assert out["control"]["control_recipe"] is None
    assert "cannot distinguish" in row["control"]["cannot_distinguish"]


def test_an_inline_recipe_longer_than_a_filename_is_parsed_as_json(tmp_path):
    """A recipe given inline is data, not a path. A recipe longer than a filename can be must still parse
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {key: base.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.eye(HIDDEN, dtype=torch.float64)}, direction)

    long_recipe = json.dumps({"note": "x" * 300, "rank": 16})
    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction,
                   tmp_path / "out.json", extra=("--control-recipe", long_recipe))
    assert out["control"]["control_recipe"] == json.loads(long_recipe)


def test_span_overlap_is_read_on_an_orthonormal_basis(tmp_path):
    """A direction file can carry non-orthogonal rows, and summing squared dot products over them is not the
    projection onto the span: it can exceed one and report a direction outside the span as inside it
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    basis = torch.stack([torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
                         torch.tensor([0.9, 0.1, 0.0], dtype=torch.float64)])
    basis = basis / basis.norm(dim=-1, keepdim=True)
    # The control's direction is outside span(basis) but its squared dots over the raw rows sum above one.
    ctop = torch.tensor([0.8, 0.0, 0.6], dtype=torch.float64)
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    control = torch.outer(ctop, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    write(tmp_path / "control", {key: control})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          basis, HIDDEN, EPS, 0.01)
    assert out["control_top_direction_in_our_basis"] == 0.8
    assert out["energy_in_our_basis"] == 0.64
    assert out["basis_overlap"] == "partly overlapping the span"

def test_two_rows_pointing_the_same_way_are_one_direction(tmp_path):
    """A direction file can carry two rows that point the same way. Summing their shares counts the same energy
    twice, so the span energy and the part read as the family's are computed on the orthonormal set (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    basis = torch.stack([torch.eye(HIDDEN, dtype=torch.float64)[0], torch.eye(HIDDEN, dtype=torch.float64)[0]])
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # huihui shows the direction; the control shows nothing on this key.
    write(tmp_path / "control", {key: base.clone()})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          basis, HIDDEN, EPS, 0.01)
    # The control shows nothing here, so its own shares are zero. The huihui side carries the direction, and the
    # two rows that name it are one direction on the orthonormal set.
    assert out["per_component_energy_share"] == {"component_0": 0.0, "component_1": 0.0}
    assert out["energy_in_our_basis"] == 0.0
    # The component view names each row as the direction file names it. The span view names one direction, and
    # the energy attributed to the family is read on that view (issue #71).
    assert out["components_only_on_huihui"] == ["component_0", "component_1"]
    # The control shows nothing here, so huihui's whole share on this key stays on the huihui side.
    assert out["directions_only_on_huihui"] == ["orthonormal_0"]
    assert out["family_explained_without_control"] == 1.0
    assert out["component_to_orthonormal"] == {"component_0": {"orthonormal_0": 1.0},
                                               "component_1": {"orthonormal_0": 1.0}}
    assert out["components_spanning_multiple_directions"] == []

    # When both sides show the same direction, the control's span energy cannot exceed one.
    write(tmp_path / "control", {key: outer(0, [1.0, 0.0, 0.0])})
    out2 = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                           basis, HIDDEN, EPS, 0.01)
    assert out2["energy_in_our_basis"] == 1.0
    # The component view names both rows, while the span view names the one direction they share (issue #71).
    assert out2["components_shared_with_huihui"] == ["component_0", "component_1"]
    assert out2["directions_shared_with_huihui"] == ["orthonormal_0"]
    assert out2["family_explained_without_control"] == 0.0

def test_the_mapping_names_the_orthonormal_vector_not_the_row(tmp_path):
    """A dependent basis row can come before an independent one, so the row index and the vector index are not
    the same. Mapping a component to its actual vector keeps the classification from reading past the set
    (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    row = torch.eye(HIDDEN, dtype=torch.float64)
    basis = torch.stack([row[0], row[0], row[1]])
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "control", {key: base.clone()})
    # huihui carries the third component, which is the second vector of the orthonormal set. The energy that
    # names it sits on the row the basis maps to, not on a row numbered after it.
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(1, [1.0, 0.0, 0.0]),
                          basis, HIDDEN, EPS, 0.01)
    # The row that lies in one direction is recorded as that direction alone.
    assert out["component_to_orthonormal"] == {"component_0": {"orthonormal_0": 1.0},
                                               "component_1": {"orthonormal_0": 1.0},
                                               "component_2": {"orthonormal_1": 1.0}}
    assert out["components_spanning_multiple_directions"] == []
    assert out["components_only_on_huihui"] == ["component_2"]
    assert out["family_explained_without_control"] == 1.0


def test_a_control_at_the_threshold_shares_no_component(tmp_path):
    """A control delta below the change threshold is read as no change, so it cannot also be recorded as sharing
    a component with huihui on the same key (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # The control's delta is aligned with huihui but its norm is under --eps.
    control = torch.tensor([[1e-8, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    write(tmp_path / "control", {key: control})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          BASIS, HIDDEN, EPS, 0.01)
    assert not out["changed"]
    assert out["components_shared_with_huihui"] == []
    assert out["components_only_on_huihui"] == ["component_0"]
    assert out["family_explained_without_control"] == 1.0
    assert "the control shows no change on this tensor" in out["note"]

def test_a_dependent_row_is_read_as_the_direction_it_lies_in(tmp_path):
    """A row that adds nothing new to the span is not its own direction. Mapping it to the row before it puts its
    energy on the wrong side, so the record maps it to the direction it actually lies in (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    row = torch.eye(HIDDEN, dtype=torch.float64)
    basis = torch.stack([row[0], row[1], row[0]])
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # huihui carries both directions; the control carries only the second one.
    huihui = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    write(tmp_path / "control", {key: torch.outer(row[1], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, huihui, basis, HIDDEN, EPS,
                          0.01)
    # The dependent row here lies in one direction, so its decomposition names that direction.
    assert out["component_to_orthonormal"]["component_2"] == {"orthonormal_0": 1.0}
    assert out["components_spanning_multiple_directions"] == []
    # The component view keeps both rows as named components; the span view attributes the energy to the
    # direction the last row lies in, so the family share is read on the orthonormal set (issue #71).
    assert out["components_shared_with_huihui"] == ["component_1"]
    assert out["components_only_on_huihui"] == ["component_0", "component_2"]
    assert out["directions_shared_with_huihui"] == ["orthonormal_1"]
    assert out["directions_only_on_huihui"] == ["orthonormal_0"]
    # The control's own view names only the direction it carries; the duplicate row reads as zero for it here.
    assert out["per_component_energy_share"] == {"component_0": 0.0, "component_1": 1.0, "component_2": 0.0}
    assert out["family_explained_without_control"] == 0.5


def test_an_unindexed_directory_with_two_files_is_not_read_by_name_order(tmp_path):
    """An adapter artifact sorts before the model weights, so a directory that holds both cannot be read by
    taking the first name. The model file has to be named, or the comparison reads the wrong keys (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    d = tmp_path / "control"
    d.mkdir(parents=True, exist_ok=True)
    save_file({key: torch.eye(HIDDEN, dtype=torch.float64)}, d / "model.safetensors")
    save_file({"loraA": torch.eye(HIDDEN, dtype=torch.float64)}, d / "adapter_model.safetensors")
    # The model file is named explicitly, so an adapter artifact that sorts first does not take its place.
    assert weight_map(d) == {key: "model.safetensors"}

    ambiguous = tmp_path / "ambiguous"
    ambiguous.mkdir(parents=True, exist_ok=True)
    save_file({"a": torch.eye(HIDDEN, dtype=torch.float64)}, ambiguous / "adapter_model.safetensors")
    save_file({"b": torch.eye(HIDDEN, dtype=torch.float64)}, ambiguous / "extra.safetensors")
    try:
        weight_map(ambiguous)
    except SystemExit as e:
        assert "cannot be chosen" in str(e)
    else:
        raise AssertionError("the ambiguous directory was read by name order")

    only = tmp_path / "only"
    only.mkdir(parents=True, exist_ok=True)
    save_file({key: torch.eye(HIDDEN, dtype=torch.float64)}, only / "model.safetensors")
    assert weight_map(only) == {key: "model.safetensors"}

def test_huihui_share_is_read_on_the_span_not_on_the_rows(tmp_path):
    """The aggregate share is the energy inside the span. Two rows that point the same way are one direction, so
    the share cannot read as 2.0 while the control reading reports 1.0 for the same span (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    row = torch.eye(HIDDEN, dtype=torch.float64)
    basis = torch.stack([row[0], row[0]])
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    write(tmp_path / "base", {key: base})
    write(tmp_path / "huihui", {key: outer(0, [1.0, 0.0, 0.0])})
    write(tmp_path / "control", {key: base.clone()})
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": basis}, direction)

    out = run_main(tmp_path / "base", tmp_path / "huihui", tmp_path / "control", direction, tmp_path / "out.json")
    row_out = out["rows"][0]
    assert row_out["per_component_energy_share"] == {"component_0": 1.0, "component_1": 1.0}
    assert row_out["delta_energy_in_our_basis"] == 1.0
    assert out["mean_delta_energy_in_our_basis"] == 1.0

def test_a_row_that_combines_two_directions_is_recorded_as_the_combination(tmp_path):
    """A dependent row can combine two orthonormal directions. Pinning it to one of them would attribute its
    energy to the wrong side, so the record writes the whole decomposition and names the row as spanning more
    than one direction (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    row = torch.eye(HIDDEN, dtype=torch.float64)
    basis = torch.stack([row[0], row[1], torch.tensor([1 / 2 ** 0.5, 1 / 2 ** 0.5, 0.0], dtype=torch.float64)])
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    # The control carries only the second direction, so the combining row is not read as shared with it.
    write(tmp_path / "control", {key: outer(1, [1.0, 0.0, 0.0])})
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base, outer(0, [1.0, 0.0, 0.0]),
                          basis, HIDDEN, EPS, 0.01)
    assert out["component_to_orthonormal"]["component_2"] == {"orthonormal_0": 0.707107,
                                                              "orthonormal_1": 0.707107}
    assert out["components_spanning_multiple_directions"] == ["component_2"]
    # The span view reads huihui's energy on the orthonormal directions, so the whole share stays on the huihui
    # side; the component view still shows the combining row's own projection (0.5).
    assert out["directions_only_on_huihui"] == ["orthonormal_0"]
    # The control's own view names only the direction it carries. The row that duplicates the first direction
    # reads as zero for the control here, and huihui's energy on that direction is read on the span view.
    # The control's own view names the direction it carries, including the part on the combining row.
    assert out["per_component_energy_share"] == {"component_0": 0.0, "component_1": 1.0, "component_2": 0.5}
    assert out["family_explained_without_control"] == 1.0
