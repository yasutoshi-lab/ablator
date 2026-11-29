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

from scripts.huihui_delta import control_reading, main  # noqa: E402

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
    share = {"component_0": 1.0, "component_1": 0.0, "component_2": 0.0}
    base = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    control_dir = tmp_path / "control"
    write(control_dir, {key: outer(0, [0.0, 1.0, 0.0])})
    out = control_reading(key, control_dir, {key: "model.safetensors"}, base,
                          torch.eye(HIDDEN, dtype=torch.float64)[0], share, BASIS, HIDDEN, EPS, 0.01)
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
    share = {"component_0": 0.0, "component_1": 1.0, "component_2": 0.0}
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base,
                          torch.eye(HIDDEN, dtype=torch.float64)[1], share, BASIS, HIDDEN, EPS, 0.01)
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
    out = control_reading(key, tmp_path / "control", {key: "model.safetensors"}, base,
                          torch.eye(HIDDEN, dtype=torch.float64)[0], {"component_0": 1.0}, BASIS, HIDDEN,
                          EPS, 0.01)
    assert out["status"] == "measured" and out["energy_in_our_basis"] == 0.0
    assert "no change" in out.get("note", "")


def test_without_a_control_the_saying_is_left_out(tmp_path):
    """A delta record that names no control cannot tell the family's change from fine-tuning in general, so the
    record says that instead of keeping the cosine as the claim (issue #71)."""
    key = "model.language_model.layers.0.q_proj.weight"
    out = control_reading(key, None, {}, torch.zeros(HIDDEN, HIDDEN),
                          torch.eye(HIDDEN, dtype=torch.float64)[0], {"component_0": 1.0}, BASIS, HIDDEN,
                          EPS, 0.01)
    assert out["status"] == "not measured"
    assert "cannot tell the edit family's change from fine-tuning in general" in out["reason"]


def run_main(base_dir, huihui_dir, control_dir, direction_path, out_path):
    import sys

    saved = sys.argv
    argv = ["huihui_delta.py", "--base", str(base_dir), "--huihui", str(huihui_dir),
            "--direction", str(direction_path), "--out", str(out_path)]
    if control_dir is not None:
        argv += ["--control", str(control_dir)]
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
    assert row["control"]["status"] == "no change"
    assert "huihui changed nothing on this tensor" in row["control"]["note"]
