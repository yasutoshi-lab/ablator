"""Every norm mode keeps the projected direction out and returns to the base at alpha 0 (issue #258).

`full` rescaled each output row after the projection, which puts part of the direction back, and `pre` wrote the
row-normalized weight, which does not return to the base as alpha goes to 0. The norms are now read per input
column. The weights here are named by the test, so nothing is loaded.
"""

from __future__ import annotations

import torch

from ablator.edit.weights import NORM_RULE, edited_weight, norm_rule_cannot_be_read

MODES = ("none", "pre", "full")


def _weight_and_direction():
    torch.manual_seed(0)
    W = torch.randn(8, 5, dtype=torch.float64)
    r = torch.randn(8, dtype=torch.float64)
    return W, r / r.norm()


def test_the_direction_stays_out_under_every_norm_mode():
    W, r = _weight_and_direction()
    before = float((r @ W).norm())
    for mode in MODES:
        out = edited_weight(W, r, 1.0, None, mode)
        assert float((r @ out).norm()) / before < 1e-8, mode


def test_every_norm_mode_returns_to_the_base_as_alpha_goes_to_zero():
    W, r = _weight_and_direction()
    for mode in MODES:
        assert torch.allclose(edited_weight(W, r, 1e-9, None, mode), W, atol=1e-7), mode


def test_full_keeps_each_input_column_norm():
    W, r = _weight_and_direction()
    out = edited_weight(W, r, 0.7, None, "full")
    assert torch.allclose(out.norm(dim=0), W.norm(dim=0), atol=1e-10)


def test_a_record_under_the_per_row_rule_is_named_as_one_this_code_cannot_write():
    assert norm_rule_cannot_be_read({"norm_mode": "full"})
    assert norm_rule_cannot_be_read({"norm_mode": "pre", "norm_rule": None})
    assert norm_rule_cannot_be_read({"norm_mode": "full", "norm_rule": NORM_RULE}) is None
    assert norm_rule_cannot_be_read({"norm_mode": "none"}) is None
    assert norm_rule_cannot_be_read({}) is None


def test_the_pool_keeps_runs_under_the_two_rules_apart():
    from ablator.report import _pool_differs, seed_conditions
    own = {"model": "m", "norm_mode": "full", "norm_rule": NORM_RULE}
    legacy = {"model": "m", "norm_mode": "full"}
    assert "norm_rule" in _pool_differs(own, legacy)
    assert seed_conditions({"model": "m", "edit": {"norm_mode": "full", "norm_rule": NORM_RULE},
                            "events": []}, {})["norm_rule"] == NORM_RULE


def test_reproduce_stops_on_an_edit_under_the_per_row_rule():
    from ablator import reproduce
    assert reproduce.rule_this_code_cannot_read({"edit": {"norm_mode": "pre"}, "events": []}, "edit")
    assert reproduce.rule_this_code_cannot_read({"edit": {"norm_mode": "none"}, "events": []}, "edit") is None


def test_a_column_removed_entirely_stays_finite_in_float16():
    """The guarded factor of a removed column is above float16's range, so the rescale is multiplied in float32 and
    the zero column stays zero instead of turning NaN (PR #326 review round 1)."""
    from ablator.adapter_export import lora_pair

    W = torch.tensor([[3.0, 1.0], [0.0, 2.0]], dtype=torch.float16)
    r = torch.tensor([1.0, 0.0], dtype=torch.float16)
    out = edited_weight(W, r, 1.0, None, "full")
    assert torch.isfinite(out).all()
    assert torch.equal(out[:, 0], torch.zeros(2, dtype=torch.float16))
    pair = lora_pair(W, [{"rows": r, "alpha": 1.0, "label": "test"}], None, "full")
    assert all(torch.isfinite(t).all() for t in (pair["lora_A"], pair["lora_B"]))
    assert pair["error"] == pair["error"]  # not NaN


def test_a_removed_column_adds_no_unattributed_energy():
    """A column the projection removed is zero after it, so its rescale changes nothing and the term apart from the
    rows carries none of it (PR #326 review round 3)."""
    from types import SimpleNamespace

    from ablator.edit.weights import apply_edit

    linear = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[3.0, 0.0], [0.0, 2.0]]))
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.down_proj = linear
    model = torch.nn.Module()
    model.model = SimpleNamespace(layers=[layer])
    model.add_module("layers_holder", torch.nn.ModuleList([layer]))
    model.get_submodule = lambda name: {"model.layers.0.mlp.down_proj": linear}[name]
    stats = apply_edit(model, torch.tensor([1.0, 0.0]), attn_alphas={}, mlp_alphas={0: 1.0},
                       attn_modules=[], mlp_modules=["model.layers.0.mlp.down_proj"], norm_mode="full")
    record = stats["mlp"]["model.layers.0.mlp.down_proj"]
    # Column 0 is removed entirely; column 1 is untouched, so nothing is rescaled.
    assert record["removed_energy_by_row"] == [9.0]
    assert record["removed_energy_unattributed_to_rows"] == 0.0
