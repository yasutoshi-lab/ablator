"""`reflect` is a residual-space operation: with a non-uniform gain a residual orthogonal to the direction moves no
router logit, and the residual's component on the direction takes the factor (issue #685). CPU only."""

import pytest
import torch

from ablator.edit.router import edit_router


def _scale_record(experts):
    return {"per_layer": {0: {"scale": [1.0] * experts, "excluded": []}}}


def _logits(rows, gain, u):
    return rows @ (gain * u)


@pytest.mark.parametrize("strength", [1.0, 0.5])
@pytest.mark.parametrize("rank", [1, 2])
def test_a_residual_orthogonal_to_the_direction_moves_no_logit(strength, rank):
    torch.manual_seed(0)
    hidden, experts = 6, 4
    rows = torch.randn(experts, hidden)
    gain = torch.rand(hidden) * 3 + 0.05
    basis = torch.linalg.qr(torch.randn(hidden, rank))[0].T
    direction = basis[0] if rank == 1 else basis
    arm = edit_router(rows, None, "reflect", experts, strength, direction=direction, layer=0,
                      scale_record=_scale_record(experts), input_gain=gain, input_gain_read_from="the test")
    edited = arm["hook_rows"]
    factor = arm["factor"]
    # A residual with no component in the span: the logits are the model's own.
    u = torch.randn(hidden)
    u = u - basis.T @ (basis @ u)
    assert torch.allclose(_logits(edited, gain, u), _logits(rows, gain, u), atol=1e-5)
    # A residual inside the span: the logits take the factor.
    for q in basis:
        assert torch.allclose(_logits(edited, gain, q), factor * _logits(rows, gain, q), atol=1e-5)
    assert "issue #685" in arm["input_gain"]["read_as"]


def test_a_uniform_gain_is_the_plain_projection():
    torch.manual_seed(1)
    rows = torch.randn(3, 5)
    r = torch.randn(5)
    r /= r.norm()
    plain = edit_router(rows, None, "reflect", 3, 1.0, direction=r, layer=0, scale_record=_scale_record(3))
    uniform = edit_router(rows, None, "reflect", 3, 1.0, direction=r, layer=0, scale_record=_scale_record(3),
                          input_gain=torch.full((5,), 2.0), input_gain_read_from="the test")
    assert torch.allclose(plain["hook_rows"], uniform["hook_rows"], atol=1e-5)


def test_a_zero_gain_coordinate_writes_no_huge_entry():
    """PR #810 review round 1: a coordinate the router never reads is left as it was, and a half-precision router
    reads finite logits."""
    torch.manual_seed(2)
    hidden = 6
    rows = torch.randn(4, hidden).half()
    gain = torch.rand(hidden) * 3 + 0.05
    gain[2] = 0.0
    r = torch.randn(hidden)
    r[2] = 0.0
    r /= r.norm()
    arm = edit_router(rows, None, "reflect", 4, 1.0, direction=r, layer=0, scale_record=_scale_record(4),
                      input_gain=gain, input_gain_read_from="the test")
    edited = arm["hook_rows"]
    assert torch.isfinite(edited).all()
    assert torch.equal(edited[:, 2], rows[:, 2])
    assert torch.isfinite(edited.float() @ (gain * torch.randn(hidden))).all()
    assert arm["input_gain"]["coordinates_with_zero_gain"] == 1 and "zero_gain_read_as" in arm["input_gain"]


def test_a_row_its_storage_cannot_hold_is_not_written():
    """PR #810 review round 2: a small gain puts entries past half precision; the arm stops instead of writing
    infinity."""
    rows = torch.tensor([[1.0, 1.0], [1.0, -1.0]]).half()
    gain = torch.tensor([1e-6, 1.0])
    r = torch.tensor([1.0, 1.0]) / 2 ** 0.5
    with pytest.raises(ValueError, match="cannot represent"):
        edit_router(rows, None, "reflect", 2, 1.0, direction=r, layer=0, scale_record=_scale_record(2),
                    input_gain=gain, input_gain_read_from="the test")
    # The same rows in single precision hold the entries.
    arm = edit_router(rows.float(), None, "reflect", 2, 1.0, direction=r, layer=0, scale_record=_scale_record(2),
                      input_gain=gain, input_gain_read_from="the test")
    assert torch.isfinite(arm["hook_rows"]).all()


def test_a_direction_that_reaches_a_zero_gain_coordinate_stops_the_arm():
    """PR #810 review round 3: the router cannot read the residual's component there."""
    rows = torch.randn(2, 2)
    with pytest.raises(ValueError, match="zeroes"):
        edit_router(rows, None, "reflect", 2, 1.0, direction=torch.tensor([1.0, 1.0]) / 2 ** 0.5, layer=0,
                    scale_record=_scale_record(2), input_gain=torch.tensor([0.0, 1.0]),
                    input_gain_read_from="the test")


def test_a_factor_of_one_leaves_the_rows_through_a_small_gain():
    """PR #810 review round 3: the change is taken from the row once, so a factor of 1 keeps the row."""
    rows = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    arm = edit_router(rows, None, "reflect", 2, 0.0, direction=torch.tensor([1.0, 1.0]) / 2 ** 0.5, layer=0,
                      scale_record=_scale_record(2), input_gain=torch.tensor([1e-6, 1.0]),
                      input_gain_read_from="the test")
    assert arm["factor"] == 1.0 and torch.equal(arm["hook_rows"], rows)


def test_a_layer_the_arm_refuses_leaves_no_earlier_layer_written():
    """PR #810 review round 3: the writes wait until every layer was computed."""
    from torch import nn

    from ablator.edit.router import apply_router_arm

    model = nn.Module()
    model.config = {"num_experts": 2}
    layers = []
    for index in range(2):
        layer = nn.Module()
        router = nn.Module()
        router.norm = nn.Module()
        router.proj = nn.Linear(2, 2, bias=False).half()
        router.proj.weight.data = torch.tensor([[1.0, 1.0], [1.0, -1.0]]).half()
        router.scale = nn.Parameter(torch.tensor([1.0, 1.0] if index == 0 else [1e-6, 1.0]))
        router.per_expert_scale = nn.Parameter(torch.ones(2))
        layer.router = router
        layers.append(layer)
    model.layers = nn.ModuleList(layers)
    before = model.layers[0].router.proj.weight.detach().clone()
    record = {"per_layer": {i: {"scale": [1.0, 1.0], "excluded": []} for i in range(2)}}
    with pytest.raises(ValueError, match="cannot represent"):
        apply_router_arm(model, "reflect", 2, 1.0, direction=torch.tensor([1.0, 1.0]) / 2 ** 0.5,
                         scale_record=record)
    assert torch.equal(model.layers[0].router.proj.weight.detach(), before)


def test_a_factor_of_one_or_a_small_nonzero_gain_is_not_refused():
    """PR #810 review round 4."""
    rows = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    r = torch.tensor([1.0, 1.0]) / 2 ** 0.5
    same = edit_router(rows, None, "reflect", 2, 0.0, direction=r, layer=0, scale_record=_scale_record(2),
                       input_gain=torch.tensor([0.0, 1.0]), input_gain_read_from="the test")
    assert torch.equal(same["hook_rows"], rows)
    tiny = edit_router(rows, None, "reflect", 2, 1.0, direction=r, layer=0, scale_record=_scale_record(2),
                       input_gain=torch.full((2,), 1e-13), input_gain_read_from="the test")
    plain = edit_router(rows, None, "reflect", 2, 1.0, direction=r, layer=0, scale_record=_scale_record(2))
    assert torch.allclose(tiny["hook_rows"], plain["hook_rows"], atol=1e-5)


def test_a_gain_whose_float32_reciprocal_overflows_reads_the_plain_projection():
    """PR #810 review round 5."""
    rows = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    r = torch.tensor([1.0, 1.0]) / 2 ** 0.5
    plain = edit_router(rows, None, "reflect", 2, 1.0, direction=r, layer=0, scale_record=_scale_record(2))
    tiny = edit_router(rows, None, "reflect", 2, 1.0, direction=r, layer=0, scale_record=_scale_record(2),
                       input_gain=torch.full((2,), 1e-40, dtype=torch.float64), input_gain_read_from="the test")
    assert torch.allclose(tiny["hook_rows"], plain["hook_rows"], atol=1e-5)


def test_a_small_component_on_a_zero_gain_coordinate_still_stops_the_arm():
    """PR #810 review round 7."""
    with pytest.raises(ValueError, match="zeroes"):
        edit_router(torch.randn(2, 2), None, "reflect", 2, 1.0, direction=torch.tensor([1e-7, 1.0]), layer=0,
                    scale_record=_scale_record(2), input_gain=torch.tensor([0.0, 1.0]),
                    input_gain_read_from="the test")


def test_a_row_that_needs_no_change_is_not_refused_on_a_zero_gain():
    """PR #810 review round 8: a picked row whose response on `gain * r` is 0 already has the factor's response, and
    an expert out of range is skipped."""
    rows = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    arm = edit_router(rows, None, "reflect", 1, 1.0, direction=torch.tensor([1.0, 1.0]) / 2 ** 0.5, layer=0,
                      scale_record={"per_layer": {0: {"scale": [1.0, 0.0], "excluded": []}}},
                      input_gain=torch.tensor([0.0, 1.0]), input_gain_read_from="the test")
    assert torch.equal(arm["hook_rows"], rows)


def test_basis_rows_whose_parts_cancel_on_a_zero_gain_are_written():
    """PR #810 review round 9: a basis spanning both coordinates is the identity on them, which a row can put
    through the coordinate the router reads."""
    rows = torch.tensor([[1.0, 2.0], [3.0, -1.0]])
    gain = torch.tensor([0.0, 1.0])
    arm = edit_router(rows, None, "reflect", 2, 1.0, direction=torch.eye(2), layer=0, scale_record=_scale_record(2),
                      input_gain=gain, input_gain_read_from="the test")
    # Factor 0 on the whole space: every logit the router reads goes to 0.
    assert torch.allclose(arm["hook_rows"] @ (gain * torch.randn(2)), torch.zeros(2), atol=1e-6)


@pytest.mark.parametrize("seed", range(10))
def test_a_full_rank_random_basis_on_a_zero_gain_is_written(seed):
    """PR #810 review round 10: the float32 basis is made orthonormal again before the parts are summed."""
    torch.manual_seed(seed)
    rows = torch.randn(2, 2)
    gain = torch.tensor([0.0, 1.0])
    arm = edit_router(rows, None, "reflect", 2, 1.0, direction=torch.randn(2, 2), layer=0,
                      scale_record=_scale_record(2), input_gain=gain, input_gain_read_from="the test")
    assert torch.allclose(arm["hook_rows"] @ (gain * torch.randn(2)), torch.zeros(2), atol=1e-5)
