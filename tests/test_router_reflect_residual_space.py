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
