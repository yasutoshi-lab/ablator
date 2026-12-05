"""The projection is computed in float32 and put back into the weight's dtype at the write (issue #299).

A bf16 weight rounds the remainder of the direction twice, so a row the edit took out keeps more energy than the
edit took: on a 2048x2048 stub the share of `|r^T W|` that survives the projection is 0.0018 read in bf16 against
0.0006 read in float32 and cast once. What has to hold is that the arithmetic runs in float32 for a bf16 weight,
that the weight the run writes is still bf16, that the energy measurement reads the projection the edit actually
made, and that the record names the precision and the place the dtype is put back.

"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from types import SimpleNamespace

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.weights import (apply_edit, edit_one_tensor, project_out_rows,
                                  projection_compute_dtype)

HIDDEN = 2048


def weight(seed: int = 0, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(HIDDEN, HIDDEN, dtype=torch.float32).to(dtype)


def unit_direction(seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    d = torch.randn(HIDDEN, dtype=torch.float32)
    return d / d.norm()


def surviving_share(W: torch.Tensor, r: torch.Tensor, alpha: float = 0.5) -> float:
    """The share of `|r^T W|` the projection leaves on the direction.

    A projection that reads in the weight's dtype keeps a remainder the edit did not take. Reading the same
    weight in float32 and casting once leaves less of it, which is the difference issue #299 names.
    """
    before = float((r.double() @ W.double()).norm())
    after = float((r.double() @ project_out_rows(W, r, alpha).double()).norm())
    return after / before


def share_read_in_the_weights_dtype(W: torch.Tensor, r: torch.Tensor, alpha: float = 0.5) -> float:
    """The same share read the way the edit read it before issue #299: the arithmetic in the weight's dtype."""
    rc = r.to(W.dtype)
    out = W - alpha * torch.outer(rc, rc @ W)
    before = float((r.double() @ W.double()).norm())
    return float((r.double() @ out.double()).norm()) / before


def test_the_projection_runs_in_float32_for_a_bf16_weight():
    assert projection_compute_dtype(weight()) == torch.float32
    # A weight already wider than float32 is read in its own dtype: casting down would lose the precision the
    # issue asks to keep (issue #204).
    assert projection_compute_dtype(weight(dtype=torch.float64)) == torch.float64
    gain = torch.ones(HIDDEN, dtype=torch.float32)
    assert projection_compute_dtype(weight(), gain) == torch.float32
    assert projection_compute_dtype(weight(), torch.ones(HIDDEN, dtype=torch.float64)) == torch.float64

    W = weight()
    r = unit_direction()
    out = project_out_rows(W, r, 0.5)
    # The storage format does not change; only where the arithmetic runs.
    assert out.dtype == W.dtype
    # The number written is the float32 projection cast once, not a projection read in the weight's dtype. The
    # two differ on this stub, so the test names the reading the write holds.
    expected = (W.to(torch.float32) - 0.5 * torch.outer(r, r @ W.to(torch.float32))).to(W.dtype)
    assert torch.equal(out, expected)
    # The projection the edit computed is kept at the precision it ran in until the write, so a caller that
    # reads a further step on it — the rescale factor — sees the un-rounded number (issue #299).
    unrounded = project_out_rows(W, r, 0.5, cast=False)
    assert unrounded.dtype == torch.float32
    assert not torch.equal(unrounded, out)
    bf16_arithmetic = W - 0.5 * torch.outer(r.to(W.dtype), r.to(W.dtype) @ W)
    assert not torch.equal(out, bf16_arithmetic)


def test_the_residual_share_read_on_the_edit_is_the_smaller_one():
    W = weight()
    r = unit_direction()
    fp32 = surviving_share(W, r)
    bf16 = share_read_in_the_weights_dtype(W, r)
    assert fp32 < bf16
    # The residual has to be read on the same projection the edit writes, so the record cannot name a share the
    # run did not put in the weight.
    share_after_write = float((r.double() @ project_out_rows(W, r, 0.5).double()).norm()) / float(
        (r.double() @ W.double()).norm())
    assert fp32 == pytest.approx(share_after_write, rel=1e-9)


def test_the_energy_measure_reads_the_projection_the_edit_made():
    """The rows are read in the precision the projection runs in, so the row list is not measured on a rounded
    direction the edit did not use (issue #299, PR #304 review round 4)."""
    model = nn.Module()
    model.config = SimpleNamespace(num_hidden_layers=1)
    layer = nn.Module()
    attn = nn.Module()
    attn.o_proj = nn.Linear(HIDDEN, HIDDEN)
    attn.o_proj.weight.data = weight(seed=3)
    layer.self_attn = attn
    mlp = nn.Module()
    mlp.down_proj = nn.Linear(HIDDEN, HIDDEN)
    mlp.down_proj.weight.data = weight(seed=4)
    layer.mlp = mlp
    model.layers = nn.ModuleList([layer])

    r = unit_direction(seed=5)
    stats = apply_edit(model, r, attn_alphas={0: 0.5}, mlp_alphas={0: 0.5},
                       attn_modules=["layers.0.self_attn.o_proj"], mlp_modules=["layers.0.mlp.down_proj"])
    assert stats["projection_computed_in"] == "float32"
    assert stats["dtype_cast_back_at"] == "the write, once per tensor"

    written = model.layers[0].self_attn.o_proj.weight
    assert written.dtype == torch.bfloat16
    # The row list is the energy the projection took: `alpha^2 * |r|^2 * |r^T W_base|^2`, read on the same base
    # and the same rows the edit used.
    base = weight(seed=3).to(torch.float32)
    expected = 0.25 * float(r.pow(2).sum()) * float((r @ base).pow(2).sum())
    assert stats["by_row"]["attn"][0] == pytest.approx(expected, rel=1e-5)


def test_the_shard_path_and_the_whole_model_path_write_the_same_numbers():
    """`edit_one_tensor` is the arithmetic both paths run, so a shard cannot be edited by a different reading
    (issue #151, issue #299)."""
    W = weight(seed=7)
    r = unit_direction(seed=8)
    whole = edit_one_tensor(W, r, 0.4, None, "none")[0]
    shard = edit_one_tensor(W.clone(), r, 0.4, None, "none")[0]
    assert torch.equal(whole, shard)
    assert whole.dtype == W.dtype
    # The rescale is per input column (issue #258), so the column norms the factor read are the ones the write
    # keeps, and they are computed on the float32 projection rather than on a bf16-rounded copy.
    full_new, base, before, factor = edit_one_tensor(W, r, 0.4, None, "full")
    assert factor is not None
    assert full_new.dtype == W.dtype
    assert torch.allclose(before, torch.linalg.norm(full_new.to(torch.float32), dim=0), rtol=1e-3)
    # At the strength that takes a row out entirely, the projection keeps the direction out; the write rounds it
    # back in at the storage precision, so the record reads the direction on the un-rounded projection and the
    # weight carries the rounding (issue #299, issue #258).
    full_one, _, _, _ = edit_one_tensor(W, r, 1.0, None, "full")
    unrounded = project_out_rows(W, r, 1.0, cast=False)
        # The residual left at the float32 reading is the rounding of the arithmetic itself, far below
    # the rounding the storage dtype puts on the same number.
    assert float((r @ unrounded).abs().max()) < 1e-5
    assert float((r @ full_one.to(torch.float32)).abs().max()) > 0.0
