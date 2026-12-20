"""issue #1067: WeightUndo._low_rank runs _neighbour only on mismatched elements, reuses the single-block pass,
and caches QR across slices that share the same basis storage.

CPU only, on synthetic bfloat16 tensors.
"""
from __future__ import annotations

from unittest.mock import patch

import torch

import ablator.edit.undo as undo_mod
from ablator.edit.undo import WeightUndo


def test_single_block_low_rank_runs_neighbour_only_on_mismatched_elements_once():
    torch.manual_seed(0)
    old = torch.randn(64, 48, dtype=torch.bfloat16)
    basis = torch.randn(64, 2, dtype=torch.float32)
    basis = basis / basis.norm(dim=0, keepdim=True)
    new = (old.float() - basis @ (basis.T @ old.float())).to(torch.bfloat16)

    seen_sizes: list[int] = []
    real_neighbour = undo_mod._neighbour

    def counting_neighbour(values, direction):
        seen_sizes.append(int(values.numel()))
        return real_neighbour(values, direction)

    undo = WeightUndo()
    target = old.clone()
    with patch.object(undo_mod, "_neighbour", side_effect=counting_neighbour):
        written = undo.record(target, new, left=basis)
    target.copy_(written)

    # Single-block path calls _neighbour at most twice (+1 and -1), and only on mismatched elements (< total numel).
    assert len(seen_sizes) in (0, 2)
    if seen_sizes:
        assert all(n < old.numel() for n in seen_sizes)
    undo.restore()
    assert torch.equal(target, old)


def test_qr_is_cached_across_slices_sharing_basis_storage():
    torch.manual_seed(1)
    shared = torch.randn(2, 32, dtype=torch.float32)
    undo = WeightUndo()
    targets = [torch.randn(32, 24, dtype=torch.bfloat16) for _ in range(5)]
    originals = [t.clone() for t in targets]

    qr_calls = 0
    real_qr = torch.linalg.qr

    def counting_qr(*args, **kwargs):
        nonlocal qr_calls
        qr_calls += 1
        return real_qr(*args, **kwargs)

    with patch.object(torch.linalg, "qr", side_effect=counting_qr):
        for t in targets:
            # Mirrors weights.py: new view each iteration over the same shared storage.
            view = shared.reshape(-1, shared.shape[-1]).T
            edited = (t.float() - 0.5 * view @ (view.T @ t.float())).to(torch.bfloat16)
            t.copy_(undo.record(t, edited, left=view))

    assert qr_calls == 1
    undo.restore()
    for t, orig in zip(targets, originals):
        assert torch.equal(t, orig)


def test_inference_mode_basis_tensor_does_not_fail():
    torch.manual_seed(2)
    old = torch.randn(32, 24, dtype=torch.bfloat16)
    with torch.inference_mode():
        basis = torch.randn(32, 2, dtype=torch.float32)
        basis = basis / basis.norm(dim=0, keepdim=True)
    new = (old.float() - 0.5 * basis @ (basis.T @ old.float())).to(torch.bfloat16)
    undo = WeightUndo()
    target = old.clone()
    target.copy_(undo.record(target, new, left=basis))
    undo.restore()
    assert torch.equal(target, old)
