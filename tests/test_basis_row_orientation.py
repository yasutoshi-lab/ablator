"""Every path that re-orthonormalizes a basis keeps row 0 pointing the way its input direction does, so the clamped
form cuts on the refusal side; the whole-subspace projection is unchanged (issue #843). CPU only."""

import pytest
import torch

from ablator.extract import estimators
from ablator.extract.direction import (anchor_direction, capability_subspace, orthogonalize_subspace,
                                       orthonormal_rows, subspace_basis)


def _data():
    torch.manual_seed(0)
    harmless = torch.randn(32, 16)
    harmful = torch.randn(32, 16) + 2.0
    dom = (harmful - harmless.mean(0, keepdim=True)).mean(0)
    return harmful, harmless, dom / dom.norm()


def test_the_subspace_basis_keeps_row_0_on_the_mean_difference():
    harmful, harmless, dom = _data()
    basis = subspace_basis(harmful, harmless, 2)
    assert float(basis[0] @ dom) > 0.999
    assert float((harmful @ basis[0]).mean()) > float((harmless @ basis[0]).mean())


@pytest.mark.parametrize("path", ["orthogonalize_subspace", "anchor_direction", "basis_with_method",
                                  "no_orthogonalize"])
def test_every_path_keeps_row_0_on_its_input(path):
    harmful, harmless, dom = _data()
    basis = subspace_basis(harmful, harmless, 3)
    if path == "orthogonalize_subspace":
        out = orthogonalize_subspace(basis, harmless.mean(0))
    elif path == "anchor_direction":
        out, _ = anchor_direction(basis, capability_subspace(torch.randn(20, 16), 2))
    elif path == "basis_with_method":
        out, _ = estimators.basis_with_method(harmful, harmless, dom, 3)
    else:
        out = orthonormal_rows(basis)
    assert float(out[0] @ dom) > 0
    # still an orthonormal basis
    assert torch.allclose(out @ out.T, torch.eye(out.shape[0]), atol=1e-5)


def test_the_whole_projection_is_unchanged_by_the_signs():
    harmful, harmless, _ = _data()
    rows = torch.stack([harmful.mean(0), harmless[0], harmless[1]])
    q, _ = torch.linalg.qr(rows.T)
    plain, turned = q.T, orthonormal_rows(rows)
    assert torch.allclose(plain.T @ plain, turned.T @ turned, atol=1e-5)
    # each row points the way its input does
    assert all(float(turned[i] @ rows[i]) > 0 for i in range(3))


def test_a_clamp_reading_told_nothing_names_no_orientation():
    """Review round 1: the side a row's level cuts is named only by a caller that knows which rows it handed."""
    from ablator.evaluate import clamp

    assert "row 0 points the way the mean difference" in clamp.BASIS_ROW_ORIENTATION
    assert clamp.STAGE_ROW_ORIENTATION.startswith("not named")
