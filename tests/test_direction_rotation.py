"""The rotation is estimated on the activation rows the run matched, not on the direction side (issue #202).

Procrustes answers the orthogonal mapping between two activation matrices. On a fixture where one side is the
other moved by a known orthogonal mapping, the estimate has to answer that mapping back; a family that puts a
different dimension on the two models cannot be rotated, and the reading names that. Fewer rows than the
dimension leaves the mapping undecided outside the row space the observations span, and the record names the
rank the rows decided apart from the SVD completion (issue #202, PR #215 review round 1).
"""

import pytest
import torch

from ablator.extract.rotation import identifiable_share, procrustes_rotation


def test_the_rotation_answers_the_mapping_that_moved_the_rows():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 8, dtype=torch.float64, generator=g)
    q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64, generator=g))
    y = x @ q
    r, report, basis = procrustes_rotation(x, y)
    assert report["cross_product_rank"] == 8
    assert torch.allclose(r, q, atol=1e-9)
    # A row-vector direction goes through `d @ R`, not through `R @ d`: the second is the inverse mapping.
    d = torch.randn(8, dtype=torch.float64, generator=g)
    assert torch.allclose(d @ r, d @ q, atol=1e-9)
    # With more observations than the dimension, the rows decide the whole mapping.
    assert identifiable_share(basis, d) == pytest.approx(1.0)


def test_a_pair_that_names_no_orthogonal_mapping_between_its_dimensions_is_named_as_not_rotated():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 8, dtype=torch.float64, generator=g)
    with pytest.raises(ValueError) as exc:
        procrustes_rotation(x, torch.randn(16, 6, dtype=torch.float64, generator=g))
    assert "no orthogonal mapping" in str(exc.value)
    # Matched rows are the same items read on both models, not two sets that only look the same size.
    with pytest.raises(ValueError):
        procrustes_rotation(x, torch.randn(15, 8, dtype=torch.float64, generator=g))


def test_fewer_rows_than_the_dimension_names_the_undecided_part_as_completion():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(8, 16, dtype=torch.float64, generator=g)  # 8 rows cannot span 16 dimensions
    y = torch.randn(8, 16, dtype=torch.float64, generator=g)
    _, report, basis = procrustes_rotation(x, y)
    assert report["cross_product_rank"] == 8
    assert "completion" in report["read_as"]
    # A direction inside the subspace the cross product decided is read as measured; the rest is completion.
    u = torch.randn(16, dtype=torch.float64, generator=g)
    inside = basis.T @ (basis @ u)
    outside = u - inside
    assert inside.norm() > 0 and outside.norm() > 0
    assert identifiable_share(basis, inside) == pytest.approx(1.0)
    assert identifiable_share(basis, outside) == pytest.approx(0.0, abs=1e-9)
    # x alone being full rank does not make the whole mapping decided: if y is rank one, the cross product
    # pairs one dimension, and a direction outside it is not read as measured (issue #202, PR #215 review
    # round 2).
    y1 = torch.ones(8, 16, dtype=torch.float64) * torch.randn(1, 16, dtype=torch.float64, generator=g)
    _, report1, basis1 = procrustes_rotation(x, y1)
    assert report1["cross_product_rank"] == 1
    assert identifiable_share(basis1, u) < 1.0
