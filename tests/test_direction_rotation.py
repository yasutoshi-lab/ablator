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
    r, report = procrustes_rotation(x, y)
    assert report["cross_product_rank"] == 8
    assert torch.allclose(r, q, atol=1e-9)
    # A row-vector direction goes through `d @ R`, not through `R @ d`: the second is the inverse mapping.
    d = torch.randn(8, dtype=torch.float64, generator=g)
    assert torch.allclose(d @ r, d @ q, atol=1e-9)
    # With more observations than the dimension, the rows decide the whole mapping.
    assert identifiable_share(x, d) == pytest.approx(1.0)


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
    _, report = procrustes_rotation(x, y)
    assert report["cross_product_rank"] == 8
    assert "completion" in report["read_as"]
    # A direction inside the row space the rows decided is read as measured; one pointing into the completion
    # is not.
    in_space = torch.linalg.svd(x, full_matrices=False)[2][0]
    assert identifiable_share(x, in_space) == pytest.approx(1.0)
    # A generic direction in a 16-dimension space is not inside the 8-dimension row space: the record has to
    # name the share it cannot read as decided by the rows.
    assert identifiable_share(x, torch.randn(16, dtype=torch.float64, generator=g)) < 1.0
