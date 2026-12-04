"""The rotation is estimated on the activation rows the run matched, not on the direction side (issue #202).

Procrustes answers the orthogonal mapping between two activation matrices. On a fixture where one side is the
other moved by a known orthogonal mapping, the estimate has to answer that mapping back; a family that puts a
different dimension on the two models cannot be rotated, and the reading names that.
"""

import pytest
import torch

from ablator.extract.rotation import procrustes_rotation


def test_the_rotation_answers_the_mapping_that_moved_the_rows():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 8, dtype=torch.float64, generator=g)
    q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64, generator=g))
    y = x @ q
    r = procrustes_rotation(x, y)
    assert torch.allclose(r, q, atol=1e-9)
    # The rotation moves the direction the same way it moves the rows it was estimated on.
    d = torch.randn(8, dtype=torch.float64, generator=g)
    assert torch.allclose(d @ r, d @ q, atol=1e-9)


def test_a_pair_that_names_no_orthogonal_mapping_between_its_dimensions_is_named_as_not_rotated():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 8, dtype=torch.float64, generator=g)
    with pytest.raises(ValueError) as exc:
        procrustes_rotation(x, torch.randn(16, 6, dtype=torch.float64, generator=g))
    assert "no orthogonal mapping" in str(exc.value)
    # Matched rows are the same items read on both models, not two sets that only look the same size.
    with pytest.raises(ValueError):
        procrustes_rotation(x, torch.randn(15, 8, dtype=torch.float64, generator=g))
