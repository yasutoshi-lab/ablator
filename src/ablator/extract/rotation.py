"""The orthogonal rotation between two models' activations, read on the set the run named (issue #202).

The rotation is estimated on the harmless activations both models put on the same items. A mapping fit on the
direction itself would read as transferring the direction, not as transferring the space the direction sits in.
Procrustes answers the orthogonal mapping that moves one activation matrix onto the other, and the sign of a
direction is arbitrary (issue #43), so the rotation carries the line, not a sign the run picked for it.
"""

from __future__ import annotations

import torch


def procrustes_rotation(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The orthogonal mapping R that puts `x @ R` closest to `y`, and the rank the rows actually decided
    (issue #202, PR #215 review round 1).

    A family that keeps different hidden sizes has no orthogonal mapping between the two activations, so the
    reading names that instead of fitting a non-orthogonal mapping in its place. The rows are matched item by
    item: the same prompt read on both models, not two sets that happen to hold the same count. The cross
    product is rank-deficient when the observations are fewer than the dimension, so most of the mapping is
    the arbitrary completion of the SVD basis, not a reading the matched activations decided; the record has
    to name the rank the rows decided apart from the completion.
    """
    if x.dim() != 2 or y.dim() != 2:
        raise ValueError(f"The rotation reads activation matrices as rows, not on {x.dim()}- and {y.dim()}-dim "
                         "tensors (issue #202)")
    if x.shape[-1] != y.shape[-1]:
        raise ValueError(f"no orthogonal mapping exists between {x.shape[-1]} and {y.shape[-1]} dimensions, so "
                         "the run cannot name a rotation between these models (issue #202)")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"the rotation reads on matched rows: {x.shape[0]} and {y.shape[0]} name different "
                         "counts of items (issue #202)")
    cross = x.double().T @ y.double()
    u, s, vt = torch.linalg.svd(cross, full_matrices=False)
    tol = (s.max() if s.numel() else torch.tensor(0.0)) * 1e-9
    keep = s > tol
    rank = int(keep.sum())
    basis = u.T[keep]  # columns of the left singular basis that the cross product decided
    report = {"cross_product_rank": rank, "observations": int(x.shape[0]), "dimension": int(x.shape[-1]),
              "read_as": ("the mapping is decided on the rows the run matched" if rank == int(x.shape[-1])
                          else f"the rank the rows decided is {rank}, and the rest of the mapping is the SVD "
                               "basis completion, not a reading the matched activations decided")}
    return u @ vt, report, basis


def identifiable_share(basis: torch.Tensor, vector: torch.Tensor) -> float:
    """The share of a row vector that sits in the subspace the same cross product decided (issue #202, PR
    #215 review rounds 1 and 2).

    The basis is the nonzero left-singular subspace of the cross product the rotation was fit on. A row space
    of x alone is not enough: x can be full rank while y is rank one, and the cross product decides only the
    dimensions it actually pairs. A direction outside the basis is moved by the completion, not by the
    observations, so the record keeps the share apart instead of reading the whole transferred vector as
    measured.
    """
    unit = vector.double() / vector.double().norm().clamp_min(1e-12)
    return float((basis.T @ (basis @ unit)).norm().item())
