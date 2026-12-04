"""The orthogonal rotation between two models' activations, read on the set the run named (issue #202).

The rotation is estimated on the harmless activations both models put on the same items. A mapping fit on the
direction itself would read as transferring the direction, not as transferring the space the direction sits in.
Procrustes answers the orthogonal mapping that moves one activation matrix onto the other, and the sign of a
direction is arbitrary (issue #43), so the rotation carries the line, not a sign the run picked for it.
"""

from __future__ import annotations

import torch


def procrustes_rotation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The orthogonal mapping R that puts `x @ R` closest to `y`, read on the rows the run put (issue #202).

    A family that keeps different hidden sizes has no orthogonal mapping between the two activations, so the
    reading names that instead of fitting a non-orthogonal mapping in its place. The rows are matched item by
    item: the same prompt read on both models, not two sets that happen to hold the same count.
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
    u, _, vt = torch.linalg.svd(x.double().T @ y.double(), full_matrices=False)
    return u @ vt
