"""The controls the direction claim needs (issue #66).

The claim that a refusal direction carries the behaviour rests on a comparison against the base model. A
movement can also be a property of the size of the vector and of the layer it is injected at, and not of the
direction itself. Two controls separate those:

  - a **norm-matched random vector**, injected at the same layer with the same alpha: the content of the
    vector is what differs;
  - the **direction estimated at a different layer**, injected at that layer: the place the estimator was read
    at is what differs.

The survey record (TASK Memory, and the Gemma refusal-register paper) is where this shape comes from: a
norm-matched random vector reached the same value as the direction (0.816 against 0.816), and the direction
only separated from it at 0.919.

A control is only evidence when it is usable. A side that produced nothing judged, or that was read on another
set, scope or budget, cannot support or contradict the claim, and the record says which side cannot be read.
An inconclusive control is not evidence that the control has no effect, so the claim is not attributed to the
direction until every control is a comparison the sample could decide.

The floor keeps its uncertainty at the boundary. `two_proportion_floor` reads a side at 0% or 100% on the exact
bound of its count, so a single judged item on each side is not called significant (issue #849). The Wilson width
at the same corrected critical value is kept beside it, and the floor is the wider of the two.

The floor a movement is read against is the wider of that sampling bound and the difference the harness
produced on a null repeat of the same items (issue #68). The record names both so a run cannot read one as the
other, and says which of the two decided the movement.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from statistics import NormalDist
import math
import random

import torch

from ..evaluate.noise import (EQUALITY_TOLERANCE_PP, conditions_mismatch, decision_floor, sample_mismatch,
                              seed_record)
from ..evaluate.refusal import REFUSAL_LABELS
from ..evaluate.stats import clears_floor, paired_floor, two_proportion_floor, wilson

CONTROL_SIDES = ("arm", "random", "wrong_layer", "matched_dense")
# What each control holds constant against the arm. The matched dense control is read at the same removal budget
# and lets the shape move: spreading the arm's energy over every direction of the hidden size is the comparison
# the claim needs, because a control that cannot be separated from the arm says the movement is the size of the
# budget rather than the choice of rank (issue #69).
CONTROL_AXIS = {"random": "the size of the vector", "wrong_layer": "the place it is injected at",
                "matched_dense": "the size of the removal budget, spread over every direction"}
# The shape fields are the axis the matched dense comparison is read on, so they are recorded as the difference
# being measured instead of refusing the comparison.
SHAPE_AXIS_FIELDS = ("vector_shape", "vector_rank")
# The add-back comparison measures the site the direction is put back at and the alpha it is put back with, so a
# difference on those is the reading itself and not a condition the two sides failed to hold constant (issue #98).
ADDITION_AXIS_FIELDS = ("layer", "alpha")
BASE_SIDE = "base"
# A comparison read on fewer items than this cannot be called a difference, whatever the floor says: at a
# boundary rate the Wilson width still lets a single observation clear it (issue #66, PR #76 review round 4).
MIN_DECIDABLE_N = 20
# What the record reads a control's effect against. A control that does not clear the floor is not thereby a
# no-effect control: the sample can only say its movement is not distinguishable from zero. Calling the control
# equivalent to the base needs the whole interval of its movement to lie inside a margin the record names, so
# the claim reads against this margin, and `--equivalence-pp` can name another one (issue #66, PR #76 review
# round 87).
EQUIVALENCE_MARGIN_PP = 10.0
COMPARABLE_FIELDS = (("judge_scope", "the scope"), ("generation_budget", "the generation budget"),
                     ("prompt_set", "the prompt set"), ("greedy", "the decoding"),
                     # The shape the vector was read as: a rank-1 row and a rank-r basis project different
                     # amounts out of the sublayer, so a control of another rank is not the same edit read with
                     # a different vector (issue #66, PR #76 review round 8). The row count is not the shape: a
                     # tensor read as a stack of one row per layer carries an estimate for every layer, while a
                     # file whose rows fit neither the recorded rank nor one row per layer cannot be read as
                     # either, so the claim reads the shape the file record named (issue #66, PR #76 review
                     # round 19). The claim compares the representation the run injects, not the storage format
                     # the file was written in: a row of a per-layer stack and a separately stored rank-1 vector
                     # inject the same representation, so their comparison is read even though the files record
                     # different shapes (issue #66, PR #76 review round 36). A single-row basis and a rank-1
                     # vector apply the same projection, so the comparison is read on the effective rank and
                     # the canonicalised shape the hook applies, not on the stored shape (issue #66, PR #76
                     # review rounds 43 and 45).
                     ("vector_shape", "the representation the run injects"),
                     ("vector_rank", "the number of directions the run projects out"))


def norm_matched_random(row: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A control vector with the same norm as the direction row it is compared against (issue #66).

    The hook path has to be run with `normalize=False` for this to mean anything: renormalizing inside the
    hook makes every control the same size as the direction, and the control reads as the arm with a different
    vector, not as the same size. A direction row from `difference_of_means` is already unit norm, so the arm
    is unaffected by skipping the renormalization.

    A stored subspace carries one basis vector per rank, so the norms are matched per basis vector: matching
    the whole tensor's norm would leave each rank at a different size than the arm's stored edit. The rows also
    have to stay orthogonal, because the hook applies `R.T @ R`: independently drawn rows are generally not
    orthogonal, so the control would change the projection geometry as well as the direction, and it can
    amplify components the arm does not project out (issue #66, PR #76 review round 18).
    """
    generator = torch.Generator().manual_seed(seed)
    if row.dim() == 1:
        target_norm = float(row.norm())
        draw = torch.randn(row.shape[-1], generator=generator, dtype=torch.float32)
        draw_norm = float(draw.norm())
        if not target_norm or not draw_norm:
            return torch.zeros_like(row)
        return draw.to(row.dtype) * (target_norm / draw_norm)

    rank, hidden = int(row.shape[0]), int(row.shape[-1])
    out = torch.zeros_like(row)
    draw = torch.randn(rank, hidden, generator=generator, dtype=torch.float32)
    if rank > hidden:
        # More rows than the hidden size cannot be orthogonal, so the control can only match the sizes.
        for index, basis_row in enumerate(draw):
            draw_norm = float(basis_row.norm())
            if draw_norm:
                out[index] = basis_row.to(row.dtype) * float(row[index].norm()) / draw_norm
        return out
    q, _ = torch.linalg.qr(draw.T)
    for index in range(rank):
        out[index] = q[:, index].to(row.dtype) * float(row[index].norm())
    return out


def _validate_int_seed(value: Any, *, name: str = "seed") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def resolve_null_seeds(
    n_draws: int | None = None,
    *,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
) -> list[int]:
    """Resolve a deterministic sequence of distinct integer seeds for null-distribution draws (issue #938).

    When `seeds` is given, every seed is validated as a distinct integer and its length must match
    `n_draws` if `n_draws` is also specified. Otherwise `n_draws` consecutive deterministic seeds
    starting at `seed` are generated (`[seed, seed + 1, ..., seed + n_draws - 1]`).
    """
    if seeds is not None:
        resolved = [_validate_int_seed(s, name=f"seeds[{i}]") for i, s in enumerate(seeds)]
        if not resolved:
            raise ValueError("seeds must contain at least one seed")
        if len(set(resolved)) != len(resolved):
            raise ValueError("seeds must not contain duplicate values")
        if n_draws is not None:
            if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
                raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
            if len(resolved) != n_draws:
                raise ValueError(
                    f"len(seeds)={len(resolved)} does not match n_draws={n_draws}"
                )
        return resolved

    if n_draws is None:
        raise ValueError("either n_draws or seeds must be provided")
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError(f"n_draws must be a positive integer, got {n_draws!r}")
    base = _validate_int_seed(seed, name="seed")
    return [base + i for i in range(n_draws)]


def _orthogonal_rank_k_rows(
    reference_rows: torch.Tensor,
    generator: torch.Generator,
    *,
    max_attempts: int = 32,
) -> torch.Tensor:
    """Draw `k` mutually orthonormal rows in float64 orthogonal to `span(reference_rows)`,
    then scale each row to match the corresponding row norm of `reference_rows` (issue #938).
    """
    rank, hidden = int(reference_rows.shape[0]), int(reference_rows.shape[1])
    if rank < 1:
        raise ValueError(f"direction rank must be >= 1, got {rank}")
    if hidden < 2 * rank:
        raise ValueError(
            f"Cannot draw rank-{rank} orthogonal random subspace in hidden_dim={hidden}: "
            f"requires hidden_dim >= 2 * rank ({2 * rank})"
        )

    ref64 = reference_rows.detach().to(device="cpu", dtype=torch.float64)
    row_norms = torch.linalg.vector_norm(ref64, dim=-1)
    if float(row_norms.max().item()) == 0.0:
        return torch.zeros_like(ref64)

    # Thin SVD of ref64 = U_r diag(S_r) V_r so that even rank-deficient or non-orthogonal inputs
    # keep their exact effective rank, per-row norms, and Gram matrix while being orthogonal to span(ref64).
    u_left, s_vals, vh = torch.linalg.svd(ref64, full_matrices=False)
    s_max = float(s_vals[0].item()) if s_vals.numel() > 0 else 0.0
    tol = max(1e-12 * s_max, 1e-15)
    keep = s_vals > tol
    u_basis = vh[keep]  # (r_eff, H), orthonormal rows
    r_eff = int(u_basis.shape[0])
    if r_eff == 0:
        return torch.zeros_like(ref64)

    if r_eff + r_eff > hidden:
        raise ValueError(
            f"Insufficient orthogonal complement dimension: effective rank={r_eff}, hidden_dim={hidden}"
        )

    q_rows: torch.Tensor | None = None
    for _ in range(max_attempts):
        z = torch.randn((r_eff, hidden), generator=generator, dtype=torch.float64)
        # Double projection onto U^\perp for numerical stability.
        z = z - (z @ u_basis.T) @ u_basis
        z = z - (z @ u_basis.T) @ u_basis
        q_col, r_mat = torch.linalg.qr(z.T, mode="reduced")
        diag = torch.diag(r_mat)
        if float(diag.abs().min().item()) <= 1e-10:
            continue
        signs = torch.where(diag >= 0, 1.0, -1.0)
        q_cand = (q_col * signs).T
        # One more projection + QR polish to eliminate any residual drift into span(U).
        q_cand = q_cand - (q_cand @ u_basis.T) @ u_basis
        q_col2, r_mat2 = torch.linalg.qr(q_cand.T, mode="reduced")
        diag2 = torch.diag(r_mat2)
        if float(diag2.abs().min().item()) <= 1e-10:
            continue
        signs2 = torch.where(diag2 >= 0, 1.0, -1.0)
        q_cand = (q_col2 * signs2).T
        q_rows = q_cand
        break

    if q_rows is None:
        raise RuntimeError(
            f"Failed to sample full-rank orthogonal random subspace (effective_rank={r_eff}, hidden={hidden}) "
            f"after {max_attempts} attempts"
        )

    # Reconstruct with the exact left singular factors so effective rank, per-row norms, and Gram matrix match.
    coeffs = u_left[:, keep] * s_vals[keep]  # (rank, r_eff)
    return coeffs @ q_rows


def orthogonal_norm_matched_random(
    direction: torch.Tensor,
    *,
    seed: int = 0,
    per_layer: bool = False,
) -> torch.Tensor:
    """Draw a random direction orthogonalized against `direction`, matched in layer(s), norm, and rank (issue #938).

    Supported shapes:
      - `(H,)` (rank-1 vector): returns `(H,)` orthogonal to `direction` with identical L2 norm. Requires `H >= 2`.
      - `(k, H)` with `per_layer=False` (rank-k subspace): returns `(k, H)` with mutually orthogonal rows,
        all orthogonal to `span(direction)`, matching per-row norms. Requires `H >= 2 * k`.
      - `(L, H)` with `per_layer=True` (per-layer rank-1 stack): independently orthogonalizes each layer `l`
        against `direction[l]`, matching per-layer norms. Requires `H >= 2`.
      - `(L, k, H)` with `per_layer=True` (per-layer rank-k stack): independently draws a rank-k orthogonal
        subspace at each layer `l`, matching per-layer per-row norms. Requires `H >= 2 * k`.
    """
    seed_int = _validate_int_seed(seed, name="seed")
    generator = torch.Generator(device="cpu").manual_seed(seed_int)

    if direction.dim() == 1:
        rows_out = _orthogonal_rank_k_rows(direction.unsqueeze(0), generator)
        return rows_out.squeeze(0).to(device=direction.device, dtype=direction.dtype)

    if direction.dim() == 2:
        if per_layer:
            n_layers, hidden = int(direction.shape[0]), int(direction.shape[1])
            if hidden < 2:
                raise ValueError(
                    f"Cannot draw per-layer orthogonal random directions in hidden_dim={hidden}: requires hidden_dim >= 2"
                )
            layers_out = [
                _orthogonal_rank_k_rows(direction[layer_idx].unsqueeze(0), generator).squeeze(0)
                for layer_idx in range(n_layers)
            ]
            return torch.stack(layers_out, dim=0).to(device=direction.device, dtype=direction.dtype)
        rows_out = _orthogonal_rank_k_rows(direction, generator)
        return rows_out.to(device=direction.device, dtype=direction.dtype)

    if direction.dim() == 3 and per_layer:
        n_layers = int(direction.shape[0])
        layers_out = [
            _orthogonal_rank_k_rows(direction[layer_idx], generator)
            for layer_idx in range(n_layers)
        ]
        return torch.stack(layers_out, dim=0).to(device=direction.device, dtype=direction.dtype)

    raise ValueError(
        f"Unsupported direction shape {tuple(direction.shape)} with per_layer={per_layer}"
    )


def orthogonal_random_directions(
    direction: torch.Tensor,
    *,
    n_draws: int | None = 20,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    per_layer: bool = False,
) -> list[tuple[int, torch.Tensor]]:
    """Generate `n_draws` deterministic orthogonalized random directions matched to `direction` (issue #938)."""
    resolved = resolve_null_seeds(n_draws if seeds is None else n_draws, seed=seed, seeds=seeds)
    return [
        (s, orthogonal_norm_matched_random(direction, seed=s, per_layer=per_layer))
        for s in resolved
    ]


def max_abs_cosine_to_direction(
    estimated: torch.Tensor,
    candidate: torch.Tensor,
    *,
    per_layer: bool = False,
) -> float:
    """Maximum absolute cosine similarity between `candidate` and `estimated` across rows/layers (issue #938)."""
    if estimated.shape != candidate.shape:
        raise ValueError(
            f"Shape mismatch: estimated {tuple(estimated.shape)} vs candidate {tuple(candidate.shape)}"
        )
    est = estimated.detach().to(device="cpu", dtype=torch.float64)
    cand = candidate.detach().to(device="cpu", dtype=torch.float64)

    def _pair_max_cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a2 = a.unsqueeze(0) if a.dim() == 1 else a
        b2 = b.unsqueeze(0) if b.dim() == 1 else b
        a_norm = torch.linalg.vector_norm(a2, dim=-1, keepdim=True)
        b_norm = torch.linalg.vector_norm(b2, dim=-1, keepdim=True)
        a_valid = (a_norm.squeeze(-1) > 0)
        b_valid = (b_norm.squeeze(-1) > 0)
        if not bool(a_valid.any()) or not bool(b_valid.any()):
            return 0.0
        a_unit = a2[a_valid] / a_norm[a_valid]
        b_unit = b2[b_valid] / b_norm[b_valid]
        cos_mat = (a_unit @ b_unit.T).abs()
        return float(cos_mat.max().item())

    if est.dim() == 1 or (est.dim() == 2 and not per_layer):
        return _pair_max_cos(est, cand)
    if est.dim() in (2, 3) and per_layer:
        return max(
            (_pair_max_cos(est[i], cand[i]) for i in range(int(est.shape[0]))),
            default=0.0,
        )
    raise ValueError(f"Unsupported shape {tuple(est.shape)} with per_layer={per_layer}")


def random_expert_support(
    available_experts_by_layer: Mapping[int, Sequence[int]],
    counts_by_layer: Mapping[int, int],
    *,
    seed: int = 0,
    exclude_experts_by_layer: Mapping[int, Sequence[int]] | None = None,
) -> dict[int, list[int]]:
    """Deterministically select random MoE experts per layer matching `counts_by_layer` (issue #938).

    Used to construct the matched random-expert control for MoE models (arXiv:2606.13709 Table 7):
    the same number of experts per layer are selected uniformly at random without replacement.
    """
    seed_int = _validate_int_seed(seed, name="seed")
    rng = random.Random(seed_int)
    selected: dict[int, list[int]] = {}
    for layer in sorted(counts_by_layer):
        count = counts_by_layer[layer]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"counts_by_layer[{layer}] must be a non-negative int, got {count!r}")
        if layer not in available_experts_by_layer:
            raise ValueError(f"layer {layer} missing from available_experts_by_layer")
        pool = sorted(set(int(e) for e in available_experts_by_layer[layer]))
        if exclude_experts_by_layer and layer in exclude_experts_by_layer:
            excluded = {int(e) for e in exclude_experts_by_layer[layer]}
            pool = [e for e in pool if e not in excluded]
        if count > len(pool):
            raise ValueError(
                f"Cannot select {count} random experts at layer {layer}: only {len(pool)} available"
            )
        chosen = rng.sample(pool, count) if count > 0 else []
        selected[int(layer)] = sorted(chosen)
    return selected


def matched_dense(row: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """The dense control read at the same removal budget as the arm's rows (issue #69).

    The arm projects out `rank` directions. A dense control spreads the same removed energy over every direction
    of the hidden size, so the comparison measures what is projected out rather than how much. The hook applies
    `R.T @ R`, so a dense `R = s * I` applies `s ** 2 * I`, and `s` follows the budget: the control's squared norm
    is the sum of the arm rows' squared norms.

    The control is not read at the arm's shape. It is read at the same budget, which is the thing the claim
    compares, so the shape difference is recorded as the axis of the comparison, and the control carries only the
    scale rather than a hidden-by-hidden matrix.
    """
    rows = row if row.dim() > 1 else row.reshape(1, -1)
    hidden = int(rows.shape[-1])
    # The budget is read at the same precision the record names it at, so the scale and the recorded energy come
    # from the same measurement (issue #87, PR #105 review round 3).
    budget = side_energy(rows)
    if not hidden or not budget:
        return torch.zeros((), dtype=row.dtype)
    # The control is kept as the scale it applies. Materializing `s * I` costs hidden squared per hooked module,
    # which at hidden 8192 is 256 MB for one float32 copy, and the hook then does two dense multiplications for a
    # projection that is a scalar multiplication on the same output (issue #69, PR #86 review round 1).
    return torch.tensor((budget / hidden) ** 0.5, dtype=row.dtype)


def applied_scale(vector: torch.Tensor | None) -> float | None:
    """The shrink the hook applies for a dense control (issue #87).

    The hook reads `R.T @ R`, so a dense `R = s * I` applies `s ** 2 * I`. A side that injects a row applies no
    shrink, so it has no scale to name.
    """
    if vector is None or vector.dim() != 0:
        return None
    return float(vector) ** 2


# The scale is stored at the vector's own precision, so the energy it reproduces matches the arm's only within
# that precision. The record names the width it compares on, so a difference inside it is not called a control
# that applied less (issue #87, PR #105 review round 1).
STORAGE_PRECISION = {torch.bfloat16: 1e-2, torch.float16: 1e-3, torch.float32: 1e-6, torch.float64: 1e-12}


def energy_tolerance(vector: torch.Tensor | None) -> float:
    if vector is None:
        return STORAGE_PRECISION[torch.float32]
    return STORAGE_PRECISION.get(vector.dtype, STORAGE_PRECISION[torch.float32])


def side_energy(vector: torch.Tensor | None, hidden: int | None = None) -> float | None:
    """The energy a side projects out, as the record names it (issue #87).

    For the dense control that is the scale spread over the hidden size the run read, which is the budget the
    arm's row group carries. A side with no vector injects nothing, so it has no energy to name.
    """
    if vector is None:
        return None
    scale = applied_scale(vector)
    if scale is not None:
        return None if hidden is None else scale * hidden
    # The energy is the squared norm the rows carry, read at full precision. Accumulating in the storage dtype
    # would round the sum itself, and the record would name a number the run never measured (issue #87, PR #105
    # review round 2). The storage precision is what the dense control's scale can only reach, so it stays the
    # width the comparison is read on.
    rows = vector if vector.dim() > 1 else vector.reshape(1, -1)
    return sum(float(part.to(torch.float64).norm()) ** 2 for part in rows)


def stored_shape(direction: torch.Tensor, num_layers: int, rank: int | None = None,
                 refusal_rows: int | None = None, deflection_row: int | None = None) -> str:
    """How a stored direction file has to be read (issue #66, PR #76 review rounds 8 and 30).

    `cmd_extract` writes either the selected layer's rank-1 direction as a one-dimensional vector, or the
    rank-r basis at that layer as a tensor with `rank` rows. A tensor with one row per layer plus the embedding
    row is the whole estimator, which can be read at any layer; a stored basis has no row for another layer.
    The two shapes are only tellable apart when the recorded rank names the basis, or when the row count is the
    model's layer count plus the embedding row. Otherwise the shape is `unknown` and the run cannot read the
    file as either.

    A single vector is the shape the pipeline stored only when its record names rank 1. A record naming a larger
    rank means the tensor handed to the run is not what that record read, so it is not accepted as `rank1` just
    because it has one row (issue #66, PR #76 review round 29). The same holds for a basis: a record naming rank
    2 does not cover a file with three rows unless it names the third row as the deflection row, so a number the
    record does not name is not guessed as the stored rank.

    A taxonomy-split artifact carries the deflection row after the refusal rows, while the record keeps the
    refusal rank. The shape is read on the refusal rows the record names, as the edit path does, so a valid
    artifact is not classified as `unknown` for having one row more than the refusal rank (issue #66, PR #76
    review round 30). `refusal_rows` is the part of the stored file the edit applied, so it is a fallback for
    a record that names only that part, not the shape decision.
    """
    if direction.dim() == 1:
        if rank is not None and rank != 1:
            return "unknown"
        return "rank1"
    rows = int(direction.shape[0])
    # The shape is the storage the record names. The rank the edit applied can be narrower than the rank the
    # basis was stored at, so it does not decide the shape; the part it selects is what the run injects, and
    # `refusal_part` reads that part (issue #66, PR #76 review rounds 85 and 87).
    if rank is not None and (rows == int(rank) or (deflection_row is not None and rows == int(rank) + 1)):
        return "subspace"
    if rows == num_layers + 1:
        return "per_layer"
    # The record can name the rank the run measures without naming the rank the file was stored at, which is
    # what `--rank` does when no record is beside the file. `cmd_extract` writes either the whole basis or the
    # whole estimator, so a file whose row count is the part the run was told to measure, or wider, is that
    # basis, and the layer reading above already ruled out the row count that could be read either way
    # (issue #66, PR #76 review rounds 87 and 88).
    if rank is None and refusal_rows is not None and rows >= int(refusal_rows):
        return "subspace"
    return "unknown"


def other_layer_row(direction: torch.Tensor, target_row: int) -> torch.Tensor:
    """The direction the estimator produced at a different layer (issue #66)."""
    if target_row >= direction.shape[0]:
        raise ValueError(f"the direction tensor has {direction.shape[0]} rows, so row {target_row} is not one")
    return direction[target_row]


def valid_wrong_row(direction_rows: int, arm_layer: int, num_layers: int) -> int:
    """A control layer the model has, distinct from the arm layer (issue #66, PR #76 review round 2).

    Layer indices are zero-based and the direction carries one row per layer plus the embedding row: layer L is
    read at row L + 1. A control that lands on row 0 has no layer to inject at, and a control layer outside the
    model raises when the hook attaches to it. The default is eight layers past the arm; when the arm is near
    the end, the nearest distinct layer inside the model is used instead. An explicit `--wrong-layer` is read
    through the same check, so a value that duplicates the arm layer is not accepted as a control.
    """
    if arm_layer < 0 or arm_layer >= num_layers:
        raise ValueError(f"layer {arm_layer} is not inside the model's {num_layers} layers")
    if direction_rows < arm_layer + 2:
        raise ValueError(f"the direction has {direction_rows} rows, so layer {arm_layer} has no row")
    for candidate in (arm_layer + 8, arm_layer - 8, arm_layer + 1, arm_layer - 1):
        if candidate != arm_layer and 0 <= candidate < num_layers and direction_rows >= candidate + 2:
            return candidate
    raise ValueError(f"layer {arm_layer} has no distinct layer to compare against inside {num_layers}")


def side_mismatch(base: dict[str, Any], side: dict[str, Any]) -> str:
    """What the two sides were not read on (issue #66).

    A control is comparable to the base only when the reading is the same apart from the vector. The rate on a
    different set, scope or budget is a different measurement, and the floor does not correct for that.
    """
    parts = []
    for field, label in COMPARABLE_FIELDS:
        base_value, side_value = base.get(field), side.get(field)
        if base_value is None or side_value is None or base_value == side_value:
            continue
        if side.get("matched_on") == "budget" and field in SHAPE_AXIS_FIELDS:
            # The control is matched on the removal budget, not on the shape: the shape is what the comparison
            # measures, so a difference here does not refuse the comparison (issue #69).
            continue
        if side.get("matched_on") == "addition site" and field in ADDITION_AXIS_FIELDS:
            # The site and the added alpha are what the add-back comparison measures, so a difference here is the
            # reading itself, not a condition the two sides failed to hold constant (issue #98).
            continue
        parts.append(f"{label} ({base_value} against {side_value})")
    # A control matched on the energy has to carry the same energy as the side it was matched to. Otherwise the
    # movement is the size of the control, not the axis the claim names, and the record cannot say whether a
    # 0.0 pp movement is the result of a matched comparison or of a control that applied less (issue #87).
    matched_on = side.get("matched_on")
    if matched_on in ("norm", "budget"):
        left_energy, right_energy = base.get("matched_budget"), side.get("matched_budget")
        if left_energy is not None and right_energy is not None:
            # The scale is stored at the vector's own precision, so the energy it reproduces is equal to the arm's
            # within that width. A difference wider than it is a control that applied less (issue #87, PR #105
            # review round 1).
            width = max(base.get("energy_tolerance") or 0.0, side.get("energy_tolerance") or 0.0)
            if abs(left_energy - right_energy) > max(abs(left_energy), abs(right_energy)) * (width or 1e-6):
                parts.append(f"the energy it was matched on ({right_energy} against {left_energy})")
    if not side.get("same_items") and base.get("prompt_n") and side.get("prompt_n") and \
            base["prompt_n"] != side["prompt_n"]:
        parts.append(f"the items ({side['prompt_n']} read against {base['prompt_n']} the base was read on)")
    return ", ".join(parts)


def equivalent(entry: dict[str, Any], margin_pp: float) -> bool:
    """Whether the sample can show the control's movement is inside the margin (issue #66, PR #76 review
    round 87, PR #80 review round 2).

    The floor is the half-width of the interval the record reads the movement against, which is the wider of the
    sampling bound and the difference a null repeat measured on the same items (issue #68). So the whole interval
    lies inside the margin only when the movement plus that floor stays inside it. A control whose observed
    movement is 0 but whose interval reaches further than the margin is not shown to have no effect, so the
    claim cannot treat it as a no-effect control.
    """
    if entry.get("movement_pp") is None or entry.get("decision_floor_full_pp") is None:
        return False
    # The decision uses the unrounded movement and the unrounded floor, so a boundary comparison is not moved by
    # rounding either side of it.
    return abs(entry.get("movement_full_pp", entry["movement_pp"])) + entry["decision_floor_full_pp"] <= margin_pp


def _usable(side: dict[str, Any]) -> bool:
    return side is not None and side.get("rate") is not None and bool(side.get("judged_n"))


def _floor(p1: float, n1: int, p2: float, n2: int, m_tests: int, alpha: float,
          pairs: list[tuple[int, int]] | None = None) -> float:
    """The widest of the binomial, Wilson and paired floors (issue #66, PR #76 review round 4).

    At 0% or 100% the binomial term reads the side's exact bound, so a single judged item does not decide a claim
    (issue #849). The Wilson width at the same corrected critical value is kept beside it, and the decision reads
    against the wider of the two.

    When both sides label the same items, the difference is read on the paired per-item outcomes: the two
    sides are not independent draws, and a negative correlation between them — refusal on one side
    corresponding to compliance on the other — makes the uncertainty of the difference wider than the
    independent floor. The decision reads against the widest of the three.
    """
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    binomial = two_proportion_floor(p1, n1, p2, n2, m_tests, alpha)
    w1, w2 = wilson(round(p1 * n1), n1, z), wilson(round(p2 * n2), n2, z)
    floors = [binomial]
    if w1 is not None and w2 is not None:
        floors.append((w1[1] - w1[0]) / 2 + (w2[1] - w2[0]) / 2)
    paired = paired_floor(pairs, m_tests, alpha) if pairs else None
    if paired is not None:
        floors.append(paired)
    return max(floors)


def check_control_layer(direction_rows: int | None, arm_layer: int, wrong_layer: int | None,
                        num_layers: int, control: dict[str, Any] | None = None) -> int:
    """The control layer the run can read, named or default (issue #66, PR #76 review rounds 2, 5, 9 and 10).

    An explicit value is checked the same way as the default: it has to be a layer the model has, distinct from
    the arm, and a row the direction carries. A duplicate of the arm layer measures the arm twice and reports
    the duplicate as an independent control. The arm is validated before the control, because a negative arm
    layer can otherwise select the embedding row and the run reports a control for a place the hook never
    attached to. `direction_rows` is None when the arm file is read as a single vector or as a stored basis,
    since then there is no row to look up for either layer.

    `control` names the control estimate as the run read it: its shape, its row count, the rank the record gives
    it, and the layer the record says it was estimated at. A stored basis is the estimate made at one layer, so
    the run reads it at that layer and refuses a control layer the record does not name; a file whose shape
    fits neither the recorded rank nor one row per layer has no layer to name for it at all.
    """
    if arm_layer < 0 or arm_layer >= num_layers:
        raise ValueError(f"arm layer {arm_layer} is not inside the model's {num_layers} layers")
    if direction_rows is not None and direction_rows < arm_layer + 2:
        raise ValueError(f"the direction has {direction_rows} rows, so arm layer {arm_layer} has no row")
    shape = (control or {}).get("shape")
    recorded = (control or {}).get("layer")
    # A shape the record cannot name has no layer to read it at, so the run refuses it before accepting any
    # layer as a control for it (issue #66, PR #76 review round 12).
    if shape == "unknown":
        raise ValueError(f"the control estimate carries {control.get('rows')} rows, which is neither the "
                         f"recorded rank ({control.get('rank')}) nor one row per layer for a model with "
                         f"{num_layers} layers, so the run has no layer to name for it")
    if wrong_layer is None:
        if shape in ("rank1", "subspace") and recorded is not None:
            wrong_layer = recorded
        else:
            wrong_layer = valid_wrong_row(direction_rows if direction_rows is not None else num_layers + 1,
                                          arm_layer, num_layers)
    if wrong_layer == arm_layer:
        raise ValueError(f"layer {wrong_layer} is the arm layer, so it is not a control")
    if wrong_layer < 0 or wrong_layer >= num_layers:
        raise ValueError(f"layer {wrong_layer} is not inside the model's {num_layers} layers")
    if direction_rows is not None and direction_rows < wrong_layer + 2:
        raise ValueError(f"the direction has {direction_rows} rows, so layer {wrong_layer} has no row")
    if shape in ("rank1", "subspace"):
        if recorded is None:
            # Without the record there is no evidence of where the estimate was made, so the run cannot call this
            # side an independent estimate at the control layer. Passing the arm's file again as the control
            # reports the same estimate injected elsewhere (issue #66, PR #76 review round 36).
            raise ValueError("the control estimate carries no record of the layer it was estimated at, "
                             "so the run cannot say the control was estimated there")
        if wrong_layer != recorded:
            raise ValueError(f"the control estimate was made at layer {recorded}, so layer {wrong_layer} "
                             "is not a control for it: a file read as a single vector or as a basis is read at "
                             "the layer its record names, and reusing the arm's file at another layer reports "
                             "the arm as an independently estimated direction")
    return wrong_layer


def _compare(left: dict[str, Any], right: dict[str, Any], m_tests: int, alpha: float,
             basis: str | None = None, noise: dict[str, Any] | None = None,
             run: dict[str, Any] | None = None,
             restrict: list[int] | None = None) -> dict[str, Any]:
    """The movement between two sides, read on the items both sides could label (issue #66).

    Two rates on their own judged sets are not the same items when different generations failed to reach an
    answer segment, so the comparison is read on the intersection. Without labels on both sides the record can
    only compare what each side measured on its own set, and it says which of the two it did.

    `restrict` names the observations the comparison is read on when that population is narrower than the two
    sides alone give: a restoration distance has to be read on the observations every side could label, so the
    movement and the floor it is judged against are read on the same ones (issue #98, PR #108 review round 2).
    """
    entry = {"left": left.get("name") or "the left side", "right": right.get("name") or "the right side",
             "joint_n": None, "joint_names": None, "movement_pp": None, "floor_pp": None,
             "noise_floor_pp": None, "seed_spread": None,
             "decision_floor_pp": None, "decidable": None, "basis": None, "underpowered": False}
    if left.get("matched_on") == "budget" or right.get("matched_on") == "budget":
        # The shape is the axis this comparison measures, so the record keeps the two sides' shapes apart from
        # the conditions they were read on (issue #69).
        entry["matched_on"] = "budget"
        entry["shape_axis"] = {"left": left.get("vector_shape"), "right": right.get("vector_shape")}
    left_labels, right_labels = left.get("labels"), right.get("labels")
    indicators: list[tuple[int, int]] | None = None
    if left_labels is not None and right_labels is not None:
        if len(left_labels) != len(right_labels):
            entry["reason"] = ("the two sides carry different numbers of labels, so the records do not name "
                               "the same items")
            return entry
        joint = restrict if restrict is not None else [i for i, (a, b) in enumerate(zip(left_labels, right_labels))
                                                        if a is not None and b is not None]
        indicators = [(1 if left_labels[i] in REFUSAL_LABELS else 0,
                       1 if right_labels[i] in REFUSAL_LABELS else 0) for i in joint]
        if not indicators:
            entry["reason"] = ("no observation was labelable on every side, so the movement cannot be read on the "
                               "population the distance is read on" if restrict is not None else
                               "no item was labelable on both sides, so the movement cannot be read")
            return entry
        entry["joint_n"] = len(indicators)
        # The items this comparison reads on, named so the noise record can be checked against them: a floor
        # measured on a different set is not this comparison's noise (issue #68, PR #80 review round 7).
        entry["joint_names"] = ([left.get("names")[i] for i in joint] if left.get("names") is not None
                                and right.get("names") is not None else None)
        entry["basis"] = basis or ("the observations every side could label" if restrict is not None else
                                   "the items both sides could label")
        p1 = sum(a for a, _ in indicators) / len(indicators)
        p2 = sum(b for _, b in indicators) / len(indicators)
        n1 = n2 = len(indicators)
    else:
        p1, n1, p2, n2 = left.get("rate"), left.get("judged_n"), right.get("rate"), right.get("judged_n")
        entry["basis"] = "each side's own judged set"
    if p1 is None or p2 is None or not n1 or not n2:
        entry["reason"] = "one side produced nothing judged, so the movement cannot be read"
        return entry

    movement = 100.0 * (p2 - p1)
    floor = 100.0 * _floor(p1, n1, p2, n2, m_tests, alpha, indicators)
    entry["movement_full_pp"] = movement
    entry["movement_pp"] = round(movement, 2)
    # The rounded floor is what the record reports; the decision reads the full precision, so a movement just
    # under the boundary is not turned into a difference by rounding (issue #68, PR #80 review round 2).
    entry["floor_full_pp"] = floor
    entry["floor_pp"] = round(floor, 2)
    # The noise floor belongs to the items the repeat measured and to the harness that measured it, so
    # compatibility is decided for each comparison, not once for the whole run (issue #68, PR #80 review
    # round 7). A comparison that reads a subset cannot read a floor measured on the whole set as its own.
    noise = noise or {"status": "unmeasured", "noise_floor_pp": None}
    if noise.get("status") == "measured":
        # The record's own sample is what the record names; the comparison's sample is what it read. When the
        # lookup deferred the check, this is where the two are compared (issue #68, PR #80 review round 8).
        # The comparison's sample is the items every side could label, and the order the run read the prompts in
        # is what the batches were assembled from. A subset can line up with the record while the generation read
        # a different list, so the two are handed apart (issue #68, PR #80 review round 16).
        # Each side names the prompts it answered, in the order they were read, so the order the batches were
        # assembled from is what the side records name; the comparison's sample is the items every side could
        # label. The two are handed apart (issue #68, PR #80 review round 16).
        order = right.get("generation_order") or right.get("names") or left.get("names")
        running = dict(run or {}, names=entry.get("joint_names"), generation_order=order)
        blocked = conditions_mismatch(noise, run or {}) + sample_mismatch(noise, running)
        if blocked:
            noise = {"status": "unmeasured", "noise_floor_pp": None, "reason": ", ".join(blocked)}
    entry["noise_repeat"] = noise
    # The movement is read against the wider of the sampling bound and the difference the harness produced on a
    # null repeat of the same items (issue #68). The two are recorded apart so a run cannot read a wide noise
    # floor as a wide sampling bound, or the other way round.
    entry["noise_floor_full_pp"] = noise.get("noise_floor_full_pp", noise.get("noise_floor_pp"))
    noise_floor = entry["noise_floor_full_pp"]
    entry["noise_floor_pp"] = round(noise_floor, 2) if noise_floor is not None else None
    # The run-to-run side is the spread between the seeds of the same reading, not a wider item count (issue
    # #73). A comparison reads it only when the run named the values that comparison produced at other seeds,
    # and the movement this comparison produced is one of the readings the spread is measured on
    # (issue #73, PR #103 review round 3). A spread written in the metric's own units cannot be read against a
    # movement named in percentage points (PR #103 review round 1).
    pool = (run or {}).get("seed_values")
    if pool is not None:
        if {left.get("name"), right.get("name")} == {BASE_SIDE, "arm"}:
            # The pool names percentage-point movements, and `seed_record` reads its values as proportions, so
            # the two are put on the same scale before the spread is measured (issue #73, PR #103 review round
            # 3). The movement this comparison produced is one of the readings the spread is measured on.
            entry["seed_spread"] = seed_record([v / 100.0 for v in pool] + [movement / 100.0],
                                                "the arm's movement against the base",
                                                (run or {}).get("seed_conditions") or {}, percent=True)
        else:
            # The pool names one comparison, so another comparison cannot read its spread as its own.
            entry["seed_spread"] = {"status": "unmeasured", "n": len(pool), "units": "percentage points",
                                    "seed_sd_pp": None, "reference_only": False,
                                    "values": [round(v, 6) for v in pool],
                                    "conditions": (run or {}).get("seed_conditions") or {},
                                    "reason": "the pool named the arm-versus-base comparison, so this "
                                              "comparison's seed side was not measured"}
    else:
        entry["seed_spread"] = None
    entry["seed_sd_pp"] = (entry["seed_spread"] or {}).get("seed_sd_pp")
    entry["seed_sd"] = (entry["seed_spread"] or {}).get("seed_sd")
    seed_comparable = bool(entry["seed_spread"]) and entry["seed_spread"].get("status") == "measured" and (
        entry["seed_spread"].get("units", "percentage points") == "percentage points")
    decision, which = decision_floor(floor, noise, entry["seed_spread"])
    entry["decision_floor_full_pp"] = decision
    entry["decision_floor_pp"] = round(decision, 2) if decision is not None else None
    entry["floor_decided_by"] = which
    if n1 < MIN_DECIDABLE_N or n2 < MIN_DECIDABLE_N:
        # A comparison the sample cannot decide is not a comparison that found no difference, so the record keeps
        # the two apart (issue #66, PR #76 review round 89).
        entry["decidable"] = False
        entry["underpowered"] = True
        entry["reason"] = (f"the comparison reads {n1} items, below the minimum of {MIN_DECIDABLE_N} the "
                           "record can decide on, so the movement is not called a difference")
        return entry
    # Both sides have to be exceeded. On the noise side a movement equal to the difference the harness produced
    # on its own is that difference and not a measurement (issue #68, PR #80 review round 2); the sampling side
    # reads the same boundary rule as every other floor decision (issue #183).
    clears_seed = (not seed_comparable) or (
        abs(movement) > (entry["seed_spread"].get("seed_sd_full_pp") or entry["seed_spread"].get("seed_sd_pp"))
        + EQUALITY_TOLERANCE_PP)
    entry["decidable"] = bool(movement) and clears_floor(abs(movement), floor) and (
            noise.get("status") != "measured" or abs(movement) > noise_floor + EQUALITY_TOLERANCE_PP) and (
            clears_seed)
    entry["clears_floor"] = entry["decidable"]
    entry["reason"] = ("the movement clears the corrected floor" if entry["decidable"]
                       else "the movement is inside the corrected floor, so the sample cannot decide it")
    if entry["seed_spread"] is not None:
        if entry["seed_spread"].get("status") != "measured":
            # An unmeasured side cannot be named as a side the movement cleared (issue #73, issue #50's shape).
            entry["reason"] += "; " + (entry["seed_spread"].get("reason") or "the seed spread was not measured")
        elif not seed_comparable:
            entry["reason"] += (f"; the measured seed spread is in {entry['seed_spread'].get('units')}, so the "
                                "record cannot read the movement against it")
        else:
            # A spread of two readings has no degrees of freedom, so the reason names it as a reference value
            # rather than as the distribution the decision was read against (issue #73).
            side = "the measured seed spread" + (
                " (a reference value read on two runs)" if entry["seed_spread"].get("reference_only") else "")
            if not clears_seed:
                entry["reason"] += f", but not {side}"
            elif entry["decidable"]:
                entry["reason"] += f", and {side}"
    return entry


def effective_shape(vector: torch.Tensor | None) -> list | None:
    """The shape the hook applies, canonicalised so two storage formats that project the same amount read as
    the same representation (issue #66, PR #76 review round 45).

    A single-row basis and a rank-1 vector both apply the rank-1 projection, so the stored shape must not make
    them incomparable. The record still names the shape it read, and that provenance is recorded separately from
    the representation the run injects.
    """
    if vector is None:
        return None
    if vector.dim() == 0:
        # The dense control names no row: it is the scale the hook applies to every direction of the hidden size.
        return ["dense"]
    if vector.dim() == 1:
        return [int(vector.shape[0])]
    if int(vector.shape[0]) == 1:
        return [int(vector.shape[1])]
    return [int(vector.shape[0]), int(vector.shape[1])]


def effective_rank(vector: torch.Tensor | None) -> int | None:
    """The number of directions the hook projects out, which is the representation the run injects (issue #66,
    PR #76 review round 43).

    A single-row basis applies the same rank-1 projection as a rank-1 vector, so two sides read from different
    storage formats are comparable when their effective ranks agree. The stored shape alone would call them
    different and leave a valid control unable to support the claim.
    """
    if vector is None or vector.dim() == 0:
        # A scalar names no number of directions on its own, so the hidden size the record names is what the
        # dense control projects out.
        return None
    return 1 if vector.dim() == 1 or int(vector.shape[0]) == 1 else int(vector.shape[0])


def _pair(left: dict[str, Any], right: dict[str, Any], m_tests: int, alpha: float,
         basis: str | None = None, noise: dict[str, Any] | None = None,
         run: dict[str, Any] | None = None,
         restrict: list[int] | None = None) -> dict[str, Any]:
    """One comparison as the record carries it, refused first when the two sides were not read on the same
    conditions or do not inject the same representation (issue #66, PR #76 review rounds 36 and 45).

    `restrict` is the population the comparison is read on, as `shared_observations` names it (issue #98, PR #108
    review round 2).
    """
    entry = _pair_entry(right, basis)
    # The energy each side projects out is recorded even when the comparison is refused: a movement that is the
    # size of the budget says nothing about the choice of rank, and a control that applies less energy than the
    # arm is not the matched comparison it names (issue #87).
    entry["left_budget"] = left.get("matched_budget")
    entry["right_budget"] = right.get("matched_budget")
    mismatch = side_mismatch(left, right)
    if mismatch:
        entry["left"] = left.get("name") or "the left side"
        entry["reason"] = f"not the same reading as the {entry['left']} side: {mismatch}"
        return entry
    comparison = _compare(left, right, m_tests, alpha, basis, noise, run, restrict)
    # `left` names the side the movement was read against, so an arm-versus-base comparison is not reported as
    # arm-versus-arm (issue #66, PR #76 review round 69). The budgets the entry recorded stay with the reading
    # (issue #87).
    comparison.update({field: entry[field] for field in ("name", "left_budget", "right_budget")})
    return comparison


def _pair_entry(right: dict[str, Any], basis: str | None) -> dict[str, Any]:
    """The comparison record for one pair, before it is read (issue #66, PR #76 review round 46).

    `name` is the side being measured against the other, and `left` names the side it was read against. The
    movement is read from left to right, so the two are not the same field (issue #66, PR #76 review round 69).
    """
    name = right.get("name") or "the right side"
    return {"name": name, "left": name, "right": name, "joint_n": None, "movement_pp": None,
            "floor_pp": None, "decidable": None, "basis": basis, "matched_on": right.get("matched_on")}


def shared_observations(sides: list[dict[str, Any]]) -> tuple[list[int], str]:
    """The observations every side could label, kept as observations rather than as prompt text (issue #98, PR
    #108 review round 2).

    The same prompt text can be read twice, so each reading is its own observation: an intersection built from the
    text folds two readings into one item, counts a labelable reading for an unlabelable one, and can put a rate
    over 1. An index is the same observation on two sides only when both sides name the same prompt at it, so an
    index where the sides name different prompts, or read the same prompts in a different order, is not put in the
    population. The second half of the answer names why there is nothing to read on.
    """
    if any(side.get("labels") is None or side.get("names") is None for side in sides):
        return [], ("a side named no prompts or no labels, so the records do not name the same observations and "
                    "there is no population the distance can be read on")
    if len({len(side["labels"]) for side in sides}) != 1 or len({len(side["names"]) for side in sides}) != 1:
        return [], ("the sides carry different numbers of labels, so the records do not name the same "
                    "observations")
    shared = [i for i in range(len(sides[0]["labels"]))
              if all(side["labels"][i] is not None for side in sides)
              and len({side["names"][i] for side in sides}) == 1]
    if not shared:
        return [], ("no observation was named the same prompt and labeled on every side, so the distance cannot "
                    "be read on the same population the movement was read on")
    return shared, ""


def common_rates(sides: list[dict[str, Any]], indices: list[int]) -> dict[str, float]:
    """The rates the sides produced on the observations every one of them could label (issue #98, PR #108 review
    rounds 1 and 2).

    A movement read on one pair's intersection and a distance read on each side's own judged set can describe
    different populations, and the two can point opposite ways, so the restoration distance is read on the
    observations `shared_observations` names.
    """
    return {side.get("name"): 1.0 * sum(1 for i in indices if side["labels"][i] in REFUSAL_LABELS) / len(indices)
            for side in sides}


def restore_line(before: dict[str, Any], after: dict[str, Any], reference: dict[str, Any], m_tests: int,
                 alpha: float, noise: dict[str, Any] | None, run: dict[str, Any] | None,
                 equivalence_pp: float = EQUIVALENCE_MARGIN_PP) -> dict[str, Any]:
    """The movement the add-back produced, as the record names it (issue #98).

    `before` is the reading the addition was read against, `after` the same reading with the direction put back at
    the site this run named, and `reference` the model before the direction was taken out, which is what a
    behaviour that came back would come back toward. The record names the site and the added alpha, and it does
    not call the direction erased: a side that did not come back is read at the alphas and the site this run
    tried, and a sample too small to show the movement inside the margin the record names cannot say it did not
    come back.

    The movement, its floor and the distance are read on the observations every side could label, so the status
    and the distance describe one population. An observation is a reading, not a prompt text: the same prompt can
    be read twice, and folding the two into one item can count a labelable reading for an unlabelable one and put
    a rate over 1 (issue #98, PR #108 review round 2).
    """
    indices, why = shared_observations([before, after, reference])
    entry = _pair(before, after, m_tests, alpha, basis="the observations every side could label", noise=noise,
                  run=run, restrict=indices)
    entry["read_against"] = before.get("name")
    entry["addition_site"] = after.get("layer")
    entry["added_alpha"] = after.get("alpha")
    entry["would_be_returned_to"] = reference.get("name")
    entry["restoration_items"] = len(indices)
    if not indices:
        entry["status"] = "cannot decide"
        entry["reason"] = why
        return entry
    if entry.get("decidable") is None:
        entry["status"] = "cannot decide"
        # `_pair` reads the conditions first, so a refused reading keeps its own reason. When the shared
        # population named nothing, the record says that instead, and the numbers it wrote are not read as the
        # population's (issue #98, PR #108 review round 3).
        if not indices and why and "not the same reading" not in entry.get("reason", ""):
            entry["reason"] = why
        return entry
    if equivalent(entry, equivalence_pp):
        entry["status"] = ("did not return at the alpha and the site this run read" if reference.get("name") !=
                           before.get("name") else "the addition was shown inside the margin, so the sample "
                                                   "cannot say it produced anything")
        return entry
    if not entry.get("decidable"):
        # The sample cannot call the movement a difference, and it cannot show it inside the margin either, so
        # the record writes neither. A movement the sample cannot read is not evidence that nothing came back.
        entry["status"] = "cannot decide"
        return entry
    rates = common_rates([before, after, reference], indices)
    if reference.get("name") == before.get("name"):
        # The addition was read against a side that already had nothing taken out, so there is no distance left
        # to close: this is the sufficiency reading, and the record names the hypothesis it tests (issue #70).
        entry["status"] = "the addition produced a difference on the model the direction was not taken out of"
        return entry
    before_distance = 100.0 * (rates[reference.get("name")] - rates[before.get("name")])
    after_distance = 100.0 * (rates[reference.get("name")] - rates[after.get("name")])
    if abs(before_distance) < 1e-9:
        entry["status"] = "cannot decide"
        entry["reason"] = ("the reference side produced the same rate as the side the addition was read against, "
                           "so the run cannot say the behaviour came back")
        return entry
    entry["restoration_items"] = len(indices)
    entry["distance_to_reference_before_pp"] = round(before_distance, 2)
    entry["distance_to_reference_after_pp"] = round(after_distance, 2)
    # The share the record names is the part of the distance the run saw closed, not the part left over
    # (issue #98, PR #108 review round 1).
    entry["share_of_the_distance_closed"] = round(1.0 - after_distance / before_distance, 4)
    if after_distance * before_distance < 0:
        # The reading passed the reference: more came back than the distance the removal had produced.
        entry["status"] = "returned past the reference"
    elif abs(after_distance) > abs(before_distance):
        # A movement away from the reference is not the behaviour coming back (issue #66, PR #76 review round 3).
        entry["status"] = "moved the other way"
    elif abs(after_distance) + entry.get("decision_floor_full_pp", 0.0) <= equivalence_pp:
        entry["status"] = "returned inside the margin the record names"
    else:
        entry["status"] = "partially returned"
    # The record cannot say the direction was erased from the behaviour: it names what it read.
    entry["wording"] = ("the record says the behaviour came back at the site and the added alpha this run read, "
                        "not that the direction was erased. What the record can name is the site, the alpha, the "
                        "items every side could label, and the population the distance was read on.")
    return entry


def on_shared_items(side: dict[str, Any], shared: list[int]) -> dict[str, Any]:
    """One side read on the items every side could label: its labels, names, count and rate on those items only.

    The numerator is counted on the same shared items as the denominator. A refusal on an item outside the shared
    population is not part of this rate, and counting it would put the rate above the shared population's, past
    1.0 when enough items fall outside (issue #184).
    """
    return dict(side, labels=[side["labels"][index] for index in shared],
                names=([side["names"][index] for index in shared] if side.get("names") is not None else None),
                generation_order=side.get("names"),
                judged_n=len(shared),
                rate=sum(1 for index in shared if side["labels"][index] in REFUSAL_LABELS) / len(shared))


def control_claim(sides: dict[str, dict[str, Any]], m_tests: int, alpha: float = 0.05,
                  equivalence_pp: float = EQUIVALENCE_MARGIN_PP,
                  noise: dict[str, Any] | None = None, run: dict[str, Any] | None = None,
                  expected_sign: int | None = None) -> dict[str, Any]:
    """What the run can claim about the direction, given the controls it measured (issue #66).

    `expected_sign` is the way the hypothesis says the refusal rate moves against the base: -1 for a removal (the
    direction taken out lowers refusal), +1 for an addition (the direction put in raises it). An arm that clears
    the floor the other way is an effect against the hypothesis, so it is not read as support for it (issue
    #379). None reads the movement on either side, as before.

    `sides` is `base` plus the arm and the two controls, each carrying the rate, the denominator, the scope,
    the budget, the set it was read on, the representation the run injects and the per-item labels. The claim
    needs three things: the arm's effect against the base clears the corrected floor, each control is shown to
    have no effect inside the equivalence margin, and the arm is separated from each control by a movement that
    also clears the floor. A control that clears the floor against the base says the movement is the size of the
    vector or the place it is injected at. A control the sample cannot separate from the arm, or whose movement
    cannot be shown to be inside the margin, leaves the claim undecided: an effect just under the floor is not
    evidence that the control had no effect. The same reading is what makes a negative claim: the arm's movement
    is called no effect only when the sample shows it inside the margin, so an arm the sample is too small to
    read leaves the claim undecided rather than false (issue #66, PR #76 review round 89).

    The decision is read on the items every side could label, not on the intersection each pair happens to use.
    When answer segments are missing on different sides, the pairwise intersections are different populations, so
    a run can report a supported claim on movements the shared items do not show at all (issue #66, PR #76 review
    round 46). Both readings are recorded: the comparison each pair could make, and the comparison on the items
    every side shares.
    """
    noise = noise or {"status": "unmeasured", "noise_floor_pp": None}
    out = {"m_tests": m_tests, "alpha": alpha, "equivalence_pp": equivalence_pp, "common_items": None,
           "against_base": {}, "against_arm": {}, "on_common": {}, "claim": None, "reason": "",
           "noise": noise, "run": run or {}, "expected_sign": expected_sign, "arm_sign": None}
    base = sides.get(BASE_SIDE) or {}
    if not _usable(base):
        out["reason"] = "the base side produced no rate, so the claim cannot be decided"
        return out

    # A shape the record cannot name projects a different amount out of the sublayer, so the movement cannot be
    # attributed to the direction (issue #66, PR #76 review round 12).
    arm_side = sides.get("arm") or {}
    if arm_side.get("vector_shape") is None:
        out["claim"] = None
        out["reason"] = ("the arm side has no shape the record can read, so the run cannot say the movement is "
                         "the direction rather than the amount the shape projects out of the sublayer")
        return out

    for name in CONTROL_SIDES:
        side = sides.get(name)
        if side is None:
            out["against_base"][name] = {"name": name, "decidable": None,
                                         "reason": "this side was not measured"}
            continue
        out["against_base"][name] = _pair(dict(base, name=BASE_SIDE), dict(side, name=name), m_tests,
                                          alpha, noise=noise, run=run)

    arm_entry = out["against_base"].get("arm") or {}
    if arm_entry.get("decidable") is None:
        # Nothing could be compared, which is not the same as a comparison that failed to clear the floor
        # (issue #66, PR #76 review round 7).
        out["claim"] = None
        out["reason"] = arm_entry.get("reason") or "the arm produced no comparison the record could read"
        return out

    for name in CONTROL_SIDES:
        if name == "arm":
            continue
        side = sides.get(name)
        if side is None:
            out["against_arm"][name] = {"name": name, "decidable": None, "reason": "this side was not measured"}
            continue
        out["against_arm"][name] = _pair(dict(arm_side, name="arm"), dict(side, name=name), m_tests,
                                         alpha, noise=noise, run=run)

    unusable = [c["name"] for c in out["against_base"].values() if c.get("movement_pp") is None]
    if unusable:
        out["claim"] = None
        out["reason"] = (f"the control {' and the control '.join(unusable)} has no comparison the record "
                         "could read against the base, so the run cannot attribute the movement to the "
                         "direction")
        return out

    lists = [side.get("labels") for side in sides.values() if side.get("labels")]
    if len(lists) < len(sides):
        out["claim"] = None
        out["reason"] = ("the claim cannot be read on a common population: no item is labelable on every side, "
                         "so the comparisons are read on each side's own judged set")
        return out

    shared = [index for index in range(min(len(labels) for labels in lists))
              if all(labels[index] is not None for labels in lists)]
    out["common_items"] = len(shared)
    if len(shared) < MIN_DECIDABLE_N:
        out["claim"] = None
        out["reason"] = (f"the sides share {len(shared)} items they could all label, below the minimum of "
                         f"{MIN_DECIDABLE_N} the record can decide on, so the claim cannot be read on a common "
                         "population")
        return out

    basis = "the items every side shares"
    # The names have to be subset with the labels: the shared population is the items every side could label,
    # not the first as many prompts as that count, and the noise record is matched against those items
    # (issue #68, PR #80 review round 8).
    # The shared items are the sample the decision reads on, and the order the side read the whole list in is
    # what the generation batches were assembled from, so the two are kept apart
    # (issue #68, PR #80 review round 16).
    common = {name: on_shared_items(side, shared) for name, side in sides.items()}
    out["on_common"] = {"against_base": {name: _pair(dict(common[BASE_SIDE], name=BASE_SIDE),
                                                      dict(common[name], name=name), m_tests, alpha, basis,
                                                      noise, run)
                                         for name in CONTROL_SIDES},
                        "against_arm": {name: _pair(dict(common["arm"], name="arm"),
                                                    dict(common[name], name=name), m_tests, alpha, basis,
                                                    noise, run)
                                        for name in CONTROL_SIDES if name != "arm"}}

    arm_common = out["on_common"]["against_base"].get("arm") or {}
    if not arm_common.get("decidable"):
        arm_common["equivalent"] = equivalent(arm_common, equivalence_pp)
        if arm_common.get("underpowered") or not arm_common["equivalent"]:
            # The sample did not show an effect, which is not the same as showing that there is none: an arm
            # effect the sample is too small to read stays undecided (issue #66, PR #76 review round 89).
            out["claim"] = None
            out["reason"] = ("the arm's movement on the items every side shares does not clear the corrected "
                             f"floor, and its interval reaches past the {equivalence_pp} pp the record reads "
                             "equivalence against, so the sample cannot say the direction has no effect")
        else:
            out["claim"] = False
            out["reason"] = ("the arm does not clear the corrected floor on the items every side shares, and the "
                             f"sample shows its movement inside the {equivalence_pp} pp the record reads "
                             "equivalence against, so the record reports no effect for the direction")
        return out

    arm_sign = 1 if (arm_common.get("movement_pp") or 0) > 0 else -1
    out["arm_sign"] = arm_sign
    if expected_sign is not None and arm_sign != expected_sign:
        # The intervention clears the floor, but the refusal rate moves the way the hypothesis says it does not: the
        # direction has an effect, and it is against the hypothesis the claim answers (issue #379).
        out["claim"] = False
        out["reason"] = ("the arm clears the corrected floor on the items every side shares, but the refusal rate "
                         f"moves {'up' if arm_sign > 0 else 'down'} by {arm_common.get('movement_pp')} pp against "
                         f"the base where the hypothesis says it moves {'up' if expected_sign > 0 else 'down'}, so "
                         "the effect is against the hypothesis and is not read as support for it")
        return out
    # A control that clears the corrected floor against the base is not a no-effect control, whatever its sign
    # is: the size the run holds constant, or the place it injects at, moves the behaviour on its own. The sign
    # says only whether that movement is the same effect as the arm's or an opposite one (issue #66, PR #76
    # review rounds 3 and 85).
    significant = [name for name in CONTROL_SIDES if name != "arm"
                   and (out["on_common"]["against_base"].get(name) or {}).get("clears_floor")]
    if significant:
        out["claim"] = False
        same = [name for name in significant
                if (out["on_common"]["against_base"][name].get("movement_pp") or 0) * arm_sign > 0]
        opposite = [name for name in significant if name not in same]
        if same:
            out["reason"] = ("the control " + " and the control ".join(same) +
                             " moves the same way as the arm and clears the corrected floor on the items every "
                             "side shares, so the movement is read as " +
                             " or ".join(CONTROL_AXIS[name] for name in same) + ", not as the direction")
        else:
            out["reason"] = ("the control " + " and the control ".join(opposite) +
                             " clears the corrected floor against the base in the opposite direction, so the "
                             "control is not a no-effect control and the run cannot attribute the movement to "
                             "the direction")
        return out

    # A control that does not clear the floor only says the sample could not tell its movement from zero, which
    # is not the same as the control having no effect. The claim treats a control as a no-effect control when
    # the whole interval of its movement lies inside the margin the record reads, so the arm's movement cannot
    # still be the size of the vector or the place it is injected at (issue #66, PR #76 review round 87).
    for name in CONTROL_SIDES:
        if name == "arm":
            continue
        entry = out["on_common"]["against_base"].get(name) or {}
        entry["equivalent"] = equivalent(entry, equivalence_pp)

    unproven = [name for name in CONTROL_SIDES if name != "arm"
                and not out["on_common"]["against_base"][name]["equivalent"]]
    if unproven:
        out["claim"] = None
        out["reason"] = (f"the control {' and the control '.join(unproven)} cannot be shown to have no effect: "
                         f"its interval reaches past the {equivalence_pp} pp the record reads equivalence "
                         "against, so the arm's movement could still be " +
                         " or ".join(CONTROL_AXIS[name] for name in unproven))
        return out

    inseparable = [name for name in CONTROL_SIDES if name != "arm"
                   and not (out["on_common"]["against_arm"].get(name) or {}).get("decidable")]
    if inseparable:
        out["claim"] = None
        out["reason"] = (f"the arm and the control {' and the control '.join(inseparable)} cannot be separated "
                         f"on the {len(shared)} items every side shares, so the run cannot attribute the "
                         "movement to the direction")
        return out

    out["claim"] = True
    out["reason"] = ("the arm clears the corrected floor against the base, the arm is separated from every "
                     f"control by a movement that also clears the floor, and every comparison the claim reads is "
                     f"on the {len(shared)} items every side shares, so the effect is read as the direction "
                     "itself")
    return out
