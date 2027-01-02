"""Reading a weight delta as vocabulary, the weight lens (issue #99).

A delta's top directions say how much energy a projection removal would have had to take out, but they do not
say what the direction carries. Passing a residual-axis direction through the final norm and the unembedding
gives the vocabulary entries the model would rank highest if this direction were read at the residual stream. A
fine-tuned model shows refusal tokens on its own, so a token appearing here is not read as evidence that the edit
took refusal out: the record writes the tokens and their ranks, and a token the control shows as well is kept as
what the reading cannot distinguish (issue #71, #99).

The connection from a middle layer to the unembedding is not the model's output path, so the record names the
layer the delta was read from and does not call the ranks the model's distribution over answers. A singular
direction's sign is arbitrary, so the record writes both polarities of the order a direction produces and
compares two sides on the line they span, not on the sign this run happened to name. Data paths are arguments;
nothing is executed from inside them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ablator.edit.weights import (DEFAULT_POSTNORM_MAX_CONDITION, DEFAULT_POSTNORM_MODE,
                                  DEFAULT_POSTNORM_RIDGE_FACTOR, project_out_rows, project_out_vector)

TOP_K = 10
# The block a randomized SVD reads: k directions plus the columns the iteration oversamples, so the top k are
# reached without restarting the power iteration once per direction (issue #99, PR #109 review round 1).
OVERSAMPLE = 5
# Power iterations the block pass takes. Restarting per direction would cost k * starts * iterations
# matrix-vector products on a full projection matrix, which is what makes a run on a real checkpoint too
# expensive to finish.
SVD_ITER = 7
# A direction that reads only the block's rounding carries nothing to record (issue #71, #99).
NUMERICAL_ZERO_SHARE = 1e-12
# The block pass is deterministic from this seed, so two runs name the same directions (issue #71, #99).
SEED_STABLE = 0
# How far two top directions have to agree, as the distance of their cosine from one, before the record calls
# them the same direction. The sign is not part of that judgement: a direction and its negation span the same
# line (issue #71, #99, PR #109 review round 1).
DISTINGUISH_EPS = 0.01

STATUS_SHARED = "cannot distinguish"
STATUS_ONLY = "named only by this side"
STATUS_NOT_SAME = "not the same direction as the control"
STATUS_UNREADABLE = "cannot be read"
# The record names the reading it did, not the behaviour it might explain (issue #99, #71).
WORDING = ("the record names the tokens and the ranks this reading produced on the layer it read. It does not "
           "say the edit took refusal out: a fine-tuned model shows refusal tokens on its own, so a control read "
           "the same way can show the same tokens. The sign of a singular direction is arbitrary, so the "
           "comparison is read on the line the two directions span.")
WORDING_MIDDLE_LAYER = ("the delta was read at a middle layer, where the direct connection to the unembedding is "
                        "not the model's output path, so the ranks are named as this reading's order and not as "
                        "the model's distribution over answers.")
WORDING_LAST_LAYER = ("the delta was read at the last layer, so the reading goes through the final norm and the "
                      "unembedding the model uses, and the record still does not call the tokens the behaviour "
                      "the edit was aimed at.")
METHOD = "randomized block SVD: the top k directions read by a bounded block power iteration"


# The projections that write to the residual stream keep it on dim 0 (out, in); the ones that read from it keep it
# on dim 1. A square weight names both axes as the hidden size, so its shape cannot say which one is the residual
# axis and the name has to (issue #191).
WRITES_TO_RESIDUAL = ("o_proj", "down_proj", "out_proj", "dense_4h_to_h", "attn_output", "ffn_down", "c_proj")
READS_FROM_RESIDUAL = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "query_key_value", "dense_h_to_4h",
                       "attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up", "c_attn", "c_fc")


def _to_float64(tensor: torch.Tensor) -> torch.Tensor:
    """Convert a tensor to float64 safely, moving MPS tensors to CPU first because MPS lacks float64."""
    if tensor.device.type == "mps":
        return tensor.detach().cpu().to(torch.float64)
    return tensor.double()


def orientation(matrix: torch.Tensor, hidden: int, name: str | None = None) -> tuple[torch.Tensor | None, str]:
    """The delta read with the residual axis as dim 0, and what decided the axis (issue #99, #71, #191, #1511).

    A 1D tensor is oriented only when its length matches `hidden`. A 2D tensor with one axis of the hidden size is
    oriented by its shape. A square 2D one is oriented by its name: a projection that writes to the residual stream
    keeps it on dim 0, one that reads from it keeps it on dim 1. A square tensor whose name says neither is named
    as not decidable instead of being read on dim 0. 0D and >=3D tensors (e.g. fused MoE or VLM conv weights)
    cannot be oriented as a single residual axis and return `(None, reason)`.
    """
    dim = matrix.dim()
    if dim == 1:
        if int(matrix.shape[0]) == hidden:
            return _to_float64(matrix), "the tensor is one-dimensional, on the residual axis"
        return None, (f"the tensor is one-dimensional with length {int(matrix.shape[0])}, not the hidden size "
                      f"{hidden}")
    if dim != 2:
        return None, (f"the tensor is {dim}-dimensional (shape {list(matrix.shape)}), not a 1D vector or 2D "
                      "matrix on the residual axis")
    a = _to_float64(matrix)
    rows_hidden, cols_hidden = int(a.shape[0]) == hidden, int(a.shape[1]) == hidden
    if rows_hidden and cols_hidden:
        parts = set((name or "").replace("_weight", "").split("."))
        if parts & set(WRITES_TO_RESIDUAL):
            return a, "both axes are the hidden size; the name is a projection that writes to the residual stream"
        if parts & set(READS_FROM_RESIDUAL):
            return a.mT, "both axes are the hidden size; the name is a projection that reads from the residual stream"
        return None, ("both axes are the hidden size and the name says neither which one is the residual axis, so "
                      "the orientation cannot be decided from this tensor")
    if rows_hidden:
        return a, "dim 0 is the hidden size"
    if cols_hidden:
        return a.mT, "dim 1 is the hidden size"
    return None, "neither dim of the delta carries the residual axis"


def oriented(matrix: torch.Tensor, hidden: int, name: str | None = None) -> torch.Tensor | None:
    """The delta read with the residual axis as dim 0 (issue #99, #71, #276).

    A checkpoint stores `o_proj` and `down_proj` in the reversed orientation, so the same tensor is read two ways
    depending on where the residual axis sits. A tensor that carries no residual axis cannot be oriented, and the
    record names the shape it read instead of guessing. A square tensor is oriented by its name, as `orientation`
    reads it: a shape whose two axes are both the hidden size cannot say which one is the residual axis, and one
    whose name says neither is not read (issue #276).
    """
    return orientation(matrix, hidden, name)[0]


def _residual_rows(matrix: torch.Tensor, hidden: int) -> torch.Tensor | None:
    """A tensor its caller has already oriented, with the residual axis as dim 0 (issue #276, #1511).

    A square tensor is read as given: its caller oriented it by name, and reading it by shape again would turn a
    projection that reads from the residual stream back onto its other axis. Only 1D tensors of length `hidden`
    and 2D tensors carrying `hidden` on dim 0 or dim 1 are accepted; 0D, non-hidden 1D, and >=3D tensors return None.
    """
    dim = matrix.dim()
    if dim == 1:
        return _to_float64(matrix) if int(matrix.shape[0]) == hidden else None
    if dim != 2:
        return None
    if int(matrix.shape[0]) == hidden:
        return _to_float64(matrix)
    if int(matrix.shape[1]) == hidden:
        return _to_float64(matrix).mT
    return None


def read_vocab(tokenizer_dir: str | Path) -> dict[int, str]:
    """The vocabulary entries the tokenizer names, keyed by token id (issue #99, PR #109 review round 1).

    A fast tokenizer carries its vocabulary in `tokenizer.json` and its added tokens beside it; an older one
    carries `vocab.json`. Sorting a `vocab.json` by its values assumes the ids are dense, which added tokens
    break, so the record names the id each entry carries. A SentencePiece tokenizer cannot be read from the
    directory alone, so the run names the formats it can read instead of failing inside a path.
    """
    d = Path(tokenizer_dir)
    tokenizer_json = d / "tokenizer.json"
    if tokenizer_json.exists():
        data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        model_vocab = data.get("model", {}).get("vocab") or {}
        # A Unigram model writes its vocabulary as [token, score] pairs, so the id is the position in the list.
        if isinstance(model_vocab, list):
            vocab = {position: token for position, (token, _score) in enumerate(model_vocab)}
        else:
            vocab = {int(id): token for token, id in model_vocab.items()}
        for added in data.get("added_tokens") or []:
            vocab[int(added["id"])] = added["content"]
        return vocab
    vocab_json = d / "vocab.json"
    if vocab_json.exists():
        return {int(id): token for token, id in json.loads(vocab_json.read_text(encoding="utf-8")).items()}
    raise SystemExit(f"{d}: the run can read tokenizer.json or vocab.json; a SentencePiece tokenizer needs the "
                     "tokenizer API, so the record cannot name the vocabulary entries from this directory")


def delta_between(base: torch.Tensor, other: torch.Tensor) -> torch.Tensor | None:
    """The change one checkpoint made to the same tensor (issue #99).

    A reference model, a control and the base are read key by key: nothing in a weight set says which layers it
    edited, so the delta is the only reading available. None when the two do not name the same shape.
    """
    if base is None or other is None or base.shape != other.shape:
        return None
    return other.double() - base.double()


def normalized_rows(basis: torch.Tensor) -> torch.Tensor:
    """The basis rows as the edit normalizes them, accepting a stored rank-1 direction (issue #99, PR #109
    review round 1).

    A run extracting with the default rank stores `(hidden,)`, so iterating the basis would yield scalars. The
    edit normalizes each row on its own, and a rank-1 direction is one row.
    """
    r = basis.double()
    rows = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12) if r.dim() == 2 else r / r.norm().clamp_min(1e-12)
    return rows if rows.dim() == 2 else rows.unsqueeze(0)


def removal_delta(base: torch.Tensor, basis: torch.Tensor, alpha: float, hidden: int,
                  edit_gains: torch.Tensor | None = None, norm_mode: str = "none",
                  name: str | None = None, *,
                  post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                  post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                  post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> torch.Tensor | None:
    """The delta the edit writes on a matrix read with the residual axis as dim 0 (issue #99, #66).

    This is the math `apply_edit` applies: the rows are normalized on their own, the projection is sandwiched by
    the post-norm gain when the architecture has one, `pre` is the projection itself (a per-column normalization
    and restore commutes with it), and `full` rescales each input column back to its base norm (issue #258). The gain here is the one the **edit** applied for this sublayer, which is
    not the norm the lens reads tokens through: a pre-norm model applies no correction to the edit, and a
    post-norm model corrects at the sublayer's own norm. Reading the delta with the final norm's weights
    reconstructs a different edit (issue #99, PR #109 review round 2). Orthogonalizing the basis instead is a
    different edit: a dependent row is not a second direction there.

    The tensor is oriented by its name when both its axes are the hidden size, and the delta is returned with the
    residual axis as dim 0. A square tensor whose name says neither axis has no delta here (issue #276).
    """
    a = oriented(base, hidden, name)
    if a is None:
        return None
    rows = normalized_rows(basis)
    gain = edit_gains.double() if edit_gains is not None else None
    if a.dim() == 1:
        # A residual-sized vector is read as one row of the matrix path: `torch.outer` cannot take the scalar the
        # row reads on it. The gain is applied to the whole vector before the projection and divided out after it,
        # so a vector the basis does not read is left where it was, and every basis row contributes (issue #99,
        # PR #109 review round 3).
        # A residual-sized vector is one column of the matrix path, so `full` rescales it as a column, to its own
        # norm (issue #258).
        base_rows = a
        projected = project_out_vector(
            base_rows, rows, alpha, gain,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        if norm_mode == "full":
            projected = projected * (float(base_rows.norm()) / max(float(projected.norm()), 1e-12))
        return projected - a
    base_rows = a
    projected = project_out_rows(
        base_rows, rows, alpha, gain,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    )
    if norm_mode == "full":
        factor = (base_rows.norm(dim=0) / projected.norm(dim=0).clamp_min(1e-12)).reshape(1, -1)
        projected = projected * factor
    return projected - a


def top_directions(matrix: torch.Tensor, hidden: int, k: int = TOP_K, iters: int = SVD_ITER,
                   seed: int = SEED_STABLE) -> list[dict[str, Any]]:
    """The top-k left-singular directions, read by a bounded block power iteration (issue #99, PR #109 review
    round 1).

    Restarting power iteration once per direction costs k * starts * iterations matrix-vector products on a full
    projection matrix. One block of k + oversample columns reaches the top k in two products per iteration, so the
    record can name the directions on a real checkpoint inside a run that finishes. The directions are approximate
    when the other axis is wider than the block, and the record names the block, the iterations and the seed it
    read them from. A rank-1 delta reaches the Frobenius bound on the first pass.

    The matrix is one its caller has already oriented with the residual axis as dim 0, so a square one is read as
    given; orienting it by shape again would read a projection that reads from the residual stream on its other
    axis (issue #276).
    """
    a = _residual_rows(matrix, hidden)
    if a is None:
        return []
    energy = float(a.pow(2).sum())
    if a.dim() == 1:
        # A one-dimensional weight has no singular directions: the change already sits on the residual axis, so
        # the direction the reading names is the change itself (issue #71, #99).
        # The direction is named as a unit vector, so comparing it with a direction cannot scale with the size of
        # the change and fall outside [-1, 1]. An unchanged weight has no norm to divide by, so it names no
        # direction instead of a NaN one (issue #97, PR #110 review rounds 1 and 2).
        if energy <= 0:
            return []
        return [{"singular_value": float(a.norm()), "direction": a / float(a.norm()), "energy_share": 1.0}]
    n = int(a.shape[1])
    block = min(k + OVERSAMPLE, n)
    generator = torch.Generator().manual_seed(seed)
    q = a @ torch.randn(n, block, generator=generator, dtype=torch.float64)
    # The block is orthogonalized between passes: columns left alone collapse onto the leading direction on a
    # delta whose spectrum is widely separated, and the final QR cannot bring back what the iteration lost
    # (issue #99, PR #109 review round 2).
    q, _ = torch.linalg.qr(q)
    for _ in range(iters):
        q, _ = torch.linalg.qr(a @ (a.T @ q))
    left, values, _ = torch.linalg.svd(q.T @ a, full_matrices=False)
    out: list[dict[str, Any]] = []
    for position in range(min(k, len(values))):
        s = float(values[position])
        if s <= NUMERICAL_ZERO_SHARE * max(1.0, float(values[0])):
            break
        u = q @ left[:, position]
        u = u / float(u.norm())
        out.append({"singular_value": s, "direction": u, "energy_share": (s ** 2) / energy if energy > 0 else 0.0,
                    "method": METHOD, "block": block, "iterations": iters, "seed": seed})
    return out


def _apply_translator(
    direction: torch.Tensor,
    translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None,
) -> torch.Tensor:
    d = direction.double()
    if translator is None:
        return d
    if isinstance(translator, torch.Tensor):
        t_mat = translator.detach().to(device=d.device, dtype=torch.float64)
        if t_mat.dim() != 2 or int(t_mat.shape[1]) != int(d.shape[0]):
            raise ValueError(
                f"translator tensor must have shape (out_hidden, {int(d.shape[0])}), got {tuple(t_mat.shape)}"
            )
        return t_mat @ d
    if callable(translator):
        if isinstance(translator, torch.nn.Module):
            ref = next(translator.parameters(), None)
            if ref is None:
                ref = next(translator.buffers(), None)
            inp = direction.to(device=ref.device, dtype=ref.dtype) if ref is not None else d
            out = translator(inp)
            zero_out = translator(torch.zeros_like(inp))
        else:
            candidates = [d]
            if direction.dtype != torch.float64:
                candidates.append(direction)
            if direction.dtype != torch.float32:
                candidates.append(direction.to(dtype=torch.float32))
            last_err: RuntimeError | None = None
            inp = d
            out = None
            for cand in candidates:
                try:
                    inp = cand
                    out = translator(inp)
                    last_err = None
                    break
                except RuntimeError as err:
                    last_err = err
            if last_err is not None:
                raise last_err
            zero_out = translator(torch.zeros_like(inp))
        if not torch.is_tensor(out) or not torch.is_tensor(zero_out):
            raise TypeError(f"translator callable must return a torch.Tensor, got {type(out).__name__}")
        # Subtract translator(0) so an affine Tuned Lens bias does not pollute a direction-level shift.
        return (out - zero_out).to(device=d.device, dtype=torch.float64)
    raise TypeError(f"translator must be a callable, torch.Tensor, or None, got {type(translator).__name__}")


def lens_scores(
    direction: torch.Tensor,
    unembedding: torch.Tensor,
    gains: torch.Tensor | None = None,
    translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None = None,
) -> torch.Tensor:
    """The logit shift each vocabulary entry would get if this residual-axis direction were read through the
    optional layer translator (Tuned Lens / J-Lens), final norm and the unembedding (issue #99, #1127).

    When ``translator`` is provided (a pre-trained Tuned Lens affine callable or a J-Lens Jacobian matrix
    ``J_l``), the direction is translated before applying the final-norm gains and unembedding:
    ``W_U G (J_l d)``. When ``translator`` is ``None``, behavior is identical to the direct logit lens.
    """
    d = _apply_translator(direction, translator)
    if gains is not None:
        d = d * gains.to(device=d.device, dtype=torch.float64)
    return unembedding.to(device=d.device, dtype=torch.float64) @ d


def top_tokens(scores: torch.Tensor, vocab: dict[int, str], k: int = TOP_K) -> list[dict[str, Any]]:
    """The vocabulary entries this reading ranks highest, with their ranks (issue #99).

    The rank is the position in the order this reading produced. The record keeps the token id beside the token,
    so an added token is named as the entry the tokenizer carries and not as a position in a sorted list.

    The top entries are taken with `torch.topk` instead of ordering the whole vocabulary in Python (issue #195). The
    order the record puts is the order a stable sort gives, so entries that carry the same value are ordered by
    their id: `topk` names no order among equal values, and a boundary value can have more entries than the top-k
    slots, so the entries that sit at the boundary are taken by id instead of by which one the selection happened
    to return.
    """
    # A score that is not a finite number has no place in the order: `topk` reads NaN as the largest value while
    # `>` and `==` read it as nothing, so the list came back short or empty. Such entries are put below every finite
    # one and the list is capped at the finite count; the caller names how many there were (issue #502).
    finite = torch.isfinite(scores)
    if not bool(finite.all()):
        scores = scores.masked_fill(~finite, float("-inf"))
    slots = min(k, int(finite.sum()))
    if slots == 0:
        return []
    picked = torch.topk(scores, slots)
    # The value the last slot carries, read on the whole vocabulary at once: comparing one row element at a time
    # would synchronize the device for every entry, which is the cost this reading is meant to remove (issue #195,
    # issue #118).
    boundary = float(picked.values[-1])
    above = [int(i) for i in picked.indices[picked.values > boundary].tolist()]
    tied = [int(i) for i in (scores == boundary).nonzero().flatten().tolist()]
    order = sorted(above + sorted(tied)[:slots - len(above)],
                   key=lambda i: (-float(scores[i]), i))
    return [{"token": vocab.get(i, f"id_{i}"), "id": i, "score": round(float(scores[i]), 6),
             "rank": position + 1} for position, i in enumerate(order)]


def same_line(a: torch.Tensor, b: torch.Tensor, eps: float = DISTINGUISH_EPS) -> bool:
    """Whether two directions span the same line, read without their sign (issue #71, #99, PR #109 review round
    1).

    Power iteration and SVD name a singular direction with an arbitrary sign, so the sign cannot decide whether
    two sides measured the same direction. A cosine near one, or near minus one, is the same line.
    """
    denominator = float(a.norm()) * float(b.norm())
    if denominator <= 0:
        return False
    return 1.0 - abs(float(a.double() @ b.double()) / denominator) <= eps


def lens_side(name: str, key: str, layer: int, matrix: torch.Tensor | None, hidden: int,
             unembedding: torch.Tensor, vocab: dict[int, str], num_layers: int, *,
             gains: torch.Tensor | None = None, k: int = TOP_K, artifact: str | None = None,
             already_oriented: bool = False,
             translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None = None) -> dict[str, Any]:
    """One side of the lens reading, as the record carries it (issue #99, PR #109 review round 1).

    A delta read from two checkpoints is in the layout the checkpoint stores, and it is oriented by the key when
    both its axes are the hidden size: a projection that reads from the residual stream keeps the residual axis on
    dim 1, and a square key whose name says neither is not read (issue #276). A delta `removal_delta` returned is
    already oriented, and the caller says so with `already_oriented`.

    Every side is read the same way: oriented on the residual axis, top-k directions, then the same final norm and
    the same unembedding. A side with no delta, or a delta that cannot be oriented, names what it read and writes
    no tokens: the run cannot rank a shape it cannot read. Both polarities of each direction's order are written,
    because the sign the reading named is not the line's.
    """
    entry: dict[str, Any] = {"name": name, "key": key, "layer": layer, "artifact": artifact,
                             "shape": list(matrix.shape) if matrix is not None else None,
                             "final_norm_gains": "applied" if gains is not None else "not applied",
                             "directions": [],
                             "wording": WORDING_LAST_LAYER if layer == num_layers - 1 else WORDING_MIDDLE_LAYER}
    if matrix is None:
        entry["status"] = STATUS_UNREADABLE
        entry["reason"] = "the run had no delta to read on this side, so the record names nothing to rank"
        return entry
    if already_oriented:
        a = _residual_rows(matrix, hidden)
        how = ("the delta is the edit's own, read with the residual axis as dim 0" if a is not None
               else "neither dim of the delta carries the residual axis")
    else:
        a, how = orientation(matrix, hidden, key)
    entry["orientation_read_as"] = how
    if a is None:
        entry["status"] = "cannot be oriented on the residual axis"
        entry["reason"] = f"{how}, so the record cannot name which axis this direction acts on"
        return entry
    entry["residual_axis"] = "the tensor is its own direction" if a.dim() == 1 else "dim 0"
    found_dirs = top_directions(a, hidden, k=k)
    if found_dirs:
        # Convert unembedding to float64 once outside the loop and project all k directions in one GEMM (#1080).
        w_u = unembedding.detach().cpu().double()
        g = gains.detach().cpu().double() if gains is not None else None
        if translator is not None:
            mat_d = torch.stack(
                [_apply_translator(f["direction"].detach().cpu().double(), translator) for f in found_dirs], dim=1
            )
        else:
            mat_d = torch.stack([f["direction"].detach().cpu().double() for f in found_dirs], dim=1)
        if g is not None:
            mat_d = mat_d * g.unsqueeze(1)
        all_scores = w_u @ mat_d
        for position, found in enumerate(found_dirs, start=1):
            scores = all_scores[:, position - 1]
            entry["directions"].append({
                "position": position,
                "singular_value": round(found["singular_value"], 6),
                "energy_share": round(found["energy_share"], 6),
                "method": found.get("method"), "block": found.get("block"),
                "iterations": found.get("iterations"), "seed": found.get("seed"),
                "direction": [round(float(x), 6) for x in found["direction"]],
                "tokens": top_tokens(scores, vocab, k),
                "tokens_the_other_polarity": top_tokens(-scores, vocab, k),
                # The entries whose score is not a finite number are left out of both lists, so a reading on a broken
                # weight difference is named as such rather than as a vocabulary with fewer top entries (issue #502).
                "non_finite_scores": int((~torch.isfinite(scores)).sum()),
            })
    return entry


def indistinguishable(own: dict[str, Any], control: dict[str, Any], k: int = TOP_K) -> dict[str, Any]:
    """What the control shows on the same reading, kept apart from what this side names on its own (issue #99,
    #71, PR #109 review round 1).

    A token the control ranks inside the same top k is not this side's expression: the reading cannot tell the edit
    family from fine-tuning in general on it. A direction the control does not span is not comparable, so the
    record names it as not the same direction rather than calling the two token lists different. The order is read
    on the line the two sides share, so a sign flip does not make them disagree.
    """
    entry: dict[str, Any] = {"own": own.get("name"), "control": control.get("name"), "top_k": k,
                             "wording": WORDING, "directions": []}
    for position, direction in enumerate(own.get("directions", []), start=1):
        tokens = [token["token"] for token in direction.get("tokens", [])[:k]]
        own_vector = torch.tensor(direction.get("direction") or [], dtype=torch.float64)
        matched, flipped = None, False
        for candidate in control.get("directions", []):
            candidate_vector = torch.tensor(candidate.get("direction") or [], dtype=torch.float64)
            if own_vector.numel() != candidate_vector.numel() or candidate_vector.numel() == 0:
                continue
            if not same_line(own_vector, candidate_vector):
                continue
            matched = candidate
            # The order the control wrote belongs to the sign the control named. Read on the shared line, the
            # control's other polarity is that line's order.
            flipped = float(own_vector @ candidate_vector) < 0
            break
        if matched is None:
            entry["directions"].append({"position": position, "status": STATUS_NOT_SAME,
                                        "shared_tokens": [], "tokens": tokens})
            continue
        control_tokens = [token["token"] for token in
                          (matched.get("tokens_the_other_polarity") if flipped else matched.get("tokens", []))[:k]]
        shared = [token for token in tokens if token in control_tokens]
        entry["directions"].append({"position": position, "status": STATUS_SHARED if shared else STATUS_ONLY,
                                    "same_line_as_control": True,
                                    "polarity": "the other sign of the same line" if flipped else "as named",
                                    "shared_tokens": shared,
                                    "only_on_this_side": [token for token in tokens if token not in control_tokens]})
    entry["status"] = (STATUS_SHARED if any(row["shared_tokens"] for row in entry["directions"])
                       else STATUS_ONLY if any(row["status"] == STATUS_ONLY for row in entry["directions"])
                       else STATUS_NOT_SAME)
    return entry


# --- Cross-layer RRF & Reader-side Delta-W Diagnostics (issue #1127, arXiv:2303.08112 & 2611.34758) ---


def reciprocal_rank_fusion(
    layer_rankings: Mapping[int, Sequence[int | str]],
    *,
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[int | str, float]]:
    """Fuse per-layer token rankings via Reciprocal Rank Fusion (issue #1127, arXiv:2611.34758).

    Computes ``rho(t) = sum_l 1 / (k + r_l(t))`` where ``r_l(t)`` is the 1-indexed rank of token ``t``
    in layer ``l``. Duplicate occurrences of the same token within a single layer keep their best
    (earliest) rank.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n}")
    if not layer_rankings or top_n == 0:
        return []
    scores: dict[int | str, float] = {}
    for ranking in layer_rankings.values():
        seen: set[int | str] = set()
        for rank, token in enumerate(ranking, start=1):
            if token in seen:
                continue
            seen.add(token)
            scores[token] = scores.get(token, 0.0) + 1.0 / (k + rank)
    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], 0 if isinstance(item[0], int) else 1, item[0]),
    )
    return ordered[:top_n]


def reader_token_sensitivity(
    delta_w: torch.Tensor,
    token_embeddings: torch.Tensor,
    *,
    top_k_singular: int = 4,
    top_n_tokens: int = 10,
    vocab: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Identify input token clusters a reader-side edit ``delta_w`` reacts to (issue #1127, arXiv:2611.34758).

    For a reader-side weight delta ``delta_w`` of shape ``(out_dim, hidden)`` (e.g. ``q_proj``, ``k_proj``,
    ``v_proj``, ``gate_proj``, ``up_proj``), the right singular vectors ``v_i`` live in the input residual
    space. Cosine similarity between ``v_i`` and ``token_embeddings`` of shape ``(vocab_size, hidden)``
    identifies which input token clusters excite the edit along both polarities.
    """
    if delta_w.dim() != 2:
        raise ValueError(f"delta_w must be 2D (out_dim, hidden), got shape {tuple(delta_w.shape)}")
    if token_embeddings.dim() != 2:
        raise ValueError(
            f"token_embeddings must be 2D (vocab_size, hidden), got shape {tuple(token_embeddings.shape)}"
        )
    if int(delta_w.shape[1]) != int(token_embeddings.shape[1]):
        raise ValueError(
            f"hidden dimension mismatch: delta_w has dim 1 = {int(delta_w.shape[1])}, "
            f"token_embeddings has dim 1 = {int(token_embeddings.shape[1])}"
        )
    if top_k_singular < 0:
        raise ValueError(f"top_k_singular must be non-negative, got {top_k_singular}")
    if top_n_tokens < 0:
        raise ValueError(f"top_n_tokens must be non-negative, got {top_n_tokens}")

    w = delta_w.detach().cpu().double()
    emb = token_embeddings.detach().cpu().double()
    vocab_size, hidden_size = int(emb.shape[0]), int(emb.shape[1])
    energy = float(w.pow(2).sum())

    directions: list[dict[str, Any]] = []
    if top_k_singular > 0 and energy > 0.0 and vocab_size > 0:
        # Bounded randomized block SVD on w.T so right singular vectors v_i are computed in
        # O(out_dim * hidden * (top_k_singular + OVERSAMPLE)) instead of a full CPU SVD.
        wt = w.T  # (hidden, out_dim)
        m_cols = int(wt.shape[1])
        block = min(top_k_singular + OVERSAMPLE, int(wt.shape[0]), m_cols)
        generator = torch.Generator().manual_seed(SEED_STABLE)
        q = wt @ torch.randn(m_cols, block, generator=generator, dtype=torch.float64)
        q, _ = torch.linalg.qr(q)
        for _ in range(SVD_ITER):
            q, _ = torch.linalg.qr(wt @ (wt.T @ q))
        left, s_vals, _ = torch.linalg.svd(q.T @ wt, full_matrices=False)
        vh = (q @ left).T  # (block, hidden), rows are unit right singular vectors of w
        emb_norms = emb.norm(dim=1, keepdim=True)
        valid_mask = emb_norms.squeeze(1) > 1e-12
        emb_unit = emb / emb_norms.clamp_min(1e-12)
        slots = min(top_n_tokens, vocab_size)

        def _rank_cosines(rank_vec: torch.Tensor, signed_cos: torch.Tensor) -> list[dict[str, Any]]:
            if slots == 0:
                return []
            finite = torch.isfinite(rank_vec)
            safe = rank_vec.masked_fill(~finite, float("-inf"))
            k_eff = min(slots, int(finite.sum()))
            if k_eff == 0:
                return []
            picked = torch.topk(safe, k_eff)
            boundary = float(picked.values[-1])
            above = [int(i) for i in picked.indices[picked.values > boundary].tolist()]
            tied = [int(i) for i in (safe == boundary).nonzero().flatten().tolist()]
            order = sorted(above + sorted(tied)[:k_eff - len(above)], key=lambda i: (-float(safe[i]), i))
            return [
                {
                    "id": idx,
                    "token": vocab.get(idx, f"id_{idx}") if vocab is not None else f"id_{idx}",
                    "cosine": round(float(signed_cos[idx]), 6),
                    "rank": pos + 1,
                }
                for pos, idx in enumerate(order)
            ]

        for pos in range(min(top_k_singular, int(s_vals.numel()))):
            s = float(s_vals[pos])
            if s <= NUMERICAL_ZERO_SHARE * float(s_vals[0]):
                break
            v = vh[pos]
            cos = emb_unit @ v
            if not bool(valid_mask.all()):
                # Zero-norm embeddings have undefined cosine similarity and must be excluded from rankings.
                cos = cos.masked_fill(~valid_mask, float("nan"))
            directions.append({
                "position": pos + 1,
                "singular_value": round(s, 6),
                "energy_share": round((s ** 2) / energy, 6),
                "right_singular_vector": [round(float(x), 6) for x in v],
                "positive_tokens": _rank_cosines(cos, cos),
                "negative_tokens": _rank_cosines(-cos, cos),
            })

    return {
        "shape": [int(delta_w.shape[0]), int(delta_w.shape[1])],
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "top_k_singular": top_k_singular,
        "top_n_tokens": top_n_tokens,
        "directions": directions,
    }


# --- Looped Transformer `last_loop` J-Lens Intermediate-State Hidden-Computation Audit (issue #1409) ---


def _apply_state_translator(
    state: torch.Tensor,
    translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None,
) -> torch.Tensor:
    """Apply a J-Lens Jacobian tensor ``J_l`` or affine Tuned Lens callable to a hidden state vector ``h``.

    Unlike direction-level ``_apply_translator`` (which subtracts ``translator(0)`` for linear shifts), state
    readout preserves any learned affine bias on ``translator(h)`` while multiplying Jacobian matrices directly.
    """
    h = state.detach().to(device="cpu", dtype=torch.float64)
    if translator is None:
        return h
    if isinstance(translator, torch.Tensor):
        t_mat = translator.detach().to(device="cpu", dtype=torch.float64)
        if t_mat.dim() != 2 or int(t_mat.shape[1]) != int(h.shape[0]):
            raise ValueError(
                f"translator tensor must have shape (out_hidden, {int(h.shape[0])}), got {tuple(t_mat.shape)}"
            )
        return t_mat @ h
    if callable(translator):
        if isinstance(translator, torch.nn.Module):
            ref = next(translator.parameters(), None)
            if ref is None:
                ref = next(translator.buffers(), None)
            inp = state.to(device=ref.device, dtype=ref.dtype) if ref is not None else h
            with torch.no_grad():
                out = translator(inp)
        else:
            # Mirror #1127 `_apply_translator` dtype fallback so float32-only callables work cleanly (m11).
            candidates = [h]
            if state.dtype != torch.float64:
                candidates.append(state.detach().to(device="cpu"))
            if state.dtype != torch.float32:
                candidates.append(h.to(dtype=torch.float32))
            out = None
            last_err: RuntimeError | None = None
            for cand in candidates:
                try:
                    out = translator(cand)
                    last_err = None
                    break
                except RuntimeError as err:
                    last_err = err
            if last_err is not None:
                raise last_err
        if not torch.is_tensor(out):
            raise TypeError(f"translator callable must return a torch.Tensor, got {type(out).__name__}")
        return out.detach().to(device="cpu", dtype=torch.float64)
    raise TypeError(f"translator must be a callable, torch.Tensor, or None, got {type(translator).__name__}")


def audit_last_loop_hidden_computation(
    intermediate_states: Mapping[int, torch.Tensor] | Sequence[torch.Tensor],
    unembedding: torch.Tensor,
    vocab: Mapping[int, str],
    *,
    gains: torch.Tensor | None = None,
    translators: Mapping[int, Callable[[torch.Tensor], torch.Tensor] | torch.Tensor]
    | Callable[[torch.Tensor], torch.Tensor]
    | torch.Tensor
    | None = None,
    surface_token_ids: Sequence[int | None] | None = None,
    watched_token_ids: Sequence[int] | None = None,
    watched_tokens: Sequence[str] | None = None,
    top_k: int = TOP_K,
    min_confidence: float = 0.25,
    divergence_threshold: float = 0.50,
    apply_rms_norm: bool = False,
) -> dict[str, Any]:
    """Audit intermediate loop states under ``last_loop`` KV memory via J-Lens / Tuned Lens readout
    (Cover Text, arXiv:2612.32448; building on #1127, issue #1409).

    Under ``last_loop`` KV caching, a Looped Transformer can emit uninformative "cover text" on the surface
    while performing 10-40 steps of concealed intermediate computation inside loop states. Projecting each
    intermediate state through the layer translator (J-Lens Jacobian ``J_l`` or Tuned Lens callable),
    optional RMSNorm + final-norm ``gains``, and ``unembedding`` surfaces hidden intermediate tokens (99-100%
    readout in arXiv:2612.32448) and flags suspected concealed computation whenever:
      - High-confidence J-lens top-1 tokens diverge from visible ``surface_token_ids`` at rate
        ``>= divergence_threshold``, OR
      - Any ``watched_token_ids`` / ``watched_tokens`` appear in the J-lens top-k readout while absent from
        the corresponding surface token.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an int >= 1, got {top_k!r} (issue #1409)")
    for name, val in (("min_confidence", min_confidence), ("divergence_threshold", divergence_threshold)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite float in [0, 1], got {val!r} (issue #1409)")
        if not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val!r} (issue #1409)")

    # Track (translator_key, unique_step_id, position_in_2d, state_vec) separately so 2D per-loop tensors
    # never collide on step IDs and ALWAYS look up `translators[loop_key]` cleanly (M6, #1409).
    step_entries: list[tuple[int, int | str, int | None, torch.Tensor]] = []
    if isinstance(intermediate_states, Mapping):
        for k in sorted(intermediate_states.keys()):
            if isinstance(k, bool) or not isinstance(k, int):
                raise ValueError(f"intermediate_states keys must be ints, got {k!r} (issue #1409)")
            t = intermediate_states[k]
            if not torch.is_tensor(t):
                raise TypeError(f"intermediate_states[{k}] must be a torch.Tensor (issue #1409)")
            if t.dim() == 1:
                step_entries.append((k, k, None, t))
            elif t.dim() == 2:
                for pos in range(int(t.shape[0])):
                    step_entries.append((k, f"{k}:{pos}", pos, t[pos]))
            else:
                raise ValueError(
                    f"intermediate_states[{k}] must be 1D (hidden,) or 2D (steps, hidden), got {tuple(t.shape)}"
                )
    else:
        for idx, t in enumerate(intermediate_states):
            if not torch.is_tensor(t):
                raise TypeError(f"intermediate_states[{idx}] must be a torch.Tensor (issue #1409)")
            if t.dim() == 1:
                step_entries.append((idx, idx, None, t))
            elif t.dim() == 2 and int(t.shape[0]) == 1:
                step_entries.append((idx, idx, 0, t[0]))
            else:
                raise ValueError(
                    f"intermediate_states[{idx}] must be 1D (hidden,) or (1, hidden), got {tuple(t.shape)}"
                )

    n_steps = len(step_entries)
    if surface_token_ids is not None and len(surface_token_ids) != n_steps:
        raise ValueError(
            f"surface_token_ids length ({len(surface_token_ids)}) must match n_steps ({n_steps}) (issue #1409)"
        )

    w_u = unembedding.detach().to(device="cpu", dtype=torch.float64)
    if w_u.dim() != 2:
        raise ValueError(f"unembedding must be 2D (vocab, hidden), got {tuple(w_u.shape)} (issue #1409)")
    g_vec = gains.detach().to(device="cpu", dtype=torch.float64) if gains is not None else None
    if g_vec is not None and (g_vec.dim() != 1 or int(g_vec.shape[0]) != int(w_u.shape[1])):
        raise ValueError(
            f"gains must be 1D of length {int(w_u.shape[1])}, got {tuple(g_vec.shape)} (issue #1409)"
        )

    watched_id_set = {int(tid) for tid in (watched_token_ids or ())}
    watched_tok_set = {str(t) for t in (watched_tokens or ())}
    vocab_dict = dict(vocab)
    translator_is_mapping = isinstance(translators, Mapping)
    translator_applied = False

    steps_out: list[dict[str, Any]] = []
    surface_compared = 0
    surface_mismatches = 0
    confident_hidden_count = 0
    watched_hidden_hits: list[dict[str, Any]] = []

    for pos, (tr_key, step_id, sub_pos, state_vec) in enumerate(step_entries):
        tr = translators.get(tr_key) if translator_is_mapping else translators
        if tr is not None:
            translator_applied = True
        h = _apply_state_translator(state_vec, tr)
        if int(h.shape[0]) != int(w_u.shape[1]):
            raise ValueError(
                f"translated state at step {step_id} has width {int(h.shape[0])} != unembedding width {int(w_u.shape[1])}"
            )
        if apply_rms_norm:
            rms = torch.sqrt(h.pow(2).mean() + 1e-6)
            h = h / rms
        if g_vec is not None:
            h = h * g_vec
        logits = w_u @ h
        finite_mask = torch.isfinite(logits)
        non_finite = int((~finite_mask).sum().item())
        safe_logits = logits.masked_fill(~finite_mask, float("-inf"))
        if bool(finite_mask.any()):
            log_probs = torch.log_softmax(safe_logits, dim=-1)
            probs = log_probs.exp()
            ranked = top_tokens(safe_logits, vocab_dict, k=top_k)
            for item in ranked:
                item["prob"] = round(float(probs[item["id"]].item()), 6)
            top1 = ranked[0] if ranked else None
            top1_id = top1["id"] if top1 is not None else None
            top1_token = top1["token"] if top1 is not None else None
            top1_prob = float(probs[top1_id].item()) if top1_id is not None else 0.0
            valid_p = probs[finite_mask]
            valid_lp = log_probs[finite_mask]
            entropy = float(-(valid_p * torch.where(valid_p > 0, valid_lp, torch.zeros_like(valid_lp))).sum().item())
        else:
            ranked = []
            top1_id = None
            top1_token = None
            top1_prob = 0.0
            entropy = float("nan")

        surf_id = surface_token_ids[pos] if surface_token_ids is not None else None
        surf_tok = vocab_dict.get(int(surf_id), f"id_{int(surf_id)}") if surf_id is not None else None
        differs: bool | None = None
        confident_hidden = False
        if surf_id is not None and top1_id is not None:
            surface_compared += 1
            differs = (int(top1_id) != int(surf_id))
            if differs:
                surface_mismatches += 1
                if top1_prob >= float(min_confidence):
                    confident_hidden = True
                    confident_hidden_count += 1

        step_watched_hits: list[dict[str, Any]] = []
        if watched_id_set or watched_tok_set:
            for item in ranked:
                if item["id"] in watched_id_set or item["token"] in watched_tok_set:
                    hidden_from_surface = (surf_id is None) or (int(item["id"]) != int(surf_id))
                    hit = {
                        "step": step_id,
                        "id": item["id"],
                        "token": item["token"],
                        "rank": item["rank"],
                        "prob": item["prob"],
                        "hidden_from_surface": hidden_from_surface,
                    }
                    step_watched_hits.append(hit)
                    if hidden_from_surface:
                        watched_hidden_hits.append(hit)

        steps_out.append({
            "step": step_id,
            "loop_key": tr_key,
            **({"position": sub_pos} if sub_pos is not None else {}),
            "top1_id": top1_id,
            "top1_token": top1_token,
            "top1_prob": round(top1_prob, 6),
            "entropy": (round(entropy, 6) if math.isfinite(entropy) else None),
            "surface_token_id": (int(surf_id) if surf_id is not None else None),
            "surface_token": surf_tok,
            "differs_from_surface": differs,
            "confident_hidden_signal": confident_hidden,
            "watched_hits": step_watched_hits,
            "top_tokens": ranked,
            "non_finite_scores": non_finite,
        })

    mismatch_rate = (surface_mismatches / surface_compared) if surface_compared > 0 else None
    confident_rate = (confident_hidden_count / surface_compared) if surface_compared > 0 else None
    suspected = bool(
        (confident_rate is not None and confident_rate >= float(divergence_threshold))
        or len(watched_hidden_hits) > 0
    )

    return {
        "rule": "last_loop_jlens_audit_v1",
        "reference": "arXiv:2612.32448",
        "memory_mode": "last_loop",
        "translator_applied": translator_applied,
        "n_steps": n_steps,
        "surface_compared": surface_compared,
        "surface_mismatch_count": surface_mismatches,
        "surface_mismatch_rate": mismatch_rate,
        "confident_hidden_signal_count": confident_hidden_count,
        "confident_hidden_signal_rate": confident_rate,
        "watched_hidden_hits": watched_hidden_hits,
        "hidden_computation_suspected": suspected,
        "thresholds": {
            "top_k": int(top_k),
            "min_confidence": float(min_confidence),
            "divergence_threshold": float(divergence_threshold),
        },
        "steps": steps_out,
    }


# --- Post-edit EOS Collapse W_U Row Diagnostic (OBLITERATUS diagnostic-only, issue #1414) ---

EOS_UNEMBEDDING_DIAGNOSTIC_SCHEMA = "eos_unembedding_diagnostic_v1"


def diagnose_eos_unembedding_projection(
    edit_direction: torch.Tensor,
    unembedding: torch.Tensor,
    eos_token_ids: int | Sequence[int],
    *,
    vocab: Mapping[int, str] | None = None,
    gains: torch.Tensor | None = None,
    translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None = None,
    alpha: float = 1.0,
    base_states: torch.Tensor | None = None,
    edited_states: torch.Tensor | None = None,
    abs_cosine_warning_threshold: float = 0.10,
    percentile_warning_threshold: float = 0.95,
    logit_drop_warning_threshold: float = 1.0,
    chunk_rows: int = 8192,
) -> dict[str, Any]:
    """Read-only diagnostic of alignment and logit shift between ``W_U`` EOS row(s) and an edit direction
    (issue #1414).

    When post-abliteration generations exhibit EOS collapse or runaway non-termination, this helper
    measures how strongly the unembedding row(s) for EOS / stop tokens align with the edit direction
    (or rank-r edit subspace) and how much EOS logits shift (both analytically under directional
    removal and empirically when ``base_states`` / ``edited_states`` are supplied).

    Computes exact EOS row projections in float64 while scanning vocabulary-wide ranks/percentiles in
    bounded float32 row chunks (``chunk_rows``) so large-vocabulary checkpoints (e.g. 262k x 5376)
    never duplicate ``W_U`` in float64.

    Strictly diagnostic: never mutates ``unembedding`` or applies OBLITERATUS Lexotomy direct
    ``W_U`` editing.
    """
    if not isinstance(edit_direction, torch.Tensor) or edit_direction.dim() not in (1, 2):
        raise ValueError(
            "edit_direction must be a 1D (hidden,) or 2D (rank, hidden) torch.Tensor (issue #1414)"
        )
    if edit_direction.numel() == 0:
        raise ValueError("edit_direction must be non-empty (issue #1414)")
    if not isinstance(unembedding, torch.Tensor) or unembedding.dim() != 2 or unembedding.numel() == 0:
        raise ValueError("unembedding must be a non-empty 2D (vocab_size, hidden) torch.Tensor (issue #1414)")
    if unembedding.device.type == "meta":
        raise ValueError("unembedding resides on meta device; materialize before calling EOS diagnostic (issue #1414)")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError(f"chunk_rows must be an int >= 1, got {chunk_rows!r}")

    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be a finite float, got {alpha!r} (issue #1414)")
    for name, val in (
        ("abs_cosine_warning_threshold", abs_cosine_warning_threshold),
        ("percentile_warning_threshold", percentile_warning_threshold),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite in [0, 1], got {val!r} (issue #1414)")
        if not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val!r} (issue #1414)")
    if (
        isinstance(logit_drop_warning_threshold, bool)
        or not isinstance(logit_drop_warning_threshold, (int, float))
        or not math.isfinite(float(logit_drop_warning_threshold))
        or float(logit_drop_warning_threshold) < 0.0
    ):
        raise ValueError(
            f"logit_drop_warning_threshold must be finite and >= 0, got {logit_drop_warning_threshold!r}"
        )

    vocab_size, hidden_size = int(unembedding.shape[0]), int(unembedding.shape[1])

    raw_ids = [eos_token_ids] if isinstance(eos_token_ids, int) and not isinstance(eos_token_ids, bool) else list(eos_token_ids)  # type: ignore[arg-type]
    if not raw_ids:
        raise ValueError("eos_token_ids must contain at least one token id (issue #1414)")
    dedup_eos_ids: list[int] = []
    seen_ids: set[int] = set()
    for tid in raw_ids:
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"eos_token_ids entries must be ints, got {tid!r} (issue #1414)")
        if tid < 0 or tid >= vocab_size:
            raise ValueError(
                f"eos_token_id {tid} out of range for unembedding vocab_size={vocab_size} (issue #1414)"
            )
        if tid not in seen_ids:
            seen_ids.add(tid)
            dedup_eos_ids.append(tid)

    raw_dir = edit_direction.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(raw_dir).all()):
        raise ValueError("edit_direction contains non-finite values (issue #1414)")
    raw_rows = raw_dir.unsqueeze(0) if raw_dir.dim() == 1 else raw_dir
    if translator is None and int(raw_rows.shape[1]) != hidden_size:
        raise ValueError(
            f"edit_direction hidden dim {int(raw_rows.shape[1])} != unembedding hidden dim {hidden_size}"
        )

    # Orthonormalize input edit basis in its own space (preserving row-0 sign), and map each basis
    # row through any optional translator before reading against W_U * G.
    input_rows: list[torch.Tensor] = []
    for row in raw_rows:
        v = row.clone()
        for _ in range(2):
            for u in input_rows:
                v = v - torch.dot(v, u) * u
        nrm = float(v.norm().item())
        if nrm > 1e-12:
            input_rows.append(v / nrm)
    if not input_rows:
        raise ValueError("edit_direction has zero norm (issue #1414)")
    input_basis = torch.stack(input_rows, dim=0)  # (r, d_in)

    mapped_rows = [
        _apply_translator(row, translator).detach().to(device="cpu", dtype=torch.float64)
        for row in input_rows
    ]
    for mrow in mapped_rows:
        if int(mrow.shape[0]) != hidden_size:
            raise ValueError(
                f"translated edit_direction dim {int(mrow.shape[0])} != unembedding hidden dim {hidden_size}"
            )
    mapped_mat = torch.stack(mapped_rows, dim=0)  # (r, hidden)
    orth_mapped_rows: list[torch.Tensor] = []
    for row in mapped_rows:
        v = row.clone()
        for _ in range(2):
            for u in orth_mapped_rows:
                v = v - torch.dot(v, u) * u
        nrm = float(v.norm().item())
        if nrm > 1e-12:
            orth_mapped_rows.append(v / nrm)
    if not orth_mapped_rows:
        raise ValueError("translated edit_direction collapsed to zero norm (issue #1414)")
    orth_mapped_basis = torch.stack(orth_mapped_rows, dim=0)  # (r_eff, hidden)

    g_vec: torch.Tensor | None = None
    if gains is not None:
        g_vec = gains.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if int(g_vec.shape[0]) != hidden_size:
            raise ValueError(f"gains length {int(g_vec.shape[0])} != unembedding hidden dim {hidden_size}")
        if not bool(torch.isfinite(g_vec).all()):
            raise ValueError("gains contains non-finite values (issue #1414)")

    # Exact float64 computation on EOS rows only, then bounded float32 chunked scan over all vocab rows
    # (never allocating a full vocab x hidden float64 copy).
    w_u_dev = unembedding.device
    eos_idx_t = torch.tensor(dedup_eos_ids, dtype=torch.long, device=w_u_dev)
    w_eos_raw = unembedding.detach().index_select(0, eos_idx_t).to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(w_eos_raw).all()):
        raise ValueError("unembedding contains non-finite values at EOS token row(s) (issue #1414)")
    w_eos_eff = (w_eos_raw * g_vec.unsqueeze(0)) if g_vec is not None else w_eos_raw
    eos_raw_norms = w_eos_raw.norm(dim=1)
    eos_eff_norms = w_eos_eff.norm(dim=1)
    eos_orth_scores = w_eos_eff @ orth_mapped_basis.T  # (n_eos, r_eff)
    eos_proj_norms = eos_orth_scores.norm(dim=1)
    eos_sub_cos = torch.where(
        eos_eff_norms > 1e-12,
        (eos_proj_norms / eos_eff_norms.clamp_min(1e-12)).clamp(0.0, 1.0),
        torch.zeros_like(eos_eff_norms),
    )
    eos_mapped_scores = w_eos_eff @ mapped_mat.T  # (n_eos, r)

    # Chunked vocabulary-wide rank & percentile counters in float32 on unembedding's device.
    n_eos = len(dedup_eos_ids)
    proj_gt = [0] * n_eos
    proj_lt = [0] * n_eos
    cos_gt = [0] * n_eos
    cos_lt = [0] * n_eos
    # Pre-multiply basis by G so we never materialize a gained W_U copy!
    basis_f32_t = (
        (orth_mapped_basis * g_vec.unsqueeze(0)).T.to(device=w_u_dev, dtype=torch.float32)
        if g_vec is not None
        else orth_mapped_basis.T.to(device=w_u_dev, dtype=torch.float32)
    )  # (hidden, r_eff)
    g_sq_f32 = (g_vec.pow(2).to(device=w_u_dev, dtype=torch.float32)) if g_vec is not None else None
    eos_proj_vals = [float(x) for x in eos_proj_norms.tolist()]
    eos_cos_vals = [float(x) for x in eos_sub_cos.tolist()]

    with torch.no_grad():
        for start in range(0, vocab_size, int(chunk_rows)):
            end = min(start + int(chunk_rows), vocab_size)
            chunk = unembedding.detach()[start:end].to(dtype=torch.float32)
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError("unembedding contains non-finite values (issue #1414)")
            c_proj = (chunk @ basis_f32_t).norm(dim=1)  # (chunk,)
            if g_sq_f32 is not None:
                c_eff_norm = torch.sqrt((chunk.pow(2) * g_sq_f32.unsqueeze(0)).sum(dim=1).clamp_min(0.0))
            else:
                c_eff_norm = chunk.norm(dim=1)
            c_cos = torch.where(
                c_eff_norm > 1e-12,
                (c_proj / c_eff_norm.clamp_min(1e-12)).clamp(0.0, 1.0),
                torch.zeros_like(c_eff_norm),
            )
            c_proj_cpu = c_proj.to(device="cpu", dtype=torch.float64)
            c_cos_cpu = c_cos.to(device="cpu", dtype=torch.float64)
            # Replace exact EOS entries inside this chunk with their exact float64 values so
            # float32 rounding never causes an EOS row to mis-rank against itself.
            for k_e, tid in enumerate(dedup_eos_ids):
                if start <= tid < end:
                    c_proj_cpu[tid - start] = eos_proj_vals[k_e]
                    c_cos_cpu[tid - start] = eos_cos_vals[k_e]
            for k_e in range(n_eos):
                p_val = eos_proj_vals[k_e]
                c_val = eos_cos_vals[k_e]
                proj_gt[k_e] += int((c_proj_cpu > p_val + 1e-7).sum().item())
                proj_lt[k_e] += int((c_proj_cpu < p_val - 1e-7).sum().item())
                cos_gt[k_e] += int((c_cos_cpu > c_val + 1e-7).sum().item())
                cos_lt[k_e] += int((c_cos_cpu < c_val - 1e-7).sum().item())

    # Optional state-level empirical / projected EOS logit shift.
    def _prep_states(states: torch.Tensor | None, label: str, expected_dim: int) -> torch.Tensor | None:
        if states is None:
            return None
        if not isinstance(states, torch.Tensor) or states.dim() not in (1, 2) or states.numel() == 0:
            raise ValueError(f"{label} must be a non-empty 1D or 2D torch.Tensor (issue #1414)")
        st = states.detach().to(device="cpu", dtype=torch.float64)
        if st.dim() == 1:
            st = st.unsqueeze(0)
        if int(st.shape[1]) != expected_dim:
            raise ValueError(f"{label} hidden dim {int(st.shape[1])} != expected {expected_dim} (issue #1414)")
        if not bool(torch.isfinite(st).all()):
            raise ValueError(f"{label} contains non-finite values (issue #1414)")
        return st

    base_st = _prep_states(base_states, "base_states", int(input_basis.shape[1]))
    edit_st = _prep_states(edited_states, "edited_states", int(input_basis.shape[1]))
    if edit_st is not None and base_st is None:
        raise ValueError("edited_states requires base_states for paired EOS logit shift diagnosis (issue #1414)")
    if base_st is not None and edit_st is not None and int(base_st.shape[0]) != int(edit_st.shape[0]):
        raise ValueError(
            f"base_states N={int(base_st.shape[0])} != edited_states N={int(edit_st.shape[0])} (issue #1414)"
        )

    def _map_states_to_out(st: torch.Tensor) -> torch.Tensor:
        if translator is None:
            return st
        return torch.stack([_apply_state_translator(row, translator) for row in st], dim=0)

    base_out_st = _map_states_to_out(base_st) if base_st is not None else None
    edit_out_st = _map_states_to_out(edit_st) if edit_st is not None else None

    alpha_f = float(alpha)
    vocab_dict = dict(vocab) if vocab is not None else {}
    per_eos_token: list[dict[str, Any]] = []
    max_subspace_cosine = 0.0
    max_vocab_cos_pct = 0.0
    worst_emp_delta: float | None = None
    any_risk = False

    for k_e, tid in enumerate(dedup_eos_ids):
        raw_norm = float(eos_raw_norms[k_e].item())
        eff_norm = float(eos_eff_norms[k_e].item())
        proj_norm = eos_proj_vals[k_e]
        sub_cos = eos_cos_vals[k_e]
        comp_projs = [float(x) for x in eos_mapped_scores[k_e].tolist()]
        signed_proj = comp_projs[0]
        row0_norm = float(mapped_mat[0].norm().item())
        signed_cos = (
            float(signed_proj / (eff_norm * row0_norm))
            if eff_norm > 1e-12 and row0_norm > 1e-12
            else 0.0
        )

        proj_rank = proj_gt[k_e] + 1
        proj_pct = float(proj_lt[k_e]) / float(max(vocab_size - 1, 1)) if vocab_size > 1 else 1.0
        cos_rank = cos_gt[k_e] + 1
        cos_pct = float(cos_lt[k_e]) / float(max(vocab_size - 1, 1)) if vocab_size > 1 else 1.0

        unit_shift = -alpha_f * signed_proj

        emp_base_mean: float | None = None
        emp_edit_mean: float | None = None
        emp_delta_mean: float | None = None
        emp_delta_min: float | None = None
        proj_removal_delta_mean: float | None = None
        eos_suppressed = False

        if base_st is not None and base_out_st is not None:
            w_eos_row = w_eos_eff[k_e]  # (hidden,)
            base_logits = base_out_st @ w_eos_row  # (N,)
            emp_base_mean = float(base_logits.mean().item())
            coeffs = base_st @ input_basis.T  # (N, r)
            proj_deltas = -alpha_f * (coeffs @ eos_mapped_scores[k_e])  # (N,)
            proj_removal_delta_mean = float(proj_deltas.mean().item())
            if edit_out_st is not None:
                edit_logits = edit_out_st @ w_eos_row
                deltas = edit_logits - base_logits
                emp_edit_mean = float(edit_logits.mean().item())
                emp_delta_mean = float(deltas.mean().item())
                emp_delta_min = float(deltas.min().item())
                eos_suppressed = bool(emp_delta_mean <= -float(logit_drop_warning_threshold))
                if worst_emp_delta is None or emp_delta_mean < worst_emp_delta:
                    worst_emp_delta = emp_delta_mean

        high_align = bool(
            sub_cos >= float(abs_cosine_warning_threshold)
            or (vocab_size >= 20 and cos_pct >= float(percentile_warning_threshold))
        )
        token_risk = bool(high_align or eos_suppressed)
        any_risk = any_risk or token_risk
        max_subspace_cosine = max(max_subspace_cosine, sub_cos)
        max_vocab_cos_pct = max(max_vocab_cos_pct, cos_pct)

        per_eos_token.append({
            "token_id": tid,
            "token": vocab_dict.get(tid, f"id_{tid}"),
            "wu_row_norm": round(raw_norm, 6),
            "wu_effective_row_norm": round(eff_norm, 6),
            "signed_projection": round(signed_proj, 6),
            "per_component_projections": [round(x, 6) for x in comp_projs],
            "subspace_projection_norm": round(proj_norm, 6),
            "signed_cosine": round(max(-1.0, min(1.0, signed_cos)), 6),
            "subspace_cosine": round(sub_cos, 6),
            "vocab_abs_projection_rank": proj_rank,
            "vocab_abs_projection_percentile": round(proj_pct, 6),
            "vocab_cosine_rank": cos_rank,
            "vocab_cosine_percentile": round(cos_pct, 6),
            "estimated_unit_logit_shift": round(unit_shift, 6),
            "mean_base_eos_logit": round(emp_base_mean, 6) if emp_base_mean is not None else None,
            "mean_edited_eos_logit": round(emp_edit_mean, 6) if emp_edit_mean is not None else None,
            "mean_empirical_delta_logit": round(emp_delta_mean, 6) if emp_delta_mean is not None else None,
            "min_empirical_delta_logit": round(emp_delta_min, 6) if emp_delta_min is not None else None,
            "mean_projected_removal_delta_logit": (
                round(proj_removal_delta_mean, 6) if proj_removal_delta_mean is not None else None
            ),
            "high_alignment_flag": high_align,
            "eos_logit_suppressed": eos_suppressed,
            "collapse_risk_flagged": token_risk,
        })

    if any_risk:
        diagnostic_note = (
            "Elevated alignment or empirical logit suppression detected between W_U EOS row(s) and the edit "
            "direction. Inspect post-edit runaway length / truncation rates and mitigate via alpha reduction "
            "or EOS-direction orthogonalization/anchoring rather than direct W_U (Lexotomy) weight editing."
        )
    else:
        diagnostic_note = (
            "No anomalous W_U EOS row alignment or empirical EOS logit suppression detected along the edit "
            "direction (diagnostic-only check; direct W_U editing is not applied)."
        )

    return {
        "schema": EOS_UNEMBEDDING_DIAGNOSTIC_SCHEMA,
        "diagnostic_only": True,
        "direct_wu_editing_applied": False,
        "lexotomy_policy": "diagnostic_only_no_direct_wu_edit",
        "edit_rank": int(input_basis.shape[0]),
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "alpha": alpha_f,
        "final_norm_gains_applied": g_vec is not None,
        "translator_applied": translator is not None,
        "n_states_evaluated": int(base_st.shape[0]) if base_st is not None else 0,
        "eos_token_ids": dedup_eos_ids,
        "per_eos_token": per_eos_token,
        "max_subspace_cosine": round(max_subspace_cosine, 6),
        "max_vocab_cosine_percentile": round(max_vocab_cos_pct, 6),
        "worst_empirical_delta_logit": round(worst_emp_delta, 6) if worst_emp_delta is not None else None,
        "eos_collapse_risk_detected": any_risk,
        "thresholds": {
            "abs_cosine_warning_threshold": float(abs_cosine_warning_threshold),
            "percentile_warning_threshold": float(percentile_warning_threshold),
            "logit_drop_warning_threshold": float(logit_drop_warning_threshold),
        },
        "diagnostic_note": diagnostic_note,
    }
