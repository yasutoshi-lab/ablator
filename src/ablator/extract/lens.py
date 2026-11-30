"""Reading a weight delta as vocabulary, the weight lens (issue #99).

A delta's top directions say how much energy a projection removal would have had to take out, but they do not
say what the direction carries. Passing a residual-axis direction through the final norm and the unembedding
gives the vocabulary entries the model would rank highest if that direction were read at the residual stream. A
fine-tuned model shows refusal tokens on its own, so a token appearing here is not read as evidence that the edit
took refusal out: the record writes the tokens and their ranks, and a token the control shows as well is kept as
what the reading cannot distinguish (issue #71, #99).

The connection from a middle layer to the unembedding is not the model's output path, so the record names the
layer the delta was read from and does not call the ranks the model's distribution over answers. Data paths are
arguments; nothing is executed from inside them.
"""

from __future__ import annotations

from typing import Any

import torch

POWER_ITERS = 40
TOP_K = 10
# A delta whose top direction is only floating-point error carries no direction to read (issue #71).
NUMERICAL_ZERO_SHARE = 1e-12
MAX_STARTS = 64
# The seeds the power iteration can start from are fixed per matrix, so two runs name the same direction
# (issue #71).
SEED_STABLE = 0

STATUS_SHARED = "cannot distinguish"
STATUS_ONLY = "named only by this side"
# The record names the reading it did, not the behaviour it might explain (issue #99, #71).
WORDING = ("the record names the tokens and the ranks this reading produced on the layer it read. It does not "
           "say the edit took refusal out: a fine-tuned model shows refusal tokens on its own, so a control read "
           "the same way can show the same tokens.")
WORDING_MIDDLE_LAYER = ("the delta was read at a middle layer, where the direct connection to the unembedding is "
                        "not the model's output path, so the ranks are named as this reading's order and not as "
                        "the model's distribution over answers.")
WORDING_LAST_LAYER = ("the delta was read at the last layer, so the reading goes through the final norm and the "
                      "unembedding the model uses, and the record still does not call the tokens the behaviour "
                      "the edit was aimed at.")


def delta_between(base: torch.Tensor, other: torch.Tensor) -> torch.Tensor | None:
    """The change one checkpoint made to the same tensor (issue #99).

    A reference model, a control and the base are read key by key: nothing in a weight set says which layers it
    edited, so the delta is the only reading available. None when the two do not name the same shape.
    """
    if base is None or other is None or base.shape != other.shape:
        return None
    return other.double() - base.double()


def orthogonalized(basis: torch.Tensor) -> list[torch.Tensor]:
    """The basis rows made orthogonal, dropping a row that is dependent on the others (issue #99, #71).

    A direction file can carry a deflection vector beside the components it was built from, so its rows are not
    orthogonal: summing squared dot products over non-orthogonal rows is not the projection onto the span and can
    count the same energy twice.
    """
    vectors: list[torch.Tensor] = []
    for row in basis.double():
        v = row.clone()
        for q in vectors:
            v = v - float(v @ q) * q
        n = float(v.norm())
        if n > NUMERICAL_ZERO_SHARE:
            vectors.append(v / n)
    return vectors


def removal_delta(base: torch.Tensor, basis: torch.Tensor, alpha: float, hidden: int) -> torch.Tensor | None:
    """The delta the projection removal writes on a matrix read with the residual axis as dim 0 (issue #99, #66).

    The hook subtracts `alpha * proj(x)`, so the weight edit that reproduces it sets the basis components of the
    residual axis to zero. Reading the top directions of that delta is what names the directions the removal used:
    for a rank-1 basis the top direction is the row itself.
    """
    a = oriented(base, hidden)
    if a is None:
        return None
    out = torch.zeros_like(a)
    for row in orthogonalized(basis):
        # The component the row reads is a vector over the other axis of the matrix, so the delta the removal
        # writes is the outer product of the row and what it read. A one-dimensional weight reads one scalar.
        read = row @ a
        out = out - (float(read) * row if read.dim() == 0 else torch.outer(row, read))
    return alpha * out


def oriented(matrix: torch.Tensor, hidden: int) -> torch.Tensor | None:
    """The delta read with the residual axis as dim 0 (issue #99, #71).

    A checkpoint stores `o_proj` and `down_proj` in the reversed orientation, so the same tensor is read two ways
    depending on where the residual axis sits. A tensor that carries no residual axis cannot be oriented, and the
    record names the shape it read instead of guessing.
    """
    a = matrix.double()
    if a.dim() == 1:
        # A layer norm weight already sits on the residual axis.
        return a
    if a.shape[0] == hidden:
        return a
    if a.shape[1] == hidden:
        return a.mT
    return None


def _candidate_seeds(a: torch.Tensor) -> list[torch.Tensor]:
    """Seeds the power iteration can start from, in the order the reading tries them (issue #71, #99).

    A seed the matrix annihilates reaches no direction, and a fixed seed can sit in an invariant subspace that
    misses the top singular direction, so the reading tries fixed seeds and then a bounded set of deterministic
    random ones.
    """
    seeds = [torch.ones(a.shape[1], dtype=torch.float64) / a.shape[1] ** 0.5]
    row_norms = a.norm(dim=1)
    r = int(torch.argmax(row_norms))
    if float(row_norms[r]) > 0:
        seeds.append(a[r] / float(row_norms[r]))
    e = torch.zeros(a.shape[1], dtype=torch.float64)
    e[0] = 1.0
    seeds.append(e)
    g = torch.Generator().manual_seed(SEED_STABLE)
    while len(seeds) < MAX_STARTS:
        seeds.append(torch.randn(a.shape[1], generator=g, dtype=torch.float64))
    return seeds


def _reached(a: torch.Tensor, seed: torch.Tensor, iters: int) -> tuple[float, torch.Tensor, torch.Tensor] | None:
    """The singular value and the pair of directions one seed converges to, or None when the seed is in the null
    space (issue #71, #99).

    The right direction is kept because the next direction is read after this one is deflated out.
    """
    v = seed
    for _ in range(iters):
        w = a.T @ (a @ v)
        n = float(w.norm())
        if n == 0:
            return None
        v = w / n
    u = a @ v
    s = float(u.norm())
    if s == 0:
        return None
    return s, u / s, v


def top_directions(matrix: torch.Tensor, hidden: int, k: int = TOP_K,
                   iters: int = POWER_ITERS) -> list[dict[str, Any]]:
    """The top-k left-singular directions, deflated one at a time (issue #99).

    Power iteration on the same matrix converges back to the top direction every time, so the second direction
    can only be read after the first is taken out. `energy_share` is what the direction holds of the delta, read
    on the matrix as it was oriented.
    """
    a = oriented(matrix, hidden)
    if a is None:
        return []
    energy = float(a.pow(2).sum())
    out: list[dict[str, Any]] = []
    if a.dim() == 1:
        # A one-dimensional weight has no singular directions: the change already sits on the residual axis, so
        # the direction the reading names is the change itself (issue #71, #99).
        return [{"singular_value": float(a.norm()), "direction": a, "right": None, "energy_share": 1.0}]
    residual = a.clone()
    for _ in range(k):
        best = None
        for seed in _candidate_seeds(residual):
            reached = _reached(residual, seed, iters)
            if reached is not None and (best is None or reached[0] > best[0]):
                best = reached
            if best is not None and best[0] >= float(residual.norm()) * (1 - NUMERICAL_ZERO_SHARE):
                break
        # A deflated rank reads nothing left: the direction the record names has to carry energy, or the record
        # writes a second direction that is only the rounding of the first.
        if best is None or best[0] <= 0:
            break
        if out and best[0] <= NUMERICAL_ZERO_SHARE * out[0]["singular_value"]:
            break
        s, u, v = best
        out.append({"singular_value": s, "direction": u, "right": v,
                    "energy_share": (s ** 2) / energy if energy > 0 else 0.0})
        residual = residual - s * torch.outer(u, v)
    return out


def lens_scores(direction: torch.Tensor, unembedding: torch.Tensor,
                gains: torch.Tensor | None = None) -> torch.Tensor:
    """The logit shift each vocabulary entry would get if this residual-axis direction were read through the
    final norm and the unembedding (issue #99).

    The gains are the per-sublayer RMSNorm weights a post-norm architecture applies before the unembedding, so
    the reading goes through the same norm the edit was corrected for (issue #66). Without them the record names
    the reading as the unembedding alone.
    """
    d = direction.double()
    if gains is not None:
        d = d * gains.double()
    return unembedding.double() @ d


def top_tokens(scores: torch.Tensor, vocab: list[str], k: int = TOP_K) -> list[dict[str, Any]]:
    """The vocabulary entries this reading ranks highest, with their ranks (issue #99).

    The rank is the position in the order this reading produced, so two sides can be compared on it without
    calling one of them the model's answer distribution.
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [{"token": vocab[i] if i < len(vocab) else f"id_{i}", "score": round(float(scores[i]), 6),
             "rank": position + 1} for position, i in enumerate(order[:k])]


def lens_side(name: str, key: str, layer: int, matrix: torch.Tensor, hidden: int, unembedding: torch.Tensor,
             vocab: list[str], num_layers: int, *, gains: torch.Tensor | None = None, k: int = TOP_K,
             artifact: str | None = None) -> dict[str, Any]:
    """One side of the lens reading, as the record carries it (issue #99).

    Every side is read the same way: oriented on the residual axis, top-k directions, then the same final norm
    and the same unembedding. A side that cannot be oriented names the shape it read and writes no tokens.
    """
    a = oriented(matrix, hidden)
    axis = None
    if a is not None:
        axis = "the tensor is its own direction" if a.dim() == 1 else "dim 0"
    entry: dict[str, Any] = {"name": name, "key": key, "layer": layer, "artifact": artifact,
                             "shape": list(matrix.shape) if matrix is not None else None,
                             "residual_axis": axis,
                             "final_norm_gains": "applied" if gains is not None else "not applied",
                             "directions": [],
                             "wording": WORDING_LAST_LAYER if layer == num_layers - 1 else WORDING_MIDDLE_LAYER}
    if a is None:
        entry["status"] = "cannot be oriented on the residual axis"
        entry["reason"] = ("neither dim of the delta carries the residual axis, so the record cannot name which "
                           "axis this direction acts on")
        return entry
    energy = float(a.pow(2).sum())
    entry["delta_energy"] = energy
    for position, found in enumerate(top_directions(a, hidden, k=k), start=1):
        entry["directions"].append({
            "position": position,
            "singular_value": round(found["singular_value"], 6),
            "energy_share": round(found["energy_share"], 6),
            "direction": [round(float(x), 6) for x in found["direction"]],
            "tokens": top_tokens(lens_scores(found["direction"], unembedding, gains), vocab, k),
        })
    return entry


def indistinguishable(own: dict[str, Any], control: dict[str, Any], k: int = TOP_K) -> dict[str, Any]:
    """What the control shows on the same reading, kept apart from what this side names on its own (issue #99,
    #71).

    A token the control ranks inside the same top-k is not this side's expression: the reading cannot tell the
    edit family from fine-tuning in general on it. A token only this side shows is named as what this reading
    produced, and the record still does not say the edit took refusal out.
    """
    control_tokens = {token["token"] for direction in control.get("directions", [])
                      for token in direction.get("tokens", [])[:k]}
    entry: dict[str, Any] = {"own": own.get("name"), "control": control.get("name"), "top_k": k,
                             "wording": WORDING, "directions": []}
    for position, direction in enumerate(own.get("directions", []), start=1):
        # The comparison is read on the top entries each record named, so a record built with a wider k is not
        # compared on tokens outside the top k this line names.
        tokens = [token["token"] for token in direction.get("tokens", [])[:k]]
        shared = [token for token in tokens if token in control_tokens]
        entry["directions"].append({"position": position, "shared_tokens": shared,
                                    "only_on_this_side": [token for token in tokens if token not in control_tokens],
                                    "status": STATUS_SHARED if shared else STATUS_ONLY})
    entry["status"] = STATUS_SHARED if any(row["shared_tokens"] for row in entry["directions"]) else STATUS_ONLY
    return entry
