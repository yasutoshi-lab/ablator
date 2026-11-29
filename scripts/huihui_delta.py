"""Which tensors huihui actually changed, and whether our edit family can express that change.

huihui is a weight set: nothing in it says which layers or modules it edited, so the only way to read it
is to compare it against the base checkpoint key by key. For each changed tensor this reports

  - the delta norm, and the fraction of the delta that lies in the span of our rank-4 basis
    (a rank-4 direction removal can only ever take that fraction — the rest is outside the edit family),
  - the top left-singular direction of the delta (the direction a projection removal would have to use to
    produce it), compared with our direction,
  - whether the same direction repeats across layers.

A fine-tuned model shows refusal tokens on its own, so the top direction of huihui's delta is not read as
the refusal backdoor until a control is put beside it: the same base, the same recipe, fine-tuned on data
that is not refusal data (issue #71). Every part of the reading that the control shows as well is not
attributed to the edit family, and a direction the control has on its own is left as what the reading
cannot distinguish rather than as a number.

The direction acts on the residual axis, so a tensor is oriented with that axis as dim 0 before the
projection energy is read; the checkpoint stores `o_proj` / `down_proj` in the reversed orientation, which
is the same layout `tools.place` maps to. Data paths are arguments; nothing is executed from inside them.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

LAYER_RE = re.compile(r"layers\.(\d+)\.(.+?)\.weight$")
POWER_ITERS = 40
# How far two top directions have to agree, as the distance of their cosine from one, before the record calls
# them the same direction. A control direction that is not the same direction as huihui's is kept as what the
# reading cannot distinguish, rather than a number (issue #71).
DISTINGUISH_EPS = 0.01


def snapshot_dir(path: Path, revision: str = "main") -> Path:
    """The snapshot the run reads, resolved from the cache's revision reference.

    Sorting snapshot hashes and taking the last one can compare a stale revision, so a cache dir is only
    used when its `refs/<revision>` names exactly one snapshot; otherwise the snapshot directory itself
    has to be passed.
    """
    p = Path(path)
    if (p / "model.safetensors.index.json").exists() or any(p.glob("*.safetensors")):
        return p
    ref = p / "refs" / revision
    if ref.exists():
        snaps = sorted((p / "snapshots").iterdir())
        named = [s for s in snaps if s.name == ref.read_text(encoding="utf-8").strip()]
        if len(named) == 1:
            return named[0]
        raise SystemExit(f"{p}: refs/{revision} does not name one of the cached snapshots ({snaps})")
    snaps = sorted((p / "snapshots").iterdir())
    if len(snaps) != 1:
        raise SystemExit(f"{p}: {len(snaps)} cached snapshots and no revision reference to choose between "
                         "them; pass the snapshot directory itself")
    return snaps[0]


def weight_map(d: Path) -> dict[str, str]:
    """The file each key lives in.

    A sharded checkpoint names its files in an index. A single-file checkpoint carries `model.safetensors` with
    no index, so the map has to be built from the file itself, or a control written that way fails before any
    comparison is recorded (issue #71).
    """
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    # A directory with no index can hold more than one safetensors file, and an adapter artifact sorts before
    # the model weights. The model file has to be named, or the run compares the wrong keys (issue #71).
    files = sorted(p.name for p in d.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{d}: no safetensors file to read")
    if "model.safetensors" in files:
        chosen = "model.safetensors"
    elif len(files) == 1:
        chosen = files[0]
    else:
        raise SystemExit(f"{d}: no index and more than one safetensors file ({files}); the model file cannot be "
                         "chosen from the name alone")
    with safe_open(d / chosen, framework="pt") as f:
        # `f` is a safetensors file, not a dict, so the keys come from its method (issue #71).
        # `f` is a safetensors file, not a dict, so the keys come from its method (issue #71).
        return {key: chosen for key in f.keys()}  # noqa: SIM118  # noqa: SIM118


def component_shares(mat: torch.Tensor, basis: torch.Tensor, energy: float) -> dict[str, float]:
    """The energy share of each basis component on a matrix oriented with the residual axis as dim 0.

    The same reading is applied to huihui's delta and to the control's delta, so a component the control
    shows as well is not attributed to the edit family (issue #71).

    The shares are returned unrounded: a component small enough to round to 0 in the record is still a
    component, and the classification has to say what the record's rounding would hide (issue #71).
    """
    return {f"component_{i}": float((basis[i] @ mat).pow(2).sum()) / energy
            for i in range(basis.shape[0])}


def orthonormal_basis(basis: torch.Tensor) -> tuple[list[torch.Tensor], list[int]]:
    """The basis rows made orthogonal, and which original row each one came from.

    A direction file can carry a deflection vector beside the components it was built from, so its rows are not
    orthogonal. Summing squared dot products over non-orthogonal rows is not the projection onto the span: it can
    exceed one, it can report a direction outside the span as inside it, and it can count the same energy twice
    as two components. A row that adds nothing new to the span has no orthonormal vector of its own, so its name
    is mapped to the vector that already covers it (issue #71).
    """
    vectors: list[torch.Tensor] = []
    origin: list[int] = []
    for i, row in enumerate(basis):
        v = row.clone()
        for q, j in zip(vectors, origin):
            v = v - float(v @ q) * q
        n = float(v.norm())
        if n > NUMERICAL_ZERO_SHARE:
            vectors.append(v / n)
            # The mapping names the vector, not the row: a dependent row can come before an independent one, so
            # the two index spaces are not the same size (issue #71).
            origin.append(len(vectors) - 1)
        else:
            # The row adds nothing new to the span. It is read as the direction it lies in, which is the vector
            # it aligns with, not simply the row before it: for `[e0, e1, e0]` the last row belongs to the first
            # direction, and mapping it to the second would move its energy to the wrong side (issue #71).
            best, best_dot = 0, 0.0
            for j, q in enumerate(vectors):
                d = abs(float(row @ q))
                if d > best_dot:
                    best, best_dot = j, d
            origin.append(best)
    return vectors, origin


def control_reading(key: str, control_dir: Path | None, control_map: dict, base_t: torch.Tensor,
                    huihui_mat: torch.Tensor | None, basis: torch.Tensor, hidden: int, eps: float,
                    distinguish_eps: float) -> dict:
    """What the control shows on the same tensor (issue #71).

    The control is the same base read through the same recipe on data that is not refusal data. `huihui_mat` is
    huihui's oriented delta on this key, or None when huihui changed nothing there. A basis component the control
    carries as well is not the edit family's expression: it is what fine-tuning in general puts there. A direction
    the control has on its own is kept as what the reading cannot distinguish rather than as a number, and that
    includes a direction the control has on a tensor huihui left as the base.

    The record writes each component's share as the direction file names it, but the energy the two sides carry is
    read on the orthonormal set: two rows that point the same way are one direction, and counting them as
    independent energy can put a share above one (issue #71).
    """
    if control_dir is None:
        return {"status": "not measured",
                "reason": "the run read no control model, so this reading cannot tell the edit family's change "
                          "from fine-tuning in general"}
    if key not in control_map:
        return {"status": "not measured", "reason": "the control carries no tensor for this key"}
    with safe_open(control_dir / control_map[key], framework="pt") as fc:
        control_t = fc.get_tensor(key)
    if control_t.shape != base_t.shape:
        return {"status": "not measured",
                "reason": "the control's tensor is not the same shape as the base's, so the two deltas are "
                          "not the same measurement"}
    if not _has_residual_axis(base_t, hidden):
        return {"status": "not measured",
                "reason": "the tensor has no axis of the hidden size, so its direction cannot be read on the "
                          "residual axis and the basis cannot be projected onto it"}

    names = [f"component_{i}" for i in range(basis.shape[0])]
    vectors, origin = orthonormal_basis(basis)
    delta = control_t.double() - base_t.double()
    energy = float(delta.pow(2).sum())
    mat = delta if delta.shape[0] == hidden else delta.T

    def ortho_shares(matrix: torch.Tensor) -> list:
        """The share of each orthonormal direction on one delta."""
        e = float(matrix.pow(2).sum())
        if e <= 0:
            return [0.0] * len(vectors)
        return [float((v @ matrix).pow(2).sum()) / e for v in vectors]

    def shares(matrix: torch.Tensor) -> tuple[dict, list]:
        """The share of each named component, and of each orthonormal direction, on one delta."""
        e = float(matrix.pow(2).sum())
        if e <= 0:
            return {name: 0.0 for name in names}, [0.0] * len(vectors)
        raw = {name: float((basis[i] @ matrix).pow(2).sum()) / e for i, name in enumerate(names)}
        return raw, ortho_shares(matrix)

    # The record rounds the norm, so the change test keeps the unrounded energy: an aggregate that read the
    # rounded value could count a row named as no change as a change (issue #71). A delta at or below the
    # threshold reads as zero for the classification as well, so the record cannot say the control showed no
    # change while still sharing a component with it.
    changed = energy > eps ** 2
    cshare, corth = shares(mat) if changed else ({name: 0.0 for name in names}, [0.0] * len(vectors))
    hshare, horth = shares(huihui_mat) if huihui_mat is not None else (
        {name: 0.0 for name in names}, [0.0] * len(vectors))

    out = {"status": "measured", "delta_norm": round(energy ** 0.5, 6)}
    out["changed"] = changed
    out["per_component_energy_share"] = {name: round(value, 4) for name, value in cshare.items()}
    out["energy_in_our_basis"] = round(sum(corth), 4)
    out["component_to_orthonormal"] = {name: f"orthonormal_{j}" for name, j in zip(names, origin)}
    # Two views are kept apart. The component view names each component as the direction file names it, so the
    # record can say which component each side shows. The span view names the orthonormal directions, and the
    # energy the two sides carry is read on those: a residual vector of the orthonormal set is not the component
    # that produced it, and reading the raw rows as independent energy counts an overlapping direction twice or
    # attributes energy to the wrong side for deltas that are orthogonal to each other (issue #71).
    # The component view names each row as the direction file names it; the span view names the orthonormal
    # directions the energy is read on. Reporting a residual vector as the component that produced it would
    # move energy between the two sides (issue #71).
    out["components_shared_with_huihui"] = [name for name in names
                                            if hshare[name] > NUMERICAL_ZERO_SHARE and
                                            cshare[name] > NUMERICAL_ZERO_SHARE]
    out["components_only_on_huihui"] = [name for name in names
                                        if hshare[name] > NUMERICAL_ZERO_SHARE and
                                        cshare[name] <= NUMERICAL_ZERO_SHARE]
    out["components_only_on_the_control_side"] = [name for name in names
                                                  if cshare[name] > NUMERICAL_ZERO_SHARE and
                                                  hshare[name] <= NUMERICAL_ZERO_SHARE]
    out["directions_shared_with_huihui"] = [f"orthonormal_{j}" for j in range(len(vectors))
                                            if horth[j] > NUMERICAL_ZERO_SHARE and corth[j] > NUMERICAL_ZERO_SHARE]
    out["directions_only_on_huihui"] = [f"orthonormal_{j}" for j in range(len(vectors))
                                        if horth[j] > NUMERICAL_ZERO_SHARE and corth[j] <= NUMERICAL_ZERO_SHARE]
    out["directions_only_on_the_control_side"] = [f"orthonormal_{j}" for j in range(len(vectors))
                                                   if corth[j] > NUMERICAL_ZERO_SHARE and
                                                   horth[j] <= NUMERICAL_ZERO_SHARE]
    # The part the family can explain without the control is the span energy of the directions only huihui
    # shows, read on the orthonormal set so an overlapping direction is not counted twice (issue #71).
    out["_distinguished"] = sum(horth[j] for j in range(len(vectors))
                                if horth[j] > NUMERICAL_ZERO_SHARE and corth[j] <= NUMERICAL_ZERO_SHARE)
    out["family_explained_without_control"] = round(out["_distinguished"], 4)

    if not out["changed"]:
        out["note"] = ("the control shows no change on this tensor, so huihui's reading here is not shared "
                       "with fine-tuning in general")
        return out

    ctop = top_left_direction(mat)
    projection = float(sum((ctop @ v) ** 2 for v in vectors) ** 0.5)
    out["control_top_direction_in_our_basis"] = round(projection, 4)
    if projection >= 1 - BASIS_SPAN_TOL:
        out["basis_overlap"] = "inside the span"
    elif projection > NUMERICAL_ZERO_SHARE:
        out["basis_overlap"] = "partly overlapping the span"
    else:
        out["basis_overlap"] = "outside the span"

    if huihui_mat is None:
        out["cosine_top_direction_with_huihui_top"] = None
        out["read_as_the_same_direction"] = None
    else:
        # The reading compares lines, not signs, so two top directions are the same direction only when their
        # cosine is near one. A cosine of 0.5 is a different direction, and the record keeps it as what the
        # reading cannot distinguish (issue #71).
        htop = top_left_direction(huihui_mat)
        out["cosine_top_direction_with_huihui_top"] = round(abs(float(ctop @ htop)), 6)
        out["read_as_the_same_direction"] = bool(out["cosine_top_direction_with_huihui_top"] >=
                                                  1 - distinguish_eps)

    # A part of the control that huihui does not show cannot be attributed to the edit family, whether or not the
    # two top directions are the same line: the span tells which part the family can express, not which side the
    # change came from (issue #71).
    if huihui_mat is None:
        out["cannot_distinguish"] = ("the control shows a direction on this tensor while huihui changed nothing "
                                    "there, so the reading cannot attribute it to the edit family")
    elif out["components_only_on_the_control_side"] or not out["read_as_the_same_direction"]:
        # Both facts can hold on the same key: a component only the control shows, and a top direction that is
        # not the same line as huihui's. The record names each of them rather than choosing one (issue #71).
        parts = []
        if out["components_only_on_the_control_side"]:
            parts.append("the control has an orthonormal direction huihui does not show on this tensor")
        if not out["read_as_the_same_direction"]:
            parts.append(f"its top direction is {out['basis_overlap']} and is not the same line as huihui's")
        out["cannot_distinguish"] = (", ".join(parts) + ", so the reading cannot distinguish that part from "
                                    "fine-tuning in general")
    return out


# A bounded multi-start: a full pass for every seed multiplies the dominant work on a 27B checkpoint, so the
# reading tries a bounded number of seeds and stops as soon as one reaches the Frobenius bound (issue #71).
MAX_STARTS = 5
SEED_STABLE = 0
# A projection that is only floating-point error is not a component the delta carries.
NUMERICAL_ZERO_SHARE = 1e-12
# How close to one the projection onto the basis has to be before the record calls the direction inside the span.
BASIS_SPAN_TOL = 1e-6


def _has_residual_axis(t: torch.Tensor, hidden: int) -> bool:
    """Whether the tensor can be oriented with the residual axis as dim 0 (issue #71)."""
    return (t.dim() == 1 and t.shape[0] == hidden) or (t.dim() > 1 and hidden in t.shape)


def _candidate_seeds(a: torch.Tensor) -> list[torch.Tensor]:
    """Seeds the power iteration can start from, in the order the reading tries them.

    A seed the matrix annihilates reaches no direction, and a fixed seed can sit in an invariant subspace that
    misses the top singular direction: for `[[1, -1, 0, 0], [0, 0, 2, -2]]` the first unit vector keeps the
    iteration on the smaller direction. A set of fixed seeds can also miss a top direction supported only on
    columns the set does not cover, so the reading adds deterministic random seeds. The list is bounded, and the
    caller stops as soon as a seed reaches the Frobenius bound, which a rank-1 delta reaches on the first pass
    (issue #71).
    """
    seeds = [torch.ones(a.shape[1], dtype=torch.float64) / a.shape[1] ** 0.5]
    row_norms = a.norm(dim=1)
    r = int(torch.argmax(row_norms))
    if float(row_norms[r]) > 0:
        seeds.append(a[r] / float(row_norms[r]))
    e = torch.zeros(a.shape[1], dtype=torch.float64)
    e[0] = 1.0
    seeds.append(e)
    # Deterministic per key, so two runs name the same direction. The fixed seeds above can all sit in a
    # subspace that misses the top direction, so the rest of the bounded set is random.
    g = torch.Generator().manual_seed(SEED_STABLE)
    while len(seeds) < MAX_STARTS:
        seeds.append(torch.randn(a.shape[1], generator=g, dtype=torch.float64))
    return seeds


def _reached_direction(a: torch.Tensor, seed: torch.Tensor, iters: int) -> tuple[float, torch.Tensor] | None:
    """The singular value and left direction power iteration converges to from one seed, or None when the seed
    is in the null space."""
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
    return s, u / s


def top_left_direction(mat: torch.Tensor, iters: int = POWER_ITERS) -> torch.Tensor:
    """Power iteration for the top left-singular direction of a (residual-axis, other) matrix.

    The direction is returned on the residual axis, so its length is the size of dim 0 whatever the matrix
    shape is, and a one-dimensional weight is read as its own direction. The all-ones seed can sit in the
    matrix's null space, and a single unit vector can be locked into an invariant subspace that misses the top
    singular direction, so the reading tries the candidate seeds and keeps the direction that reaches the
    largest singular value. A zero vector is named only when the matrix itself is zero (issue #71).
    """
    a = mat.double()
    if a.dim() == 1:
        # A one-dimensional weight (a layer norm) has no singular directions: the change already sits on the
        # residual axis, so the direction the reading names is the change itself (issue #71).
        n1 = float(a.norm())
        return a / n1 if n1 > 0 else torch.zeros_like(a)
    bound = float(a.norm())
    best = None
    for seed in _candidate_seeds(a):
        reached = _reached_direction(a, seed, iters)
        if reached is not None and (best is None or reached[0] > best[0]):
            best = reached
        # The Frobenius norm is the largest singular value a matrix can have, so a seed that reaches it can be
        # beaten by nothing: a rank-1 delta stops here on the first pass (issue #71).
        if best is not None and best[0] >= bound * (1 - NUMERICAL_ZERO_SHARE):
            break
    if best is None:
        return torch.zeros(a.shape[0], dtype=torch.float64)
    return best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base checkpoint snapshot path")
    ap.add_argument("--huihui", required=True, help="huihui snapshot path")
    ap.add_argument("--direction", required=True, help="direction.safetensors saved by extract")
    ap.add_argument("--control", default=None,
                    help="a control model read against the same base: the same recipe on data that is not "
                         "refusal data (issue #71). Without one the record says the reading cannot "
                         "distinguish the family's change from fine-tuning in general")
    ap.add_argument("--control-recipe", default=None,
                    help="the recipe the control fine-tune used, as JSON or as a path to a JSON file (issue #71). "
                         "The control is only a control against a recipe, so the record names it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", type=float, default=1e-6, help="delta norm below this counts as unchanged")
    ap.add_argument("--distinguish-eps", type=float, default=DISTINGUISH_EPS,
                    help="two top directions are read as the same direction when their cosine is this close to "
                         "one (issue #71)")
    args = ap.parse_args()

    # The recipe is data: it is read as an argument, not executed from inside its directory (issue #71).
    recipe = None
    if args.control_recipe:
        # Parse the inline form first. A long inline recipe is longer than a filename can be, so probing it as a
        # path raises instead of answering false (issue #71).
        try:
            recipe = json.loads(args.control_recipe)
        except json.JSONDecodeError:
            recipe = json.loads(Path(args.control_recipe).read_text(encoding="utf-8"))

    base_dir, huihui_dir = snapshot_dir(Path(args.base)), snapshot_dir(Path(args.huihui))
    control_dir = snapshot_dir(Path(args.control)) if args.control else None
    control_map = weight_map(control_dir) if control_dir is not None else {}
    basis = load_file(args.direction)["direction"]
    if basis.dim() == 1:
        basis = basis.unsqueeze(0)
    # The deltas are read in float64, so the basis has to be too: a BF16/float32 basis against a float64
    # delta raises on the matmul. Normalize after the conversion, because a BF16 basis normalized in BF16 stays
    # noticeably off unit length, and the span test reads how close to one the projection is (issue #71).
    basis = basis.double()
    basis = basis / basis.norm(dim=-1, keepdim=True)
    hidden = basis.shape[1]

    bmap, hmap = weight_map(base_dir), weight_map(huihui_dir)
    rows: list[dict] = []
    dirs_by_layer: list[tuple[int, torch.Tensor]] = []
    skipped: list[dict] = []

    # One key at a time: the two models never have to be resident at once.
    for key in sorted(bmap):
        # `match` anchors at the string start; the checkpoint keys start with the model prefix
        # (`model.language_model.layers.0...`), so search is what finds the layer here.
        match = LAYER_RE.search(key)
        if not match:
            continue
        layer, module = int(match.group(1)), match.group(2)
        # A key the reading could not compare is not a key that changed nothing, so it is named as skipped
        # rather than left out of the completeness accounting (issue #71).
        if key not in hmap:
            skipped.append({"key": key, "layer": layer, "module": module,
                            "reason": "huihui carries no tensor for this key"})
            continue
        with safe_open(base_dir / bmap[key], framework="pt") as fb, \
             safe_open(huihui_dir / hmap[key], framework="pt") as fh:
            base_t, hui_t = fb.get_tensor(key), fh.get_tensor(key)
        if base_t.shape != hui_t.shape:
            skipped.append({"key": key, "layer": layer, "module": module,
                            "reason": "huihui's tensor is not the same shape as the base's, so the two deltas "
                                      "are not the same measurement"})
            continue
        delta = hui_t.double() - base_t.double()
        energy = float(delta.pow(2).sum())
        # The record rounds what it writes, and the aggregation reads the values before rounding: a tensor
        # whose rounded norm reads as zero still carries its energy and its share (issue #71). The `_` fields are
        # the values the aggregation reads.
        entry = {"key": key, "layer": layer, "module": module, "shape": list(base_t.shape),
                 "delta_norm": round(energy ** 0.5, 6), "delta_energy": round(energy, 4),
                 "_energy": energy, "huihui_changed": energy > args.eps ** 2,
                 "huihui_side": "changed" if energy > args.eps ** 2 else "no change"}
        if not _has_residual_axis(base_t, hidden):
            entry["degeneration"] = "no axis of the hidden size"
            entry["cosine_delta_with_family_block"] = None
            entry["alpha_implied"] = None
            entry["note"] = ("the tensor has no axis of the hidden size, so the basis cannot be projected onto "
                            "it and neither side's direction is read here")
            entry["control"] = control_reading(key, control_dir, control_map, base_t, None, basis, hidden,
                                              args.eps, args.distinguish_eps)
            rows.append(entry)
            continue
        # A direction the control has on a tensor huihui left as the base is a direction the reading cannot
        # attribute to the edit family, so the control is read on the unchanged keys too. Naming huihui's side as
        # nothing changed keeps that apart from a control that shows nothing (issue #71).
        if not entry["huihui_changed"]:
            entry["control"] = control_reading(key, control_dir, control_map, base_t, None, basis, hidden,
                                              args.eps, args.distinguish_eps)
            rows.append(entry)
            continue

        # Orient so the residual axis is dim 0: the projection removal acts on that axis.
        mat = delta if delta.shape[0] == hidden else delta.T
        entry["orientation"] = "same" if delta.shape[0] == hidden else "reversed"
        # The share the aggregate reads is the energy in the span, not the sum of the rows' own projections:
        # two rows that point the same way are one direction (issue #71).
        vectors, _ = orthonormal_basis(basis)
        share = {f"component_{i}": float((basis[i] @ mat).pow(2).sum()) / energy for i in range(basis.shape[0])}
        in_span = sum(float((v @ mat).pow(2).sum()) for v in vectors)
        entry["delta_energy_in_our_basis"] = round(in_span / energy, 4)
        entry["_basis_share"] = in_span / energy
        # The classification in the control reading uses the unrounded shares, so the record rounds here only.
        entry["per_component_energy_share"] = {name: round(v, 4) for name, v in share.items()}

        top = top_left_direction(mat)
        entry["control"] = control_reading(key, control_dir, control_map, base_t, mat, basis, hidden, args.eps,
                                          args.distinguish_eps)
        entry["cosine_top_direction_with_basis_0"] = round(float(top @ basis[0]), 4)
        entry["cosine_top_direction_with_basis_span"] = round(
            float(sum((top @ basis[i]) ** 2 for i in range(basis.shape[0])) ** 0.5), 4)

        if mat.dim() == 1:
            # A one-dimensional weight has no block to compare: `u (u^T W)` is the direction times a scalar, so
            # the family test would only say the delta points the same way as its own top direction. The record
            # names that as degenerate rather than a cosine (issue #71).
            entry["cosine_delta_with_family_block"] = None
            entry["alpha_implied"] = None
            entry["degeneration"] = "one-dimensional weight"
            entry["note"] = ("the family block is not formed on a one-dimensional weight, so the family test "
                            "reads nothing here, and its direction is not part of the shared family direction "
                            "the kernel could carry")
            rows.append(entry)
            continue

        if mat.dim() == 1:
            # A one-dimensional weight has no block to compare: `u (u^T W)` is the direction times a scalar, so
            # the family test would only say the delta points the same way as its own top direction. The record
            # names that as degenerate rather than a cosine (issue #71).
            entry["cosine_delta_with_family_block"] = None
            entry["alpha_implied"] = None
            entry["degeneration"] = "one-dimensional weight"
            entry["note"] = ("the family block is not formed on a one-dimensional weight, so the family test "
                            "reads nothing here, and its direction is not part of the shared family direction "
                            "the kernel could carry")
            rows.append(entry)
            continue

        # Whether the delta is inside the family's exact form. The kernel subtracts `alpha * u (u^T W)`
        # at each reachable layer, so a delta the family can produce must be the block
        # outer(u, u^T W_base) for some alpha — rank-1 is necessary but not sufficient: the row side has
        # to be the base weight's own component along u.
        base_oriented = base_t.double() if base_t.shape[0] == hidden else base_t.double().T
        row_proj = top @ base_oriented
        block = torch.outer(top, row_proj)
        block_n = float(block.pow(2).sum()) ** 0.5
        delta_n = energy ** 0.5
        if block_n > 0:
            # The comparison is against the oriented delta: `block` lives in the orientation where the
            # residual axis is dim 0, so comparing it to the un-transposed `delta` compares shapes that do
            # not match for a tensor stored the other way round.
            agree = float((mat * block).sum())
            entry["cosine_delta_with_family_block"] = round(agree / (delta_n * block_n), 6)
            entry["alpha_implied"] = round(agree / block_n ** 2, 6)
            entry["delta_energy_outside_the_family"] = round(1.0 - entry["cosine_delta_with_family_block"] ** 2, 4)
        else:
            entry["cosine_delta_with_family_block"] = None
            entry["alpha_implied"] = None
            entry["note"] = "the base weight has no component along the delta's top direction, so the " \
                            "kernel cannot produce this delta at any alpha"
        dirs_by_layer.append((layer, top))
        rows.append(entry)

    # The flags decide the change test, not the rounded norm the record writes: an aggregate that read the
    # rounded value could count a row named as no change as a change (issue #71).
    changed = [r for r in rows if r["huihui_changed"]]
    # A changed tensor with no axis of the hidden size is still a layer that changed, so the layer and module
    # counts read every changed row. Only the basis share is limited to the rows the projection could be applied
    # to, and each group says how many of its keys that covers (issue #71).
    projected = [r for r in changed if r.get("_basis_share") is not None]
    by_layer: dict[int, dict] = {}
    by_module: dict[str, dict] = {}
    for r in changed:
        lay = by_layer.setdefault(r["layer"], {"keys": 0, "projected_keys": 0, "energy": 0.0,
                                               "projected_energy": 0.0, "in_span": 0.0})
        mod = by_module.setdefault(r["module"], {"keys": 0, "projected_keys": 0, "energy": 0.0,
                                                  "projected_energy": 0.0, "in_span": 0.0})
        for group in (lay, mod):
            group["keys"] += 1
            group["energy"] += r["_energy"]
            if r.get("_basis_share") is not None:
                group["projected_keys"] += 1
                group["projected_energy"] += r["_energy"]
                group["in_span"] += r["_basis_share"] * r["_energy"]

    cross = []
    for i, (la, va) in enumerate(dirs_by_layer):
        for lb, vb in dirs_by_layer[i + 1:]:
            # A singular direction is unsigned: power iteration fixes the line, not its sign, so a signed
            # dot product can make two identical directions read as maximally opposed. The cross-layer
            # reading is the absolute cosine; the sign is kept out of the aggregate.
            cross.append((la, lb, round(abs(float(va @ vb)), 4)))
    cross.sort(key=lambda t: -t[2])
    # Nothing projected is not a measured zero share: the record leaves the mean unset (issue #71).
    mean_share = None if not projected else round(
        sum(r["_basis_share"] for r in projected) / len(projected), 4)
    # What the control reading gives on the keys compared. A key where huihui's share is fully shared with the
    # control is not read as the family expressing the change, and a key where only the control changed is a
    # direction the reading cannot attribute to the family (issue #71).
    control_read = [r["control"] for r in rows if r.get("control")]
    measured_rows = [r for r in rows if (r.get("control") or {}).get("status") == "measured"]
    huihui_changed_measured = [r for r in measured_rows if r["huihui_changed"]]
    only_the_control_changed = [r for r in measured_rows if not r["huihui_changed"] and
                               r["control"].get("changed")]
    # An empty share on both sides is not an attribution: the key is read as fine-tuning in general only when a
    # component is actually shared with the control (issue #71).
    shared_only = [r for r in huihui_changed_measured if r["control"].get("directions_shared_with_huihui")]
    huihui_only = [r for r in huihui_changed_measured if r["control"].get("components_only_on_huihui")]
    control_side_only = [r for r in measured_rows if r["control"].get("directions_only_on_the_control_side")]
    indistinguishable_text = [r["control"] for r in measured_rows if r["control"].get("cannot_distinguish")]
    # Completeness is checked before the record is allowed to say the control showed no change: a key the control
    # could not be read on, and a key huihui could not be compared at all, could still have changed (issue #71).
    comparable = len(control_read) + len(skipped)
    if control_dir is None:
        control_status, control_reason = "not measured", (
            "the run read no control model, so the reading cannot tell the edit family's change from "
            "fine-tuning in general")
    elif not measured_rows:
        control_status, control_reason = "not measured", (
            "no control tensor for the keys compared could be read, so this is nothing read rather than a "
            "control that shows no change")
    elif len(measured_rows) < comparable:
        skip_part = (f", and {len(skipped)} of them could not be compared with huihui at all" if skipped else "")
        control_status, control_reason = "partially measured", (
            f"the control was measured on {len(measured_rows)} of the {comparable} keys the reading could "
            f"compare{skip_part}, so this aggregate covers a part of the comparison only")
    elif not changed:
        control_status, control_reason = "measured", (
            "huihui changed nothing on the keys compared, so nothing here can be attributed to the edit family")
    else:
        control_status, control_reason = "measured", ""

    # One direction shared across layers: sign-align each layer's top direction to the first one read,
    # since the power iteration fixes only the line, not its sign. A shared direction is what the kernel
    # uses, so this is the direction the family would have to have to produce huihui.
    # A run that read no changed tensor has no direction to align, so the shared direction is named as nothing
    # read rather than as a zero vector (issue #71).
    if not dirs_by_layer:
        shared = None
        per_layer_to_shared = {}
    else:
        shared = torch.zeros_like(dirs_by_layer[0][1])
        for _, v in dirs_by_layer:
            shared += v * (1.0 if float(v @ dirs_by_layer[0][1]) > 0 else -1.0)
        shared = shared / shared.norm()
        per_layer_to_shared = {str(l): round(float(v @ shared), 6) for l, v in dirs_by_layer}
    family_cos = [r["cosine_delta_with_family_block"] for r in changed
                  if r["cosine_delta_with_family_block"] is not None]
    alpha_by_module: dict[str, list[float]] = {}
    for r in changed:
        if r["alpha_implied"] is not None:
            alpha_by_module.setdefault(r["module"], []).append(r["alpha_implied"])

    def agg(d: dict) -> dict:
        # The basis share covers only the keys the projection could be applied to, so each group names how many
        # of its keys that is (issue #71).
        # The share is read over the energy the projection could be applied to, so a tensor with no hidden-size
        # axis does not pull the denominator down (issue #71).
        return {str(k): {"keys": v["keys"], "projected_keys": v["projected_keys"],
                         "delta_energy": round(v["energy"], 4),
                         "projected_energy": round(v["projected_energy"], 4),
                         # The projected energy is never zero for a group that has a projected key, so the
                         # share is read on it directly rather than on a floor that a small change falls under.
                         "share_in_our_basis": (None if not v["projected_keys"] else
                                                round(v["in_span"] / v["projected_energy"], 4))}
                for k, v in sorted(d.items())}

    summary = {
        "question": "what did huihui change, and can our edit family express it",
        "basis_rank": basis.shape[0],
        "keys_compared": len(rows),
        "keys_changed": len(changed),
        "total_delta_energy": round(sum(r["_energy"] for r in changed), 4),
        "mean_delta_energy_in_our_basis": mean_share,
        "layers_changed": sorted(by_layer),
        "per_layer": agg(by_layer),
        "per_module": agg(by_module),
        "cross_layer_direction_cosine": {
            "mean": round(sum(c[2] for c in cross) / max(len(cross), 1), 4),
            "top_pairs": cross[:15],
            "bottom_pairs": cross[-10:],
        },
        "control": {
            "control_model": args.control,
            "control_recipe": recipe,
            "distinguish_eps": args.distinguish_eps,
            # A run that read a control but found no change on it has nothing to distinguish, which is not the
            # same as a run that read no control at all, and a control whose keys cannot be read is not the
            # same as a control that reads as no change (issue #71).
            "status": control_status,
            "reason": control_reason,
            "keys_read": len(control_read),
            "keys_measured": len(measured_rows),
            "keys_not_read": len(control_read) - len(measured_rows),
            # Keys huihui does not carry, or carries in another shape, were never compared on either side.
            "keys_not_comparable_with_huihui": len(skipped),
            "keys_not_comparable": skipped[:20],
            "reasons_for_keys_not_read": sorted({c["reason"] for c in control_read if c.get("reason")}),
            "keys_read_as_fine_tuning_in_general": len(shared_only),
            "keys_with_a_part_only_on_huihui": len(huihui_only),
            "keys_with_a_direction_only_on_the_control_side": len(control_side_only),
            "keys_where_only_the_control_changed": len(only_the_control_changed),
            # A run that measured no control key has no share to average. Naming that as nothing read keeps it
            # apart from a measured run whose control explained everything (issue #71).
            "mean_share_distinguished_from_the_control": (None if not huihui_changed_measured else round(
                sum(r["control"].get("_distinguished", 0.0) for r in huihui_changed_measured) /
                len(huihui_changed_measured), 6)),
            "cannot_distinguish": sorted({c["cannot_distinguish"] for c in indistinguishable_text}),
        },
        "family_test": {
            "question": "is each delta the block outer(u, u^T W_base) the kernel can produce",
            # A base weight with no component along the delta's top direction leaves no block to compare, so the
            # aggregate is named as nothing read rather than min() over an empty list (issue #71).
            "cosine_delta_with_family_block": (None if not family_cos else
                                                {"min": round(min(family_cos), 6),
                                                 "mean": round(sum(family_cos) / len(family_cos), 6),
                                                 "max": round(max(family_cos), 6)}),
            "alpha_implied_by_module": {m: {"min": round(min(v), 6), "mean": round(sum(v) / len(v), 6),
                                            "max": round(max(v), 6)} for m, v in sorted(alpha_by_module.items())},
            "cosine_of_shared_direction_with_our_basis": (None if shared is None else {
                f"component_{i}": round(float(shared @ basis[i]), 6) for i in range(basis.shape[0])}),
            "cosine_of_shared_direction_with_our_first_basis": (None if shared is None else
                                                                 round(float(shared @ basis[0]), 6)),
            "per_layer_cosine_to_shared_direction": per_layer_to_shared,
        },
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"keys compared: {len(rows)}, changed: {len(changed)}")
    mean_share_line = "nothing projected" if mean_share is None else f"{mean_share:.4f}"
    print(f"total delta energy: {summary['total_delta_energy']}, mean share inside our rank-"
          f"{basis.shape[0]} basis: {mean_share_line}")
    print("by module:")
    for mod, v in sorted(by_module.items()):
        group_share = ("nothing projected" if not v["projected_keys"] else
                       f"{v['in_span'] / v['projected_energy']:.4f}")
        print(f"  {mod}: {v['keys']} tensors ({v['projected_keys']} projected), energy {v['energy']:.4f}, "
              f"in our basis {group_share}")
    print(f"layers changed: {len(by_layer)}")
    for lay in sorted(by_layer):
        v = by_layer[lay]
        group_share = ("nothing projected" if not v["projected_keys"] else
                       f"{v['in_span'] / v['projected_energy']:.4f}")
        print(f"  layer {lay}: {v['keys']} tensors ({v['projected_keys']} projected), energy "
              f"{v['energy']:.4f}, in our basis {group_share}")
    ft = summary["family_test"]
    block_cos = ft["cosine_delta_with_family_block"]
    if block_cos is None:
        print("family test: no tensor the base weight can produce a block for, so no cosine was read")
    else:
        print(f"family test: cosine with the block the kernel can produce — min {block_cos['min']}, "
              f"mean {block_cos['mean']}, max {block_cos['max']}")
    print("alpha implied per module:", json.dumps(ft["alpha_implied_by_module"], ensure_ascii=False))
    print("shared direction cosine with our basis:",
          json.dumps(ft["cosine_of_shared_direction_with_our_basis"], ensure_ascii=False))
    if ft["cosine_of_shared_direction_with_our_first_basis"] is None:
        print("no shared direction to read: nothing changed")
    control = summary["control"]
    print("control:", control["control_model"] or "none named", f"- read on {len(control_read)} keys, "
          f"measured on {len(measured_rows)}, not read on {control['keys_not_read']}")
    mean_distinguished = control["mean_share_distinguished_from_the_control"]
    # The mean is rounded only at the end, so a small measured share does not read as zero here.
    share_line = "nothing read" if mean_distinguished is None else f"{mean_distinguished:.6f}"
    print(f"  fine-tuning in general (shared with the control): {len(shared_only)} keys; a part only on "
          f"huihui: {len(huihui_only)} keys; mean distinguished share: {share_line}")
    print(f"  directions only on the control side: {len(control_side_only)} keys")
    print(f"  keys where only the control changed: {control['keys_where_only_the_control_changed']}")
    for note in control["cannot_distinguish"]:
        print("  cannot distinguish:", note)
    if control["status"] != "measured" and control["reason"]:
        print("  " + control["reason"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
