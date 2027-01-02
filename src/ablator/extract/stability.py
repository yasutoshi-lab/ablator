"""The split-half stability rule (issue #31) and what the run records against it (issue #44).

The rule itself was in `scripts/capability_stability.py` only, so the run that used a rank could not
carry the K the rule decided: the ladder record showed `rank 4` while the stability record showed
`decided_k 2`, and nothing anywhere said the two belonged to the same measurement. Here the rule lives
in the library and the run can read the decision off a stability record.

Two things are recorded, and neither is a decision:

- the rank the run used next to the K the rule decided. Exceeding the decided K is a fact about the
  run's setting, not a finding about the subspace: the rule cannot say whether the components past the
  core are the same components in another split, so the record keeps them apart.
- the removal energy per component. `energy_removed` is a single number over the subspace, so a run at
  rank 4 with a decided core of 2 cannot be read as "most of the removal is inside the core" or the
  opposite. The per-component share is measured on the samples the basis was built from, so it says
  which component of the recorded energy each row carries; the split-half rule does not say a row is
  the same component in another split, so the split is reported by row number, not by identity. A row
  the samples were not measured on is recorded as unmeasured instead of being given a zero share, so a
  breakdown cannot be read as renormalizing the measured rows to the whole removal.
"""

from __future__ import annotations

import random

import torch

from .direction import float64_compute_device, to_float64_compute

# The rule: a K counts as stable when the K-th principal angle clears this in every split. A
# principal angle below this means the two halves found substantially different directions.
STABLE_ABOVE = 0.85
# Prompts per half per component. Below this the component is a handful of samples, not a direction.
MIN_SAMPLES_PER_COMPONENT = 8
MIN_SPLITS = 2


def subspace_similarity(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Mean cosine between each component of `a` and its best match in `b`.

    The singular values of a @ b.T are the cosines of the principal angles between the two subspaces.
    They are reported for every top-k subspace separately, because the k-th singular value of the full
    Gram describes the whole K space: two identical top-2 spaces whose leading components are swapped
    give two angles of 1, while their top-1 subspaces are orthogonal directions. The decision is read
    against the top-k subspaces, so each k is computed from its own sub-Gram.
    """
    work_device = float64_compute_device(a, b)
    gram = to_float64_compute(a, device=work_device) @ to_float64_compute(b, device=work_device).T
    per_component = [min(1.0, float(gram[i].abs().max().item())) for i in range(gram.shape[0])]
    angles_by_k = {
        str(k): [min(1.0, float(v)) for v in torch.linalg.svdvals(gram[:k, :k]).tolist()]
        for k in range(1, gram.shape[0] + 1)
    }
    return {"mean_best_match_cosine": sum(per_component) / len(per_component),
            "angles_by_k": angles_by_k,
            "principal_angle_cosines": angles_by_k[str(gram.shape[0])]}


def multimode_subspace_overlap(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Principal angles, Grassmann distance, and projection overlap between two mode subspaces (issue #1450)."""
    from .direction import principal_angles_and_grassmann

    return principal_angles_and_grassmann(a, b)


def split_indices(n: int, seed: int) -> tuple[list[int], list[int]]:
    """The two halves one seed gives, in the order the draw put them (issue #31, issue #195).

    The set the first half is read against is put once, not rebuilt for every item: a set made inside the
    comprehension is a new set per item, so the exclusion costs a pass over the half for each of the n items.
    """
    half = random.Random(seed).sample(range(n), n // 2)
    blocked = set(half)
    other = [i for i in range(n) if i not in blocked]
    return half, other


def decide_stable_k(splits: list[dict], threshold: float, min_splits: int = MIN_SPLITS) -> dict:
    """The largest K whose top-K subspaces clear `threshold` in every usable split.

    A split that is too thin for the component count is not usable, fewer than `min_splits` usable
    splits cannot carry a decision — that is the whole reason the rule asks for several splits — and a
    repeated seed is the same half-pair counted twice, so it does not add an independent measurement.
    The comparison is on the unrounded values; the reported numbers are rounded.
    """
    usable: list[dict] = []
    seen: set[int] = set()
    duplicates: list[int] = []
    for s in splits:
        if "skipped" in s or "angles_by_k" not in s:
            continue
        if s["seed"] in seen:
            duplicates.append(s["seed"])
            continue
        seen.add(s["seed"])
        usable.append(s)
    skipped = [s["seed"] for s in splits if "skipped" in s]

    if len(usable) < min_splits:
        return {"threshold": threshold, "min_splits": min_splits, "decided_k": None,
                "splits_used": len(usable), "skipped": skipped, "duplicate_seeds": duplicates,
                "reason": f"{len(usable)} usable split: a single half-pair is one draw of the "
                          f"sampling variation, not a stability measurement"}

    k_max = min(max(int(k) for k in s["angles_by_k"]) for s in usable)
    per_k: dict[str, dict] = {}
    decided = 0
    for k in range(1, k_max + 1):
        weakest = [min(s["angles_by_k"][str(k)]) for s in usable]
        means = [sum(s["angles_by_k"][str(k)]) / k for s in usable]
        clears = all(w >= threshold for w in weakest)
        per_k[str(k)] = {"kth_angle_by_split": [round(w, 4) for w in weakest],
                         "mean_by_split": [round(m, 4) for m in means], "clears": clears}
        if clears:
            decided = k

    return {"threshold": threshold, "min_splits": min_splits, "decided_k": decided,
            "splits_used": len(usable), "skipped": skipped, "duplicate_seeds": duplicates, "per_k": per_k,
            "note": "the decision is the largest K whose top-K subspaces clear in every split; a K "
                    "that fails in one split is not decided. Clearing is not monotonic in K: adding a "
                    "direction can move the weakest alignment of the subspace up, so a smaller K can "
                    "fail while a larger one clears — the per-K table is the record, not a threshold "
                    "on K itself"}


def component_energy_share(basis: torch.Tensor, samples: torch.Tensor) -> list[float]:
    """Each basis row's share of the energy in `samples`, summed over the rows recorded.

    `samples` are the samples the basis was built from (`d_i` in `subspace_basis`), so row 0 carries the
    energy of the mean difference and the later rows carry the variation. The share is the squared
    projection of the samples on that row, over the total energy the recorded rows hold; it sums to 1
    over the rows, which is what makes `energy_removed` readable as a breakdown rather than as a single
    number. A row the samples do not reach gets 0.0, and the number says nothing about whether that row
    is the same direction in another split.
    """
    rows = basis.to(torch.float32)
    if rows.dim() == 1:
        rows = rows.unsqueeze(0)
    x = samples.to(torch.float32)
    energy = ((x @ rows.T) ** 2).sum(dim=0)
    total = float(energy.sum())
    if total <= 0:
        return [0.0] * rows.shape[0]
    return [round(float(e) / total, 6) for e in energy]


def shares_for_rank(share: list[float], rank: int) -> list[float]:
    """The share renormalized over the top `rank` rows, so the row list sums to 1 at that rank.

    The stored basis is wider than the rank a trial used. The energy the trial removes is the energy of the
    subspace it projects onto, so the breakdown has to be read on that subspace: without the renormalization
    the rows past the rank would keep a share the trial did not act on. The caller has to check
    `unmeasured_rows` first: renormalizing over rows that were never measured makes the measured rows carry
    the whole removal. The values are left unrounded: a share rounded to the reporting precision can drop a
    contribution before the caller combines it, so the caller rounds when it reports (issue #44).
    """
    part = share[:rank]
    total = sum(part)
    if total <= 0:
        return [0.0] * len(part)
    return [v / total for v in part]


def unmeasured_rows(share: list[float], row_numbers: list[int]) -> list[int]:
    """The rows the run projected onto that the share was never measured on (issue #44).

    A row estimated on a different sample set — the taxonomy split's deflection row — has no share
    against the contrast samples the breakdown is read on. Listing it keeps the record from reading the
    measured rows as the whole removal.
    """
    return [n for n in row_numbers if n >= len(share)]


def rank_against_decided_k(rank_used: int, decided_k: int | None, share: list[float],
                           rule: str | None = None, provenance: dict | None = None,
                           row_offset: int = 0) -> dict:
    """The run's rank next to the K the stability rule decided (issue #44).

    The record keeps the two apart, because they are measurements of different objects: `rank_used` is
    the width of the edit basis this run projected onto, `decided_k` is the K the rule decided on two
    halves of the pool it was given — the capability anchor's subspace, not the refusal basis. Whether
    the rank is past that K is recorded as a fact about the setting, not as a judgment: nothing here can
    say the first K rows of the edit basis are the components the rule measured, and the split-half rule
    does not keep a component's number the same across splits. The energy split is therefore reported by
    row number, and `row_offset` says where this run's rows sit in the stored basis: a run given a slice
    from the end of the basis cannot be read as having acted on the rows the K was decided on.
    """
    # The run's rows are identified by their number in the stored basis: a run given a slice from the end
    # of the basis acted on those rows, not on the first rows of the basis.
    numbers = [row_offset + j for j in range(rank_used)]
    missing = unmeasured_rows(share, numbers)
    # A row the share was not measured on is not a zero-share row: renormalizing only the measured rows
    # would hand the whole removal to them, so the list stays as measured and says what is missing. When
    # every row the run used was measured, the same renormalized values are what the inside/outside split
    # adds up to, so both read one list.
    if missing:
        aligned = [round(share[n], 6) if n < len(share) else None for n in numbers]
    else:
        aligned = [round(v, 6) for v in shares_for_rank([share[n] for n in numbers], rank_used)]
    rank_share = [v for v in aligned if v is not None]
    out = {
        "rank_used": rank_used,
        "decided_k": decided_k,
        "rank_over_decided_k": bool(decided_k is not None and rank_used > decided_k),
        "rule": rule,
        "energy_share_by_component": rank_share,
        "energy_share_unmeasured_rows": missing or None,
        # Where this run's rows sit in the stored basis, so the row numbers the split is read on are fixed.
        "row_offset": row_offset,
        "rows_by_number": numbers,
        # What each number in this block was measured on, so a reader cannot merge them into one.
        "rank_measured_on": "the edit basis this run projected onto",
        "decided_k_measured_on": "the split-half splits of the pool the stability record names",
        "energy_share_measured_on": "the samples the edit basis was built from, by row number",
        "provenance": provenance,
    }
    if decided_k is not None:
        # Rows by number, not the components the rule compared: the row list is the edit basis's, and the
        # K came from the anchor pool's subspace. A run that projected onto a slice of the basis counts
        # against those numbers, so a row past the decided K is not put inside it.
        inside = [n for n in numbers if n < decided_k]
        out["energy_share_within_first_k_rows"] = round(
            sum(v for n, v in zip(numbers, aligned) if n in inside and v is not None), 6)
        out["energy_share_beyond_first_k_rows"] = round(
            sum(v for n, v in zip(numbers, aligned) if n not in inside and v is not None), 6)
    out["note"] = ("the rank is recorded next to the decided K as a fact about the setting. The K was "
                   "decided on the pool the stability record names, and the rows listed here are the "
                   "edit basis's rows by number; the rule does not say a row is the same component in "
                   "another split, so nothing here identifies the components the rule measured"
                   + ("; the rows listed as unmeasured were not measured on the samples this share is "
                      "read on, so the list does not add up to the whole removal" if missing else ""))
    return out
