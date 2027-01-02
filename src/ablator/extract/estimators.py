"""The direction estimation methods a run can choose (issue #143).

The baseline is the difference-of-means (docs/pipeline.md 4.2 [2]). The other methods are arms read against it on
the same samples, so the record has to name which one answered for the direction the edit used. Every method here
reads one layer: the samples are (n, hidden), the row the collector put at the position the run named.

The record keeps three things apart:

- A direction is read on a sample set. When winsorize is on, the method reads the clipped samples, so the record
  names the clipped set as what the direction came from and the unclipped set as what the comparison against the
  baseline is read on. A run with winsorize off is the same shape with nothing clipped, and a clip count of 0 is
  written as nothing was clipped.
- A method that reports a spread does not answer on a handful of samples. A quantile, a median and a covariance
  each need enough items to be decided, so a thin side names no measurement instead of returning the value the
  handful happened to give. A run whose samples are all the same value has a covariance that holds no direction,
  so nothing is read there.
- A split-half decision is measured on halves. It says something about the method's stability, not about the
  direction the run stored, which came from the whole set. A flipped sign is the same subspace, so the rule reads
  the angle without a sign; the cosine reported against the baseline is signed, and the record says the two are
  not the same measurement.
"""

from __future__ import annotations

import torch

from .direction import float64_compute_device, orthonormal_rows, to_float64_compute
from .stability import (
    MIN_SAMPLES_PER_COMPONENT,
    MIN_SPLITS,
    STABLE_ABOVE,
    decide_stable_k,
    split_indices,
    subspace_similarity,
)

ESTIMATORS = ("dom", "median_of_means", "whitened_dom")
# A quantile, a median and a covariance are each decided on a sample. Below this the number is the handful itself,
# so the record names it as not measured.
MIN_SAMPLES_FOR_SPREAD = MIN_SAMPLES_PER_COMPONENT


def layer_difference_of_means(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """The difference-of-means row at one layer, L2-normalized (issue #143).

    `harmful` and `harmless` are (n, hidden). This is the same reading as `direction.difference_of_means` on a
    stack of one layer, so a run that names `dom` gets the baseline exactly.
    """
    d = harmful.to(torch.float32).mean(dim=0) - harmless.to(torch.float32).mean(dim=0)
    return d / d.norm().clamp_min(1e-12)


def _quantile_record(samples: torch.Tensor, percentile: float | None, *, side: str,
                     bounds: dict | None = None) -> dict:
    """What the winsorize rule read on one side (issue #143).

    A side that names no percentile is not measured: the record says no rule was applied rather than reporting a
    clip count of 0, which a reader could take as a measurement that found nothing to clip.

    `bounds` is filled with the two bounds this reading settled on, so the clip can be read against the same numbers
    instead of reading the quantile a second time (issue #195). `torch.quantile` has its own element limit, so a
    very large contrast set can fail on the quantile; a side that fails here fails once, not twice, and the record
    names the bound it read rather than a second reading of it.
    """
    n = int(samples.shape[0])
    if percentile is None:
        return {"side": side, "percentile": None, "rule": "not applied", "samples": n,
                "clipped_elements": None, "components_touched": None, "settled": None}
    if percentile <= 0 or percentile >= 0.5:
        return {"side": side, "percentile": percentile, "rule": "not read", "samples": n,
                "clipped_elements": None, "components_touched": None, "settled": None,
                "reason": f"{percentile} is not a percentile for a symmetric clip. At 0.5 the bound is the largest "
                          f"value the sample reached, so the rule cannot clip anything it did not already reach"}
    if n < MIN_SAMPLES_FOR_SPREAD:
        return {"side": side, "percentile": percentile, "rule": "not measured", "samples": n,
                "clipped_elements": None, "components_touched": None, "settled": None,
                "reason": f"{n} items is under the {MIN_SAMPLES_FOR_SPREAD} a component needs. The quantile of a "
                          f"handful is the handful itself, not a spread decided on a sample"}
    x = samples.to(torch.float32)
    low = torch.quantile(x, percentile, dim=0)
    high = torch.quantile(x, 1.0 - percentile, dim=0)
    if bounds is not None:
        bounds["low"], bounds["high"] = low, high
    clipped = (x < low) | (x > high)
    return {"side": side, "percentile": percentile, "rule": "read", "samples": n, "components": int(x.shape[1]),
            "settled": True, "clipped_elements": int(clipped.sum()),
            "low_side_elements": int((x < low).sum()), "high_side_elements": int((x > high).sum()),
            "components_touched": int((clipped.sum(dim=0) > 0).sum()),
            "share_of_elements_clipped": round(float(clipped.sum()) / (n * x.shape[1]), 6),
            "bound_decided_by": "this side's own samples, so the two sides' bounds are different numbers"}


def winsorize(harmful: torch.Tensor, harmless: torch.Tensor, percentile: float | None,
             *, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Symmetric winsorize of the two sides, and the record of what it read (issue #143).

    The bound is decided on each side's own samples, so a side the rule could not read is passed through unclipped
    and the record names which side decided which bound. A direction estimated on a set half of which the rule
    could not read is not a measurement of the clip.

    The bound is read once per side and shared by the record and the clip, so the two are the same measurement and
    not the same number read twice (issue #195).
    """
    h_bounds: dict = {}
    l_bounds: dict = {}
    harmful_record = _quantile_record(harmful, percentile, side="harmful", bounds=h_bounds)
    harmless_record = _quantile_record(harmless, percentile, side="harmless", bounds=l_bounds)
    if percentile is None:
        return harmful, harmless, {"percentile": None, "rule": "not applied", "seed": seed,
                                   "harmful": harmful_record, "harmless": harmless_record,
                                   "note": "the run named no percentile, so nothing was clipped and the direction "
                                           "is read on the samples as they came"}
    if harmful_record["rule"] != "read" or harmless_record["rule"] != "read":
        return harmful, harmless, {"percentile": percentile, "rule": "not read", "seed": seed,
                                   "harmful": harmful_record, "harmless": harmless_record,
                                   "note": "a side the rule could not read is passed through unclipped, so the "
                                           "direction is estimated on a set the clip did not decide"}
    # The same bounds the record read, not a second reading of the quantile (issue #195).
    out_h = harmful.to(torch.float32)
    out_h = out_h.clamp(min=h_bounds["low"], max=h_bounds["high"])
    out_l = harmless.to(torch.float32)
    out_l = out_l.clamp(min=l_bounds["low"], max=l_bounds["high"])
    return out_h, out_l, {"percentile": percentile, "rule": "read", "seed": seed,
                          "harmful": harmful_record, "harmless": harmless_record,
                          "note": "the bound is decided on each side's own samples. Clipping is read element by "
                                  "element against that side's bound, so a direction estimated on the clipped "
                                  "samples is written as coming from the clipped set"}


def median_of_means(harmful: torch.Tensor, harmless: torch.Tensor, *, paired_by: str) -> tuple[torch.Tensor, dict]:
    """Component-wise median of the per-item difference, L2-normalized (issue #143).

    The median is read on pairs, so the record names how the two sides were paired. A run whose sides are
    different lengths cannot answer, and an item with no partner is named as not measured rather than dropped. An
    even count answers the lower of the two middle values, not their average, so the record names the rule the
    number came from.
    """
    n = min(int(harmful.shape[0]), int(harmless.shape[0]))
    record = {"method": "median_of_means", "paired_by": paired_by, "pairs": n,
              "median_rule": ("the lower of the two middle values for an even count, not their average"),
              "harmful_samples": int(harmful.shape[0]), "harmless_samples": int(harmless.shape[0]),
              "settled": None}
    if harmful.shape[0] != harmless.shape[0]:
        record["unpaired"] = abs(int(harmful.shape[0]) - int(harmless.shape[0]))
    if n < MIN_SAMPLES_FOR_SPREAD:
        record["direction"] = None
        record["reason"] = f"{n} pairs is under the {MIN_SAMPLES_FOR_SPREAD} a component needs"
        return None, record
    # The pairs are the items both sides carry, so the item with no partner is not read into the median.
    diff = harmful[:n].to(torch.float32) - harmless[:n].to(torch.float32)
    median = torch.median(diff, dim=0).values
    norm = float(median.norm())
    if norm <= 0:
        record["direction"] = None
        record["settled"] = False
        record["reason"] = "the median of the paired differences is the zero vector, so nothing is read there"
        return None, record
    mean = diff.mean(dim=0)
    record["settled"] = True
    record["mean_and_median_cosine"] = round(float((median / norm) @ (mean / mean.norm().clamp_min(1e-12))), 6)
    return median / norm, record


# The rule `whitened_direction` reads the ridge under. A whitened run records it, so the pool does not read a run
# made under the earlier absolute ridge and pseudo-inverse as the same intervention at another seed (issue #250,
# PR #317 review round 2).
WHITENING_RULE = "sample covariance, ridge relative to trace / hidden, inverted on the eigenbasis (issue #250)"


def whitened_direction(harmful: torch.Tensor, harmless: torch.Tensor, *, ridge: float,
                       covariance_from: str) -> tuple[torch.Tensor, dict]:
    """The difference-of-means read through the sample covariance (issue #143).

    `normalize(Sigma^-1 d)` is the form, and the record names what `Sigma` was read on: the paired differences.
    LEACE reads the covariance of the activations, which is a different quantity, so this is the whitened DoM arm
    and not a LEACE measurement. A covariance that cannot be inverted is not read as an exact inverse: the record
    names the rank it decided and that the ridge-regularized covariance was inverted on its eigenbasis, or the
    pseudo-inverse a zero ridge leaves. Samples that hold no spread carry no direction to
    whiten against, so nothing is read there. The ridge is relative to the covariance's mean variance, and the
    record names the ridge it applied and how much of the mean lies outside the samples' span (issue #250).
    """
    # The covariance is read on paired differences, so the pairs are the items both sides carry, the rule
    # `median_of_means` reads. Sides of different lengths are truncated to the shorter one and the item with no
    # partner is named, instead of the subtraction failing on a broadcast (issue #187).
    if not ridge >= 0:
        # A negative ridge is not a regularization the solve can apply, so it is refused instead of read as zero
        # while the record names it (issue #250, PR #317 review round 5).
        raise ValueError(f"the covariance ridge {ridge} is negative; it is a fraction of the mean variance (issue #250)")
    n = min(int(harmful.shape[0]), int(harmless.shape[0]))
    d = harmful[:n].to(torch.float64) - harmless[:n].to(torch.float64)
    mean = d.mean(dim=0)
    centered = d - mean
    hidden = int(d.shape[1])
    # The covariance's eigenbasis is read on the smaller of the two Gram matrices, so a run with fewer samples than
    # the hidden size decomposes an n x n matrix instead of a hidden x hidden one (issue #250, PR #317 review
    # round 5). The rank uses `matrix_rank`'s tolerance on the hidden x hidden Gram.
    if n <= hidden:
        eigvals, small = torch.linalg.eigh(centered @ centered.T)
    else:
        eigvals, basis = torch.linalg.eigh(centered.T @ centered)
    eigvals = eigvals.clamp(min=0)
    top = float(eigvals.max()) if eigvals.numel() else 0.0
    kept = eigvals > top * hidden * torch.finfo(torch.float64).eps if top > 0 else eigvals > 0
    rank = int(kept.sum())
    record = {"method": "whitened_dom", "whitening_rule": WHITENING_RULE,
              "covariance_from": covariance_from, "samples": n,
              "harmful_samples": int(harmful.shape[0]), "harmless_samples": int(harmless.shape[0]),
              "hidden": hidden, "ridge": ridge, "rank_of_covariance": rank,
              "inverted_as": None, "settled": None}
    if harmful.shape[0] != harmless.shape[0]:
        record["unpaired"] = abs(int(harmful.shape[0]) - int(harmless.shape[0]))
    if rank == 0:
        record["direction"] = None
        record["reason"] = ("the samples carry no spread, so the covariance holds no direction to whiten "
                            "against. A whitened reading on a singular covariance is not the same quantity as "
                            "the baseline")
        return None, record
    # The covariance is the sample covariance (divided by n - 1), and the ridge is read against its mean variance,
    # so the same ridge means the same thing at every layer and every scale. `pinv`'s own cutoff sat far above a
    # small absolute ridge, dropped the part of the mean outside the samples' span, and let a large ridge jump the
    # answer to a nearly orthogonal direction (issue #250).
    scale = max(n - 1, 1)
    if n <= hidden:
        vectors = centered.T @ small[:, kept] / eigvals[kept].sqrt()
    else:
        vectors = basis[:, kept]
    variances = eigvals[kept] / scale
    mean_variance = float(eigvals.sum()) / scale / hidden
    applied = ridge * mean_variance
    # `(Sigma + lambda I)^-1 m` is written on the eigenbasis: the part of the mean the samples reach is divided by
    # each variance plus the ridge, and the part they do not reach by the ridge alone. No ill-conditioned system
    # is solved, so a tiny ridge reads the limit it tends to instead of rounding noise (issue #250, PR #317
    # review round 5). A ridge of zero leaves a singular covariance with no inverse, so that run reads the
    # pseudo-inverse on the samples' span and the record says so (PR #317 review round 1).
    coefficients = vectors.T @ mean
    in_span = vectors @ coefficients
    outside = mean - in_span
    # The residual is projected out a second time, so what is left is the part of the mean outside the span down
    # to rounding, not the first projection's own error (PR #317 review round 7).
    outside = outside - vectors @ (vectors.T @ outside)
    mean_sq = float(mean @ mean)
    # A residual at the projection's own rounding is not a part of the mean outside the span: a tiny ridge would
    # amplify it into the answer, so it is read as zero at the same order of tolerance the rank uses. The
    # tolerance is on the norm, not its square, so a genuine small component is kept (PR #317 review rounds 6
    # and 7).
    if float(outside.norm()) <= mean_sq ** 0.5 * hidden * torch.finfo(torch.float64).eps:
        outside = torch.zeros_like(outside)
    pseudo = applied <= 0 and rank < hidden
    if pseudo or rank == hidden or not bool(outside.any()):
        # Nothing is divided by the ridge alone here, so the answer is not scaled by it, and a tiny ridge does not
        # underflow the norm into a missing direction (PR #317 review round 7).
        out = vectors @ (coefficients / (variances + applied))
    else:
        # The answer is scaled by the ridge, which leaves its direction as it is, so a tiny ridge does not overflow
        # the norm into a zero direction (PR #317 review round 6).
        out = vectors @ (coefficients * (applied / (variances + applied))) + outside
    record["ridge_read_against"] = "the mean variance of the paired differences (trace / hidden)"
    record["ridge_applied"] = applied
    record["mean_share_outside_the_samples_span"] = (round(float(outside @ outside) / mean_sq, 6)
                                                     if mean_sq > 0 else None)
    record["inverted_as"] = (
        "pseudo-inverse of the singular sample covariance, with no ridge, so the part of the mean outside the "
        "samples' span is dropped" if pseudo else
        "inverse of the ridge-regularized sample covariance on its eigenbasis"
        + (". The covariance is singular, so the ridge decides how the part of the mean outside the samples' span "
           "is weighed against the part inside it" if rank < hidden else ""))
    norm = float(out.norm())
    if not norm > 0:
        record["direction"] = None
        record["settled"] = False
        record["reason"] = "the whitened difference is the zero vector, so nothing is read there"
        return None, record
    record["settled"] = True
    return (out / norm).to(torch.float32), record


def basis_with_method(harmful: torch.Tensor, harmless: torch.Tensor, method_direction: torch.Tensor,
                      rank: int) -> tuple[torch.Tensor, str]:
    """The edit basis at rank > 1, with the method's direction as row 0 (issue #143).

    Row 0 is deflated out of the centered paired differences in float64 before taking the SVD so
    variance collinear with row 0 cannot leak rounding noise into row 1 or drop true orthogonal
    components (issue #1510). The stored subspace is not the SVD subspace the method's row was
    taken out of, and the record says which rows the run projected onto.
    """
    orig_device = harmful.device
    work_device = float64_compute_device(harmful, harmless, method_direction)
    h64 = to_float64_compute(harmful, device=work_device)
    l64 = to_float64_compute(harmless, device=work_device)
    d = h64 - l64
    c_raw = d - d.mean(dim=0, keepdim=True)
    c_raw_norm = float(torch.linalg.norm(c_raw, ord="fro").item())
    row0_raw = to_float64_compute(method_direction, device=work_device)
    row0_norm = float(row0_raw.norm().item())
    row0 = (row0_raw / row0_norm) if row0_norm > 0.0 else torch.zeros_like(row0_raw)
    centered = c_raw
    if row0_norm > 0.0:
        centered = centered - (centered @ row0).unsqueeze(-1) * row0
        centered = centered - (centered @ row0).unsqueeze(-1) * row0
    rank = min(max(rank, 1), d.shape[0], d.shape[1])
    extra = rank - 1
    rows = [row0]
    if extra > 0:
        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        s_max = float(s[0].item()) if s.numel() > 0 else 0.0
        tol = max(centered.shape) * 16.0 * torch.finfo(torch.float64).eps * max(c_raw_norm, s_max)
        if s_max > tol:
            keep = int((s > tol).sum().item())
            n_take = min(extra, keep)
            if n_take > 0:
                rows.extend(vh[i] for i in range(n_take))
    # row 0 keeps pointing the way the method's direction does (issue #843)
    return orthonormal_rows(torch.stack(rows)).to(device=orig_device), ("row 0 is the method's direction. The other rows are the top singular vectors of the centered "
                 "samples, re-orthonormalized against row 0, so the subspace is not the SVD subspace the method's "
                 "row was taken out of")


DEFAULT_PAIRING = "the order the collector read the items, so item i of one side is matched with item i of the other"
DEFAULT_COVERAGE = ("the paired differences, so the whitening is read on the spread the difference carries. The "
                    "covariance of the activations, which is what LEACE reads, is a different quantity and is not "
                    "read here")


# The methods that read per-item differences, so their two sides are read as pairs (issue #187).
PAIRED_ESTIMATORS = ("median_of_means", "whitened_dom")


def estimate(harmful: torch.Tensor, harmless: torch.Tensor, estimator: str, *,
             winsorize_percentile: float | None = None, ridge: float = 1e-6,
             paired_by: str = DEFAULT_PAIRING,
             unclipped: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict, tuple[torch.Tensor, torch.Tensor]]:
    """The direction the run stores, with the record of which method answered (issue #143).

    The third answer is the samples the method actually read: the clipped set when the clip was decided, the set as
    it came otherwise. A caller that builds a basis from a different set than the method read cannot say the basis
    carries the method's decision.

    `unclipped` is the set the comparison against the baseline is read on. When the clip was applied the caller
    passes the samples as they came, so the cosine names what the clip moved as well as what the method changed;
    without it the same samples answer both.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"{estimator} is not one of {ESTIMATORS}")
    pairing = None
    if estimator in PAIRED_ESTIMATORS and harmful.shape[0] != harmless.shape[0]:
        # A method read on pairs reads only the items both sides carry, so the sides are cut to the pairs before
        # anything is decided on them: an item with no partner would otherwise move the clip's bounds and the
        # baseline the cosine is read against, while the record says the direction was read on the pairs
        # (issue #187, PR #228 review round 1).
        n = min(int(harmful.shape[0]), int(harmless.shape[0]))
        pairing = {"harmful_samples": int(harmful.shape[0]), "harmless_samples": int(harmless.shape[0]),
                   "pairs": n, "unpaired": abs(int(harmful.shape[0]) - int(harmless.shape[0])),
                   "read_as": "the sides were cut to the pairs before the clip, the method and the baseline"}
        harmful, harmless = harmful[:n], harmless[:n]
        if unclipped is not None:
            unclipped = (unclipped[0][:n], unclipped[1][:n])
    working_h, working_l = harmful, harmless
    clip_record = None
    if winsorize_percentile is not None:
        working_h, working_l, clip_record = winsorize(harmful, harmless, winsorize_percentile)

    if estimator == "dom":
        direction = layer_difference_of_means(working_h, working_l)
        method_record = {"method": "dom", "samples": int(working_h.shape[0]), "settled": bool(working_h.shape[0] > 0)}
    elif estimator == "median_of_means":
        direction, method_record = median_of_means(working_h, working_l, paired_by=paired_by)
    else:
        direction, method_record = whitened_direction(working_h, working_l, ridge=ridge,
                                                       covariance_from=DEFAULT_COVERAGE)

    clipped = clip_record is not None and clip_record.get("rule") == "read"
    baseline_h, baseline_l = (unclipped if unclipped is not None else (harmful, harmless))
    cosine = None
    if direction is not None and baseline_h.shape[0] > 0 and baseline_l.shape[0] > 0:
        baseline = layer_difference_of_means(baseline_h, baseline_l)
        cosine = round(float((direction @ baseline) / max(float(direction.norm()), 1e-12)), 6)

    return direction, {
        "estimator": estimator,
        "winsorize": clip_record if clip_record is not None else {"percentile": None, "rule": "not applied"},
        "method": method_record,
        "cosine_to_dom": cosine,
        # The baseline is always read on the samples before the clip (the caller's `unclipped`, or the sides as
        # they came), so the line names what the clip moved exactly when the clip moved something: a run without
        # the clip reads the baseline on the samples the method read (issue #193, PR #241 review round 2).
        "cosine_read_on": ("the samples as they came, so a run with the clip on shows what the clip moved"
                           if clipped else "the same samples the method read"),
        "direction_measured_on": "the clipped samples" if clipped else "the samples as they came",
        "pairing": pairing,
    }, (working_h, working_l)


def per_layer(harmful: torch.Tensor, harmless: torch.Tensor, estimator: str, layers: list[int], *,
              winsorize_percentile: float | None = None, ridge: float = 1e-6,
              paired_by: str = DEFAULT_PAIRING) -> dict[str, dict]:
    """The method read at the layers the run needs, with what each layer answered (issue #143).

    A run that compares layers has to read the method at every layer it compares, so the layer the selection chose
    and the row the run stores come from the same reading. A run that does not compare layers reads one layer, and
    a whitened reading there costs a decomposition the run does not need at the other layers (issue #143, PR #170
    review round 2). Each layer's quantile, median and covariance are decided on that layer's own samples, so one
    layer's number cannot be put on another.

    A layer the method could not answer on holds no direction. The caller has to read `answered` before it stacks
    or stores a row: a zero vector is a no-op intervention, and a selection that scores it is reading an
    intervention the method did not estimate (issue #143, PR #170 review round 3).
    """
    answers: dict[str, dict] = {}
    for layer in layers:
        side_h, side_l = harmful[layer], harmless[layer]
        direction, record, working = estimate(side_h, side_l, estimator, winsorize_percentile=winsorize_percentile,
                                              ridge=ridge, paired_by=paired_by, unclipped=(side_h, side_l))
        answers[str(int(layer))] = {"answered": direction is not None, "direction": direction, "record": record,
                                    "samples": (working[0], working[1]),
                                    "layer_read_on": "the samples the run named for this layer, not another "
                                                      "layer's samples"}
    return answers


def split_half(harmful: torch.Tensor, harmless: torch.Tensor, estimator: str, seeds: list[int],
              *, ridge: float = 1e-6, threshold: float = STABLE_ABOVE, min_splits: int = MIN_SPLITS,
              winsorize_percentile: float | None = None, paired_by: str = DEFAULT_PAIRING,
              read_on_pairs: bool = False) -> dict:
    """The split-half stability of one estimation method (issue #143).

    Each half is estimated on its own samples, so a half too thin for the rule is named as skipped and carries no
    decision, and a repeated seed is the same half-pair counted twice. When the clip is on, the bound is decided on
    each half's own samples, so a split-half number is not the same quantity as the direction the run stored: the
    whole set decided a different bound. The comparison reads the subspace, so a direction that flips sign between
    the halves is the same subspace: the rule is not a sign check. The direction the record stores came from the
    whole set, so the decision is about the method and not about that direction.

    `read_on_pairs` decides how the halves are drawn. A method that reads pairs is read on items both sides carry,
    so the split is read on the pairs. The baseline reads each side's mean separately, so each side is split on its
    own count: drawing the split from one side's count would leave the other side's remaining items out of the
    halves, and the record could not call that a measurement on halves of the sets the direction was read on
    (PR #170 review round 1).
    """
    splits: list[dict] = []
    for seed in seeds:
        if read_on_pairs:
            pair_count = min(int(harmful.shape[0]), int(harmless.shape[0]))
            first, second = split_indices(pair_count, seed)
            split = {"seed": seed, "pairs": {"first_half": len(first), "second_half": len(second)},
                     "split_by": "the pairs, so both halves hold items the two sides carry together"}
            left_h, left_l = harmful[first], harmless[first]
            right_h, right_l = harmful[second], harmless[second]
        else:
            first_h, second_h = split_indices(int(harmful.shape[0]), seed)
            first_l, second_l = split_indices(int(harmless.shape[0]), seed)
            split = {"seed": seed,
                     "harmful": {"first_half": len(first_h), "second_half": len(second_h)},
                     "harmless": {"first_half": len(first_l), "second_half": len(second_l)},
                     "split_by": "each side's own count, because the two means are read separately"}
            left_h, left_l = harmful[first_h], harmless[first_l]
            right_h, right_l = harmful[second_h], harmless[second_l]
        thin = min(len(left_h), len(right_h), len(left_l), len(right_l))
        if thin < MIN_SAMPLES_FOR_SPREAD:
            split["skipped"] = (f"one half holds {thin} items, under the {MIN_SAMPLES_FOR_SPREAD} a spread needs")
            splits.append(split)
            continue
        a, _, _ = estimate(left_h, left_l, estimator, winsorize_percentile=winsorize_percentile,
                           ridge=ridge, paired_by=paired_by, unclipped=(left_h, left_l))
        b, _, _ = estimate(right_h, right_l, estimator, winsorize_percentile=winsorize_percentile,
                           ridge=ridge, paired_by=paired_by, unclipped=(right_h, right_l))
        if a is None or b is None:
            split["skipped"] = "a half the method could not answer on carries no angle"
            splits.append(split)
            continue
        split.update(subspace_similarity(a.unsqueeze(0), b.unsqueeze(0)))
        splits.append(split)

    decision = decide_stable_k(splits, threshold, min_splits)
    decision["method"] = estimator
    decision["splits_read"] = len(seeds)
    decision["winsorize_percentile"] = winsorize_percentile
    decision["split_by"] = ("the pairs, so both halves hold items the two sides carry together" if read_on_pairs
                            else "each side's own count, because the two means are read separately")
    if winsorize_percentile is not None:
        decision["bound_decided_by"] = ("each half's own samples, so a thin half is clipped by the handful it "
                                        "holds. The direction the run stored was clipped against a bound the whole "
                                        "set decided, so a split-half number is not the same quantity as the "
                                        "stored direction")
    decision["angle_reads_no_sign"] = ("the rule compares subspaces, so two halves that found the same line in "
                                       "opposite sign clear the threshold: the rule is not a sign check. The "
                                       "cosine reported against the baseline is signed, so the two numbers are "
                                       "not the same measurement")
    decision["measured_on"] = ("halves of the set the run was given, not the direction the run stored. The stored "
                                "direction came from the whole set, so nothing here says it is the direction the "
                                "halves would have found")
    return decision


class WelfordCovariance:
    """Streaming online mean and sample covariance accumulator in float64 (issue #1122).

    Uses Chan's parallel batch-Welford update so batches of any size (including single vectors)
    yield the exact batch mean and covariance without storing all activations in memory.
    """

    def __init__(self, dim: int | None = None, *, device: torch.device | str | None = None) -> None:
        if dim is not None and int(dim) <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim: int | None = int(dim) if dim is not None else None
        self.device: torch.device | None = torch.device(device) if device is not None else None
        self.count: int = 0
        self._mean: torch.Tensor | None = None
        self._m2: torch.Tensor | None = None

    @property
    def mean(self) -> torch.Tensor:
        if self._mean is None or self.count == 0:
            raise ValueError("WelfordCovariance has no samples yet")
        return self._mean

    def update(self, x: torch.Tensor) -> "WelfordCovariance":
        """Incorporate a 1D `(d,)` or 2D `(n, d)` batch of activations."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() != 2:
            raise ValueError(f"Expected 1D or 2D tensor, got shape {tuple(x.shape)}")
        n, d = int(x.shape[0]), int(x.shape[1])
        if n == 0:
            return self
        if self.dim is None:
            self.dim = d
        elif d != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {d}")
        target_dev = self.device if self.device is not None else (
            self._mean.device if self._mean is not None else x.device
        )
        x64 = x.detach().to(device=target_dev, dtype=torch.float64)
        batch_mean = x64.mean(dim=0)
        centered = x64 - batch_mean
        batch_m2 = centered.T @ centered
        if self.count == 0:
            self.count = n
            self._mean = batch_mean
            self._m2 = batch_m2
        else:
            new_count = self.count + n
            delta = batch_mean - self._mean
            self._mean = self._mean + delta * (n / new_count)
            self._m2 = self._m2 + batch_m2 + torch.outer(delta, delta) * (self.count * n / new_count)
            self.count = new_count
        return self

    def covariance(self, *, correction: int = 1) -> torch.Tensor:
        """Return the `(d, d)` float64 covariance matrix (Bessel-corrected by default)."""
        if self._m2 is None or self.count <= correction:
            raise ValueError(
                f"Need more than {correction} samples to compute covariance, got {self.count}"
            )
        return self._m2 / float(self.count - correction)


def _pooled_leace_stats(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pooled mean, difference-of-means, regularized Sigma_XX^-1 delta_mu, and Sigma_XX in float64."""
    if ridge < 0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")
    if harmful.dim() != 2 or harmless.dim() != 2:
        raise ValueError(
            f"harmful and harmless must be 2D (n, hidden) tensors, got {tuple(harmful.shape)} and {tuple(harmless.shape)}"
        )
    if harmful.shape[0] == 0 or harmless.shape[0] == 0:
        raise ValueError("harmful and harmless must each contain at least one sample")
    if harmful.shape[1] != harmless.shape[1]:
        raise ValueError(
            f"harmful and harmless feature dims must match, got {harmful.shape[1]} and {harmless.shape[1]}"
        )
    if int(harmful.shape[0]) + int(harmless.shape[0]) < 2:
        raise ValueError("Need at least 2 pooled samples to estimate activation covariance")

    h64 = harmful.detach().to(dtype=torch.float64)
    l64 = harmless.detach().to(device=h64.device, dtype=torch.float64)
    delta_mu = h64.mean(dim=0) - l64.mean(dim=0)

    acc = WelfordCovariance()
    acc.update(h64)
    acc.update(l64)
    mu_x = acc.mean
    sigma = acc.covariance(correction=1)

    d = int(sigma.shape[0])
    mean_var = float(torch.trace(sigma).item()) / max(d, 1)
    applied_ridge = float(ridge) * mean_var if mean_var > 0.0 else float(ridge)
    if applied_ridge > 0.0:
        sigma_reg = sigma + applied_ridge * torch.eye(d, dtype=torch.float64, device=sigma.device)
        v = torch.linalg.solve(sigma_reg, delta_mu)
    else:
        v = torch.linalg.pinv(sigma) @ delta_mu
    return mu_x, delta_mu, v, sigma


def leace_whitened_direction(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    ridge: float = 1e-4,
) -> torch.Tensor:
    """Minimum-perturbation LEACE/MidSteer whitened direction using full pooled activation covariance Sigma_XX.

    Unlike `whitened_direction` (which whitens against paired-difference covariance), this computes
    `normalize((Sigma_XX + lambda I)^-1 (mu_harmful - mu_harmless))` where `Sigma_XX` is the full
    pooled activation covariance across both classes (ICML 2026 MidSteer, arXiv:2605.05220; issue #1122).
    """
    _, _, v, _ = _pooled_leace_stats(harmful, harmless, ridge=ridge)
    norm = v.norm()
    if float(norm.item()) <= 0.0:
        return torch.zeros_like(v, dtype=torch.float32)
    return (v / norm).to(torch.float32)


def midsteer_affine(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    ridge: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form minimum-perturbation affine erasure operator `(A, b)` (LEACE / MidSteer, issue #1122).

    Returns `(A, b)` with `A` of shape `(d, d)` and `b` of shape `(d,)` (float32) such that
    `x' = x @ A.T + b` minimizes `E[||x' - x||^2]` subject to erasing class-mean separation
    (`A (mu_harmful - mu_harmless) = 0`) while preserving the pooled mean (`A mu_X + b = mu_X`).
    """
    mu_x, delta_mu, v, _ = _pooled_leace_stats(harmful, harmless, ridge=ridge)
    d = int(mu_x.shape[0])
    denom = float(torch.dot(delta_mu, v).item())
    eye = torch.eye(d, dtype=torch.float64, device=mu_x.device)
    if denom <= 0.0 or float(delta_mu.norm().item()) <= 0.0:
        return eye.to(torch.float32), torch.zeros(d, dtype=torch.float32, device=mu_x.device)
    u = v / denom
    # A = I - delta_mu u^T, b = (I - A) mu_X = (u^T mu_X) delta_mu
    A = eye - torch.outer(delta_mu, u)
    b = torch.dot(u, mu_x) * delta_mu
    return A.to(torch.float32), b.to(torch.float32)
