"""Alpha samplers for the strength search (docs/proposal.md 1.2, issue #5).

The binary search maximizes alpha subject to the gates under the assumption that feasibility degrades
monotonically as alpha grows. That assumption is what lets it reach the maximum in a few trials; when
it breaks the run records the violation (issue #4) but the maximum it returns may still be a local one.

TPE (tree-structured Parzen estimator) does not need the assumption. It puts density on the alphas it
has already evaluated, splits them into the good part of the sample and the rest, and proposes the
point where the good density most dominates the rest. The gates enter by construction: the good part is
taken only among trials that passed every gate, so a proposal comes from where a feasible trial was
actually seen, not from a shape assumed over the range.

It costs more trials than the binary search for the same choice — it has to see a sample before it can
put any density on the range, and every point of the sample is a generation pass — so binary stays the
default and TPE is the opt-in.

The three functions it needs (the trial ordering, feasibility, and which alpha a trial was evaluated
at) are passed in, so the sampler is readable and testable apart from the model: the ordering is the
same `_select_key` the selection rule uses, and feasibility is the same `_feasible` the search checks
inside the loop (issue #13).

With several measures the good part is the front of the feasible sample instead of the best fraction of it
(issue #141). The front is not "the best few trials": a trial on the front is a trial no other trial
dominates on every measure, and a trial that wins on one measure can be dominated on the others. A sampler
that draws from the front has to name the set it drew from, so the front is passed in as a function and the
record can say which part of the sample the proposal came from.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

# Below this the estimator has no sample to fit density on, so it draws at random.
MIN_SAMPLE = 4
# A single point cannot give density to a whole region; without a floor the density of a tight sample
# is a spike and every candidate scores on the spike alone.
MIN_BANDWIDTH = 0.02
# How wide a kernel is over the sample range (TPE's h).
BANDWIDTH_SCALE = 0.25
# TPE's gamma: the fraction of the feasible sample treated as the good part.
RESTRICTION = 0.25


class TPE:
    """TPE over one alpha, with the gates as the constraint side."""

    def __init__(
        self,
        alpha_max: float,
        *,
        key_fn: Callable[[dict], Any],
        feasible_fn: Callable[[dict], bool],
        value_fn: Callable[[dict], float],
        restriction: float = RESTRICTION,
        bandwidth: float = BANDWIDTH_SCALE,
        min_bandwidth: float = MIN_BANDWIDTH,
        min_sample: int = MIN_SAMPLE,
        front_fn: Callable[[list[dict]], set] | None = None,  # the front of the sample (issue #141)
    ):
        self.alpha_max = float(alpha_max)
        self.key_fn = key_fn
        self.feasible_fn = feasible_fn
        self.value_fn = value_fn
        self.restriction = restriction
        self.bandwidth = bandwidth
        self.min_bandwidth = min_bandwidth
        self.min_sample = min_sample
        self.front_fn = front_fn
        self.good_part: dict = {"part": None}
        self.observed: list[dict] = []
        # The points another run measured: they put density on the sample but cannot be the good part, because the
        # gates that decided them were another run's (issue #142, review round 4).
        self.seeded_ids: set[int] = set()

    def observe(self, trial: dict) -> None:
        self.observed.append(trial)

    def _split(self) -> tuple[list[float], list[float]]:
        """The alphas of the good part and of the rest.

        The good part is the best `restriction` fraction of the *feasible* sample. An infeasible trial
        with the best objective value cannot enter it, which is the whole point of treating the gates
        as a constraint: a trial that violated the KL budget is not a good point of the range.

        With a front function the good part is the front of the feasible sample instead (issue #141). The
        gates still come first: a trial that violated a gate is not on the front of the feasible sample,
        however well it looks on the measures, because the front is read on the trials the run could have
        chosen. What the sampler used is recorded, so a run that drew from the front is not read as a run
        that drew from the best fraction, and a run that named a front function and fell back to the
        fraction because its sample held no front trial is recorded as the fallback it was.

        The points another study put enter neither side. Their feasibility is another run's gate decision, so they
        cannot be this run's good part; putting them in the rest would put them in the density the candidate is
        scored against, and the earlier study's promising points would push every proposal away from where it
        actually saw a feasible alpha. They are read as the initial points the run drew around, which is what
        issue #142 asks for (issue #142, review round 5).
        """
        measured_here = [t for t in self.observed if id(t) not in self.seeded_ids]
        feasible = [t for t in measured_here if self.feasible_fn(t)]
        if not feasible:
            # Nothing has passed the gates yet: there is no constrained part, but the sample is still
            # the density of the rest.
            self.good_part = {"part": None,
                              "reason": ("no feasible trial in the sample yet. The points an earlier study put are "
                                         "not read as this run's good part, because the gates that decided them "
                                         "were another run's (issue #142, review round 4)")}
            return [], sorted(self.value_fn(t) for t in measured_here)
        good_ids = set()
        part = f"the best {self.restriction} fraction of the feasible sample"
        if self.front_fn is not None:
            # The front answers with the trial numbers the record names, so the good part is read by number and
            # not by object identity: a copy of the trace would otherwise be a different trial (issue #141).
            front_ids = self.front_fn(feasible)
            good_ids = {id(t) for t in feasible if t.get("trial_id") in front_ids}
            if good_ids:
                part = "the front of the feasible sample"
        if not good_ids:
            n_good = max(1, min(len(feasible), int(round(self.restriction * len(feasible)))))
            good_ids = {id(t) for t in sorted(feasible, key=self.key_fn)[:n_good]}
        self.good_part = {"part": part, "n_good": len(good_ids),
                          "seeded_excluded_from_the_good_part": len([t for t in self.observed
                                                                     if id(t) in self.seeded_ids]),
                          "seeded_read_as": ("the points an earlier study put are read as the initial points this "
                                             "run can draw around, not as observations the proposal is scored "
                                             "against. They enter neither side of the density, so they cannot make "
                                             "the run avoid the region where the earlier study saw a feasible "
                                             "trial (issue #142, review round 5)"),
                          "trial_ids": sorted(str(t.get("trial_id")) for t in feasible if id(t) in good_ids)}
        if self.front_fn is not None and part != "the front of the feasible sample":
            self.good_part["reason"] = ("a front was named but the feasible sample held no trial it could read, "
                                        "so the proposal came from the best fraction instead")
        good = sorted(self.value_fn(t) for t in feasible if id(t) in good_ids)
        bad = sorted(self.value_fn(t) for t in measured_here if id(t) not in good_ids)
        return good, bad

    def seeded_values(self) -> list[float]:
        """The values the points another study put, read as the points the run can draw around (issue #142,
        review round 5)."""
        return [self.value_fn(t) for t in self.observed if id(t) in self.seeded_ids]

    def _bandwidth(self, points: list[float]) -> float:
        span = max(max(points) - min(points), 1e-6) if len(points) > 1 else 0.0
        return max(self.min_bandwidth, self.bandwidth * span)

    def _density(self, x: float, points: list[float]) -> float:
        if not points:
            return 0.0
        bw = self._bandwidth(points)
        return sum(math.exp(-0.5 * ((x - p) / bw) ** 2) / bw for p in points) / len(points)

    def propose(self, rng: random.Random, n_candidates: int = 16) -> float:
        """The next alpha to evaluate.

        Candidates are drawn from both parts (TPE's restriction: the good part is a restricted set, and
        drawing from the rest is what keeps the sampler from collapsing onto the first good point), and
        the candidate where the good density most dominates the rest is taken.

        A point another study put is a place the run can draw around. It is in neither density, so it cannot
        push the proposal away from the region the earlier study found feasible (issue #142, review round 5).
        """
        seeded = self.seeded_values()
        if len(self.observed) < self.min_sample:
            # A study seeds at most a few points, fewer than the sample the density needs, so the first proposals
            # are read around those points rather than as a uniform draw over the range. Otherwise the study the
            # run was given has no effect until its own sample is big enough (issue #142, review round 7).
            if seeded:
                return min(self.alpha_max, max(0.0, rng.choice(seeded) + rng.gauss(0.0, self._bandwidth(seeded))))
            return rng.uniform(0.0, self.alpha_max)
        good, bad = self._split()
        if not good:
            # Nothing feasible has been seen yet, so there is no constrained part to draw from. The points the
            # earlier study put are the initial points the run was given, so the draw is read around one of them.
            if seeded:
                return min(self.alpha_max, max(0.0, rng.choice(seeded) + rng.gauss(0.0, self._bandwidth(seeded))))
            return rng.uniform(0.0, self.alpha_max)

        # Not -1: a candidate can legitimately score below -1 when the good and bad parts overlap (the
        # bad density can be the higher one everywhere), and then a -1 floor throws away the whole
        # fitted sample and the proposal falls back to a uniform draw.
        best_x, best_score = None, -math.inf
        for _ in range(n_candidates):
            if seeded and rng.random() < 0.25:
                src = rng.choice(seeded)
            else:
                src = rng.choice(good) if rng.random() < 0.5 else rng.choice(bad or good)
            x = min(self.alpha_max, max(0.0, src + rng.gauss(0.0, self._bandwidth(good))))
            l_good = max(self._density(x, good), 1e-12)
            l_bad = max(self._density(x, bad), 1e-12) if bad else l_good
            score = math.log(l_good) - math.log(l_bad)
            if score > best_score:
                best_x, best_score = x, score
        return best_x if best_x is not None else rng.uniform(0.0, self.alpha_max)

    def violation(self) -> dict | None:
        """The post-hoc monotonicity check (issue #4).

        The binary search can only see a violation as it walks the range, so TPE records the same thing
        after the fact: feasibility came back at a larger alpha than an alpha that failed. That is the
        assumption the binary search needed, so a TPE run that shows it is a run where the assumption
        did not hold either — and the recorded alphas are read the same way.

        The check is read on the points this run measured. A point another study put carries that study's gate
        flags, so it could make this run report a violation on a point it never measured (issue #142, review
        round 5).
        """
        points = sorted((self.value_fn(t), self.feasible_fn(t)) for t in self.observed
                        if id(t) not in self.seeded_ids)
        failed_below: float | None = None
        for alpha, ok in points:
            if not ok:
                failed_below = alpha
            elif failed_below is not None:
                return {"alpha": alpha, "below_infeasible_at": failed_below}
        return None


SHAPE_DIMS = ("position", "half_width", "min_weight")
SHAPE_RANGES = {"position": (0.3, 0.8), "half_width": (0.2, 0.9), "min_weight": (0.0, 0.5)}
SHAPE_KERNELS = ("trapezoid", "cosine", "gaussian")


class ShapeTPE:
    """TPE over a shape point (issue #140).

    The alpha sampler fits density on one value. A shape is a point, so every dimension gets its own density on
    the values the run already evaluated on that dimension, and the shape itself is read as the frequency the good
    part put. A point is proposed by taking, for each dimension, the candidate where the good density most
    dominates the rest: the proposal comes from where a shape the run could have chosen was actually seen, not
    from a shape assumed over the range.

    The gates enter the same way as the alpha sampler: the good part is taken only among points that passed every
    gate, so a point that violated the KL budget is not a good point of the shape space (issue #13). With several
    measures the good part is the front of the feasible sample (issue #141).

    A dimension the caller fixed is not in the space, and the record says which side put that value: the sampler
    cannot be read as having chosen a position the caller named.
    """

    def __init__(self, *, dims: tuple[str, ...] = SHAPE_DIMS, ranges: dict[str, tuple[float, float]] | None = None,
                 kernels: tuple[str, ...] = SHAPE_KERNELS, categoricals: dict[str, tuple] | None = None,
                 key_fn: Callable[[dict], Any],
                 feasible_fn: Callable[[dict], bool], restriction: float = RESTRICTION,
                 bandwidth: float = BANDWIDTH_SCALE, min_bandwidth: float = MIN_BANDWIDTH,
                 min_sample: int = MIN_SAMPLE, front_fn: Callable[[list[dict]], set] | None = None,
                 fixed: dict[str, Any] | None = None):
        self.fixed = dict(fixed or {})
        self.dims = tuple(d for d in dims if d not in self.fixed)
        self.ranges = {d: (lo, hi) for d, (lo, hi) in (ranges or SHAPE_RANGES).items() if d in self.dims}
        # Each categorical is read on the frequencies the two parts put, not on a density (issue #140). The
        # `kernels` argument is kept so a caller that names only the shape still works.
        self.categoricals = {k: tuple(v) for k, v in (categoricals or {"kernel": kernels}).items()
                             if k not in self.fixed}
        self.key_fn = key_fn
        self.feasible_fn = feasible_fn
        self.restriction = restriction
        self.bandwidth = bandwidth
        self.min_bandwidth = min_bandwidth
        self.min_sample = min_sample
        self.front_fn = front_fn
        self.good_part: dict = {"part": None}
        self.observed: list[dict] = []
        # The points another run measured are read as its measurements, not this run's, so they inform the density
        # but cannot be the good part (issue #142, review round 4).
        self.seeded_ids: set[int] = set()

    def observe(self, point: dict) -> None:
        self.observed.append(point)

    def _split(self) -> tuple[list[dict], list[dict]]:
        """The points the run could have chosen and the rest, on the same rule as the alpha sampler.

        The points another study put enter neither side: they are read as the initial points the run draws around,
        not as observations the proposal is scored against (issue #142, review round 5).
        """
        measured_here = [p for p in self.observed if id(p) not in self.seeded_ids]
        feasible = [p for p in measured_here if self.feasible_fn(p)]
        if not feasible:
            self.good_part = {"part": None,
                              "reason": ("no point this run measured is feasible yet. The points an earlier study "
                                         "put are not read as this run's good part, because the gates that decided "
                                         "them were another run's (issue #142, review round 4)")}
            return [], measured_here
        good_ids = set()
        part = f"the best {self.restriction} fraction of the feasible sample"
        if self.front_fn is not None:
            front_ids = self.front_fn(feasible)
            good_ids = {id(p) for p in feasible if p.get("point_id") in front_ids}
            if good_ids:
                part = "the front of the feasible sample"
        if not good_ids:
            n_good = max(1, min(len(feasible), int(round(self.restriction * len(feasible)))))
            good_ids = {id(p) for p in sorted(feasible, key=self.key_fn)[:n_good]}
        self.good_part = {"part": part, "n_good": len(good_ids),
                          "seeded_excluded_from_the_good_part": len([t for t in self.observed
                                                                     if id(t) in self.seeded_ids]),
                          "seeded_read_as": ("the points an earlier study put are read as the initial points this "
                                             "run can draw around, not as observations the proposal is scored "
                                             "against. They enter neither side of the density, so they cannot make "
                                             "the run avoid the region where the earlier study saw a feasible "
                                             "point (issue #142, review round 5)"),
                          "point_ids": sorted(str(p.get("point_id")) for p in feasible if id(p) in good_ids)}
        if self.front_fn is not None and part != "the front of the feasible sample":
            self.good_part["reason"] = ("a front was named but the feasible sample held no point it could read, "
                                        "so the proposal came from the best fraction instead")
        return [p for p in feasible if id(p) in good_ids], [p for p in measured_here if id(p) not in good_ids]

    def seeded_points(self) -> list[dict]:
        """The points another study put, read as the initial points the run can draw around (issue #142,
        review round 5)."""
        return [p for p in self.observed if id(p) in self.seeded_ids]

    def _bandwidth(self, points: list[float]) -> float:
        span = max(max(points) - min(points), 1e-6) if len(points) > 1 else 0.0
        return max(self.min_bandwidth, self.bandwidth * span)

    def _density(self, x: float, values: list[float]) -> float:
        if not values:
            return 0.0
        bw = self._bandwidth(values)
        return sum(math.exp(-0.5 * ((x - v) / bw) ** 2) / bw for v in values) / len(values)

    def propose(self, rng: random.Random, n_candidates: int = 16) -> dict:
        """The next shape point to evaluate, with which side put each value (issue #140)."""
        point = dict(self.fixed)
        named = {dim: "the caller fixed this value, so the sampler did not choose it" for dim in self.fixed}

        seeded = self.seeded_points()
        if len(self.observed) < self.min_sample:
            # A study seeds fewer points than the sample the density needs, so the first point is read as the
            # initial point the run drew around, not as a draw from the range the run was given (issue #142, review
            # round 7).
            src = seeded[0] if seeded else None
            for dim in self.dims:
                lo, hi = self.ranges[dim]
                vals = [p[dim] for p in seeded if dim in p]
                if vals:
                    point[dim] = min(hi, max(lo, rng.choice(vals) + rng.gauss(0.0, self._bandwidth(vals))))
                    named[dim] = ("the value a point another study put is drawn around, because this run measured "
                                  "no point yet. The point is not read as this run's good part, and it is not read "
                                  "against the rest of the sample either (issue #142, review round 7)")
                else:
                    point[dim] = rng.uniform(lo, hi)
                    named[dim] = ("the sample held no point to fit density on, so this value is a draw from the "
                                  f"range the run was given ({lo} to {hi})")
            for name, choices in self.categoricals.items():
                if not choices:
                    continue
                if src is not None and src.get(name) in choices:
                    point[name] = src[name]
                    named[name] = (f"the {name} a point another study put is read as the initial point this run "
                                   "drew. The point is not this run's good part, and no density was fitted on a "
                                   "sample this run measured (issue #142, review round 7)")
                else:
                    point[name] = rng.choice(choices)
                    named[name] = (f"the sample held no point, so the {name} is a draw from the values the run was "
                                   "given, not a choice the density could make")
            # No density was fitted for this point, so the record does not read it as one the density proposed
            # (issue #474).
            return {"point": point, "named_by": named, "good_part": dict(self.good_part), "density_read": False}

        good, rest = self._split()
        seeded = self.seeded_points()
        for dim in self.dims:
            good_vals = [p[dim] for p in good]
            rest_vals = [p[dim] for p in rest]
            seeded_vals = [p[dim] for p in seeded if dim in p]
            lo, hi = self.ranges[dim]
            if not good_vals:
                if seeded_vals:
                    # The earlier study's point is the initial point the run was given, so the draw is read around
                    # it. It is not this run's good part, and it is not in the density the proposal is scored
                    # against either (issue #142, review round 5).
                    point[dim] = min(hi, max(lo, rng.choice(seeded_vals) + rng.gauss(0.0, self._bandwidth(seeded_vals))))
                    named[dim] = ("the value the point another study put is drawn around. The point is not this "
                                  "run's good part, and the draw is not read against the rest of the sample, "
                                  "because the run never measured it (issue #142, review round 5)")
                else:
                    point[dim] = rng.uniform(lo, hi)
                    named[dim] = "no feasible point carried this dimension, so the value is a draw from the range"
                continue
            best_x, best_score = None, -math.inf
            for _ in range(n_candidates):
                if seeded_vals and rng.random() < 0.25:
                    src = rng.choice(seeded_vals)
                else:
                    src = rng.choice(good_vals) if rng.random() < 0.5 else rng.choice(rest_vals or good_vals)
                x = min(hi, max(lo, src + rng.gauss(0.0, self._bandwidth(good_vals))))
                l_good = max(self._density(x, good_vals), 1e-12)
                l_bad = max(self._density(x, rest_vals), 1e-12) if rest_vals else l_good
                score = math.log(l_good) - math.log(l_bad)
                if score > best_score:
                    best_x, best_score = x, score
            point[dim] = best_x if best_x is not None else rng.uniform(lo, hi)
            named[dim] = ("the good density proposed it, read against the rest of the sample this run measured. "
                          "A candidate drawn around a point another study put is scored on the same density, so "
                          "that point can be proposed without pushing the other proposals away (issue #142, "
                          "review round 5)"
                          if best_x is not None else "no candidate scored on the density, so the draw is the value")

        for name, choices in self.categoricals.items():
            if not choices:
                continue
            good_counts = {c: sum(1 for p in good if p.get(name) == c) for c in choices}
            rest_counts = {c: sum(1 for p in rest if p.get(name) == c) for c in choices}
            # A value the good part never put cannot be proposed by the good density, so it is not scored against
            # a floor the rest also misses: a category absent from both parts would beat one the sample actually
            # put on the good side (issue #140, review round 1).
            present = [c for c in choices if good_counts[c]]
            if not present:
                # When the sample has no point this run measured, the value another study put is what the run can
                # draw. A seed pool that reaches the sample threshold leaves the good part empty, so a categorical
                # search that ignores the seeded value reads as a search that used nothing it was given (issue
                # #142, review round 17).
                seeded_cat = [p.get(name) for p in seeded if p.get(name) in choices]
                if seeded_cat:
                    point[name] = rng.choice(seeded_cat)
                    named[name] = (f"the good part held no point this run measured, so the {name} is the value a "
                                   "point another study put, read as the initial point this run drew. The point is "
                                   "not read as this run's good part (issue #142, review round 17)")
                else:
                    point[name] = rng.choice(choices)
                    named[name] = (f"the good part held no point with this {name}, so the value is a draw from the "
                                   "space the run was given, not a choice the density could make")
                continue
            best_c = max(present, key=lambda c: math.log(good_counts[c]) - math.log(max(rest_counts[c], 1e-12)))
            point[name] = best_c
            named[name] = (f"the {name} the good part put most often, read against the frequencies the rest put")
        # The density was read only when this run's sample held a feasible point to fit it on (issue #474).
        return {"point": point, "named_by": named, "good_part": dict(self.good_part), "density_read": bool(good)}
