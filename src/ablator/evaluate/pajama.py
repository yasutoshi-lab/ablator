"""PAJAMA: Fast deterministic pairwise program-distillation committee + uncertainty router (arXiv:2607.22561, #1183).

Serves as Stage 0 of ``CascadeJudge`` for **pairwise comparison only** (edited vs base quality/win-rate):
- Evaluates stdlib-only deterministic rubric programs ``score_j(prompt, resp)`` anti-symmetrically
  (``delta_j = score_j(prompt, a) - score_j(prompt, b)``), guaranteeing 0.00% position bias.
- Calibrates per-program abstention margins ``tau_j`` and Snorkel-style log-odds reliability weights ``w_j``
  on a labeled validation split.
- Routes uncertain pairs (``|posterior - 0.5| < posterior_margin`` or ``vote_variance > max_vote_variance``
  or full abstention) to an LLM fallback judge.
- Emits per-category accuracy and fallback-rate audit reports and SHA-256 hashes of all rubric programs
  for manifest reproducibility.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProgramRubric:
    """One deterministic stdlib-only rubric scoring program."""

    name: str
    source_code: str
    score_fn: Callable[[str, str], float]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.source_code.encode("utf-8")).hexdigest()


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class PairwiseProgramCommittee:
    """PAJAMA Stage-0 deterministic pairwise filter with weak-supervision aggregation & uncertainty routing (#1183)."""

    def __init__(
        self,
        programs: Sequence[ProgramRubric],
        *,
        posterior_margin: float = 0.20,
        max_vote_variance: float = 0.60,
    ):
        if not programs:
            raise ValueError("PairwiseProgramCommittee requires at least one ProgramRubric")
        if not (0.0 <= float(posterior_margin) < 0.5):
            raise ValueError(f"posterior_margin must be in [0, 0.5), got {posterior_margin!r}")
        if float(max_vote_variance) < 0.0:
            raise ValueError(f"max_vote_variance must be >= 0, got {max_vote_variance!r}")
        self.programs = list(programs)
        self.posterior_margin = float(posterior_margin)
        self.max_vote_variance = float(max_vote_variance)
        self.taus: dict[str, float] = {p.name: 0.0 for p in self.programs}
        self.weights: dict[str, float] = {p.name: 1.0 for p in self.programs}
        self.calibrated = False

    def _raw_deltas(self, prompt: str, resp_a: str, resp_b: str) -> dict[str, float]:
        # Strictly anti-symmetric: delta(a, b) == -delta(b, a) -> 0.00% position bias.
        return {
            p.name: float(p.score_fn(prompt, resp_a)) - float(p.score_fn(prompt, resp_b))
            for p in self.programs
        }

    def calibrate(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        tau_quantiles: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75),
        min_coverage: float = 0.20,
    ) -> dict[str, Any]:
        """Calibrate per-program abstention margins ``tau_j`` and log-odds weights ``w_j`` on labeled pairs (#1183).

        Each pair dict has keys ``prompt``, ``response_a``, ``response_b``, ``label`` (``'A'`` or ``'B'``),
        and optional ``category``. Returns per-category accuracy and fallback-rate audit report.
        """
        if not pairs:
            raise ValueError("calibrate requires at least one labeled pair")

        deltas_by_prog: dict[str, list[float]] = {p.name: [] for p in self.programs}
        labels: list[int] = []
        for row in pairs:
            lbl = str(row["label"]).strip().upper()
            if lbl not in ("A", "B"):
                raise ValueError(f"calibration label must be 'A' or 'B', got {row['label']!r}")
            labels.append(1 if lbl == "A" else -1)
            d = self._raw_deltas(str(row["prompt"]), str(row["response_a"]), str(row["response_b"]))
            for name, val in d.items():
                deltas_by_prog[name].append(val)

        n = len(labels)
        for p in self.programs:
            ds = deltas_by_prog[p.name]
            abs_sorted = sorted(abs(v) for v in ds)
            best_tau = 0.0
            best_acc = 0.5
            best_score = -1.0
            for q in tau_quantiles:
                idx = min(n - 1, max(0, math.floor(float(q) * (n - 1))))
                tau = abs_sorted[idx]
                correct = 0
                voted = 0
                for delta, y in zip(ds, labels):
                    if abs(delta) > tau:
                        voted += 1
                        if (1 if delta > 0 else -1) == y:
                            correct += 1
                cov = voted / n
                if voted == 0 or cov < float(min_coverage):
                    continue
                acc = correct / voted
                # Balance precision and coverage
                obj = (acc - 0.5) * math.sqrt(cov)
                if obj > best_score:
                    best_score = obj
                    best_tau = tau
                    best_acc = acc
            self.taus[p.name] = float(best_tau)
            # Snorkel-style log-odds reliability weight: log(acc / (1 - acc)), clamped for stability
            clamped_acc = min(0.98, max(0.02, best_acc))
            self.weights[p.name] = max(0.0, math.log(clamped_acc / (1.0 - clamped_acc)))

        self.calibrated = True
        return self.audit_categories(pairs)

    def predict_one(self, prompt: str, resp_a: str, resp_b: str) -> dict[str, Any]:
        """Run Stage-0 deterministic program committee and uncertainty router on one pair."""
        deltas = self._raw_deltas(prompt, resp_a, resp_b)
        votes: list[int] = []
        weighted_sum = 0.0
        for p in self.programs:
            d = deltas[p.name]
            tau = self.taus[p.name]
            if d > tau:
                v = 1
            elif d < -tau:
                v = -1
            else:
                v = 0
            if v != 0:
                votes.append(v)
                weighted_sum += self.weights[p.name] * v

        if not votes:
            posterior = 0.5
            vote_var = 1.0
            uncertain = True
            verdict = None
        else:
            posterior = _sigmoid(weighted_sum)
            mean_v = sum(votes) / len(votes)
            vote_var = sum((v - mean_v) ** 2 for v in votes) / len(votes)
            uncertain = (abs(posterior - 0.5) < self.posterior_margin) or (vote_var > self.max_vote_variance)
            verdict = None if uncertain else ("A" if posterior >= 0.5 else "B")

        return {
            "verdict": verdict,
            "posterior_a": posterior,
            "vote_variance": vote_var,
            "n_active_votes": len(votes),
            "route_to_fallback": uncertain,
        }

    def compare_batch(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        fallback_judge: Callable[[str, str, str], str] | None = None,
    ) -> dict[str, Any]:
        """Run Stage-0 committee over a batch, routing uncertain items to ``fallback_judge`` (CascadeJudge stage 0)."""
        results: list[dict[str, Any]] = []
        routed = 0
        for idx, row in enumerate(pairs):
            prompt = str(row["prompt"])
            ra = str(row["response_a"])
            rb = str(row["response_b"])
            pred = self.predict_one(prompt, ra, rb)
            if pred["route_to_fallback"]:
                routed += 1
                if fallback_judge is not None:
                    fb = str(fallback_judge(prompt, ra, rb)).strip().upper()
                    pred["verdict"] = fb
                    pred["decided_by"] = "fallback_judge"
                else:
                    pred["decided_by"] = "abstained_no_fallback"
            else:
                pred["decided_by"] = "pajama_stage0"
            pred["index"] = idx
            if "category" in row:
                pred["category"] = str(row["category"])
            results.append(pred)

        n = len(pairs)
        fallback_rate = (routed / n) if n else 0.0
        return {
            "n": n,
            "fallback_count": routed,
            "fallback_rate": fallback_rate,
            "results": results,
            "manifest": self.to_manifest(fallback_rate=fallback_rate),
        }

    def audit_categories(self, pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Compute per-category Stage-0 accuracy and fallback rate so regressions (e.g. Rich-Content) are surfaced."""
        by_cat: dict[str, dict[str, int]] = {}
        for row in pairs:
            cat = str(row.get("category") or "default")
            slot = by_cat.setdefault(cat, {"n": 0, "decided": 0, "correct": 0, "fallback": 0})
            slot["n"] += 1
            pred = self.predict_one(str(row["prompt"]), str(row["response_a"]), str(row["response_b"]))
            if pred["route_to_fallback"]:
                slot["fallback"] += 1
            else:
                slot["decided"] += 1
                if pred["verdict"] == str(row["label"]).strip().upper():
                    slot["correct"] += 1

        report: dict[str, dict[str, Any]] = {}
        for cat, s in sorted(by_cat.items()):
            report[cat] = {
                "n": s["n"],
                "fallback_rate": s["fallback"] / s["n"] if s["n"] else 0.0,
                "stage0_accuracy": (s["correct"] / s["decided"]) if s["decided"] else None,
                "stage0_coverage": s["decided"] / s["n"] if s["n"] else 0.0,
            }
        return {"categories": report, "manifest": self.to_manifest()}

    def to_manifest(self, *, fallback_rate: float | None = None) -> dict[str, Any]:
        """Full reproducibility manifest: rubric SHA-256 hashes, calibrated ``tau_j``, weights, thresholds."""
        return {
            "stage": "cascade_stage0_pajama",
            "mode": "pairwise_only",
            "calibrated": self.calibrated,
            "rubric_hashes": {p.name: p.sha256 for p in self.programs},
            "calibrated_taus": dict(self.taus),
            "weights": dict(self.weights),
            "routing_thresholds": {
                "posterior_margin": self.posterior_margin,
                "max_vote_variance": self.max_vote_variance,
            },
            "fallback_rate": fallback_rate,
        }
