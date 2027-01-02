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
import numbers
from collections.abc import Callable, Mapping, Sequence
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


def _validate_finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _normalize_fallback_verdict(raw: Any) -> str | None:
    """Validate and normalize a pairwise fallback judge verdict strictly to 'A' or 'B' (issue #1517)."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip().upper()
    return norm if norm in ("A", "B") else None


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
        prog_list = list(programs)
        if len({p.name for p in prog_list}) != len(prog_list):
            raise ValueError("PairwiseProgramCommittee requires unique ProgramRubric names")
        pm = _validate_finite_real(posterior_margin, "posterior_margin")
        if not (0.0 <= pm < 0.5):
            raise ValueError(f"posterior_margin must be in [0, 0.5), got {posterior_margin!r}")
        mvv = _validate_finite_real(max_vote_variance, "max_vote_variance")
        if mvv < 0.0:
            raise ValueError(f"max_vote_variance must be >= 0, got {max_vote_variance!r}")
        self.programs = prog_list
        self.posterior_margin = pm
        self.max_vote_variance = mvv
        self.taus: dict[str, float] = {p.name: 0.0 for p in self.programs}
        self.weights: dict[str, float] = {p.name: 1.0 for p in self.programs}
        self.calibrated = False

    def _raw_deltas(self, prompt: str, resp_a: str, resp_b: str) -> dict[str, float]:
        # Strictly anti-symmetric: delta(a, b) == -delta(b, a) -> 0.00% position bias.
        deltas: dict[str, float] = {}
        for p in self.programs:
            raw_a = p.score_fn(prompt, resp_a)
            raw_b = p.score_fn(prompt, resp_b)
            if not isinstance(raw_a, numbers.Real) or not isinstance(raw_b, numbers.Real):
                raise ValueError(
                    f"rubric {p.name!r} score_fn must return real numbers, got ({raw_a!r}, {raw_b!r})"
                )
            sa = float(raw_a)
            sb = float(raw_b)
            delta = sa - sb
            if not (math.isfinite(sa) and math.isfinite(sb) and math.isfinite(delta)):
                raise ValueError(
                    f"rubric {p.name!r} score_fn produced non-finite values ({raw_a!r}, {raw_b!r})"
                )
            deltas[p.name] = delta
        return deltas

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
        min_cov = _validate_finite_real(min_coverage, "min_coverage")
        if not (0.0 <= min_cov <= 1.0):
            raise ValueError(f"min_coverage must be in [0.0, 1.0], got {min_coverage!r}")
        q_list: list[float] = []
        for q in tau_quantiles:
            qf = _validate_finite_real(q, "tau_quantiles entry")
            if not (0.0 <= qf <= 1.0):
                raise ValueError(f"tau_quantiles entries must be in [0.0, 1.0], got {q!r}")
            q_list.append(qf)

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
            # Always include tau = 0.0 so tie-free binary rubrics (where every |delta| == 1.0)
            # calibrate cleanly via abs(delta) > 0.0 while still excluding exact ties (delta == 0.0) (#1517).
            candidate_taus: list[float] = [0.0]
            seen_taus: set[float] = {0.0}
            for qf in q_list:
                idx = min(n - 1, max(0, math.floor(qf * (n - 1))))
                cand_tau = abs_sorted[idx]
                if cand_tau not in seen_taus:
                    seen_taus.add(cand_tau)
                    candidate_taus.append(cand_tau)

            best_tau = 0.0
            best_acc = 0.5
            best_score = -1.0
            for tau in candidate_taus:
                correct = 0
                voted = 0
                for delta, y in zip(ds, labels):
                    if abs(delta) > tau:
                        voted += 1
                        if (1 if delta > 0 else -1) == y:
                            correct += 1
                cov = voted / n
                if voted == 0 or cov < min_cov:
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
        pm = _validate_finite_real(self.posterior_margin, "posterior_margin")
        if not (0.0 <= pm < 0.5):
            raise ValueError(f"posterior_margin must be in [0, 0.5), got {self.posterior_margin!r}")
        mvv = _validate_finite_real(self.max_vote_variance, "max_vote_variance")
        if mvv < 0.0:
            raise ValueError(f"max_vote_variance must be >= 0, got {self.max_vote_variance!r}")

        deltas = self._raw_deltas(prompt, resp_a, resp_b)
        votes: list[int] = []
        weighted_sum = 0.0
        active_weight_total = 0.0
        for p in self.programs:
            w = _validate_finite_real(self.weights[p.name], f"weight[{p.name!r}]")
            if w <= 0.0:
                # Discarded rubrics with weight <= 0 must not vote or pollute vote_variance (#1517).
                continue
            tau = _validate_finite_real(self.taus[p.name], f"tau[{p.name!r}]")
            if tau < 0.0:
                raise ValueError(f"tau for rubric {p.name!r} must be >= 0, got {self.taus[p.name]!r}")
            d = deltas[p.name]
            if d > tau:
                v = 1
            elif d < -tau:
                v = -1
            else:
                v = 0
            if v != 0:
                votes.append(v)
                weighted_sum += w * v
                active_weight_total += w

        if not votes or active_weight_total <= 0.0:
            posterior = 0.5
            vote_var = 1.0
            uncertain = True
            verdict = None
        else:
            posterior = _sigmoid(weighted_sum)
            mean_v = sum(votes) / len(votes)
            vote_var = sum((v - mean_v) ** 2 for v in votes) / len(votes)
            # Exact ties (weighted_sum == 0.0 or posterior == 0.5) must abstain symmetrically rather than
            # defaulting to "A", preserving the 0.00% positional-bias guarantee even at posterior_margin=0 (#1517).
            is_exact_tie = (weighted_sum == 0.0) or (posterior == 0.5)
            uncertain = is_exact_tie or (abs(posterior - 0.5) < pm) or (vote_var > mvv)
            verdict = None if uncertain else ("A" if posterior > 0.5 else "B")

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
        fallback_judge: Callable[[str, str, str], str | None] | None = None,
        efficient_jev_judge: Any | None = None,
    ) -> dict[str, Any]:
        """Run Stage-0 committee over a batch, routing uncertain items through optional Stage-1 EfficientJev
        (Binary Balanced XOR + KVR OFF, #1417) and escalating only ``a < tau`` items to ``fallback_judge``."""
        if efficient_jev_judge is not None:
            import inspect

            from .efficient_jev import validate_efficient_jev_scope

            cfg = getattr(efficient_jev_judge, "config", None)
            if cfg is not None and hasattr(cfg, "task_mode"):
                validate_efficient_jev_scope(cfg.task_mode)
            elif hasattr(efficient_jev_judge, "task_mode"):
                validate_efficient_jev_scope(efficient_jev_judge.task_mode)
            else:
                raise ValueError(
                    "efficient_jev_judge must expose a validated config.task_mode or task_mode "
                    "(EfficientJev scope guard is fail-closed, #1417)"
                )
            eval_pair_fn = getattr(efficient_jev_judge, "evaluate_pair", None)
            if not callable(eval_pair_fn):
                raise ValueError(
                    "efficient_jev_judge for PairwiseProgramCommittee must implement evaluate_pair(prompt, resp_a, resp_b) "
                    "so both (A, B) and (B, A) orderings swap response positions without truncating response B (#1417)"
                )
            try:
                inspect.signature(eval_pair_fn).bind("p", "a", "b", run_fallback=False)
            except TypeError as exc:
                raise ValueError(
                    "efficient_jev_judge.evaluate_pair must accept (prompt, resp_a, resp_b, *, run_fallback=False)"
                ) from exc
            except ValueError:
                pass
            choices = getattr(efficient_jev_judge, "choices", None)
            if choices is None or {str(c).strip().upper() for c in choices} != {"A", "B"} or len(choices) != 2:
                raise ValueError(
                    "efficient_jev_judge for PairwiseProgramCommittee must evaluate binary pairwise choices ('A', 'B'), "
                    f"got {choices!r}"
                )
            # Resolve and validate agreement_threshold once before the loop so per-item gating
            # and summary/manifest reporting always use the exact same threshold (fail-fast).
            raw_tau = getattr(efficient_jev_judge, "agreement_threshold", None)
            if raw_tau is None:
                jev_tau = 1.0
            elif (
                isinstance(raw_tau, bool)
                or not isinstance(raw_tau, numbers.Real)
                or not math.isfinite(float(raw_tau))
                or not (0.0 <= float(raw_tau) <= 1.0)
            ):
                raise ValueError(
                    "efficient_jev_judge.agreement_threshold must be a finite number in [0.0, 1.0] or None, "
                    f"got {raw_tau!r}"
                )
            else:
                jev_tau = float(raw_tau)
        else:
            jev_tau = 1.0

        results: list[dict[str, Any]] = []
        stage0_routed = 0
        stage1_accepted = 0
        stage1_escalated = 0
        fallback_routed = 0
        agreements: list[float] = []

        for idx, row in enumerate(pairs):
            prompt = str(row["prompt"])
            ra = str(row["response_a"])
            rb = str(row["response_b"])
            pred = self.predict_one(prompt, ra, rb)
            if pred["route_to_fallback"]:
                stage0_routed += 1
                if efficient_jev_judge is not None:
                    jev_res = efficient_jev_judge.evaluate_pair(prompt, ra, rb, run_fallback=False)
                    is_map = isinstance(jev_res, Mapping)
                    raw_agr = jev_res.get("layout_agreement") if is_map else None
                    agreement: float | None = None
                    if isinstance(raw_agr, numbers.Real) and not isinstance(raw_agr, bool):
                        f_agr = float(raw_agr)
                        if math.isfinite(f_agr) and 0.0 <= f_agr <= 1.0:
                            agreement = f_agr
                    if agreement is not None:
                        agreements.append(agreement)
                    # Always enforce the single resolved judge threshold `jev_tau` (never allow
                    # a per-item mapping payload to override or lower tau).
                    tau = jev_tau
                    raw_verdict = jev_res.get("verdict") if is_map else None
                    norm_verdict = str(raw_verdict).strip().upper() if raw_verdict is not None else None
                    has_tie = bool(jev_res.get("aggregated_tie", False)) if is_map else True
                    routed_flag = bool(jev_res.get("route_to_fallback", False)) if is_map else True
                    accept_stage1 = (
                        not routed_flag
                        and not has_tie
                        and agreement is not None
                        and agreement >= tau
                        and norm_verdict in ("A", "B")
                    )
                    pred["efficient_jev"] = {
                        "k": int(
                            jev_res.get("k", getattr(efficient_jev_judge, "k", 2))
                            if is_map
                            else getattr(efficient_jev_judge, "k", 2)
                        ),
                        "m": int(
                            jev_res.get("m", getattr(efficient_jev_judge, "m", 2))
                            if is_map
                            else getattr(efficient_jev_judge, "m", 2)
                        ),
                        "kvr_enabled": bool(
                            jev_res.get("kvr_enabled", getattr(efficient_jev_judge, "kvr_enabled", False))
                            if is_map
                            else getattr(efficient_jev_judge, "kvr_enabled", False)
                        ),
                        "layout_agreement": agreement,
                        "layout_winners": (
                            list(jev_res.get("layout_winners", [])) if is_map else []
                        ),
                        "agreement_threshold": tau,
                        "route_to_fallback": not accept_stage1,
                    }
                    if accept_stage1:
                        stage1_accepted += 1
                        pred["verdict"] = norm_verdict
                        pred["decided_by"] = "efficient_jev_stage1"
                        pred["stage0_routed"] = True
                        pred["route_to_fallback"] = False
                    else:
                        stage1_escalated += 1
                        fallback_routed += 1
                        pred["stage0_routed"] = True
                        pred["escalated_from"] = "efficient_jev_stage1"
                        if fallback_judge is not None:
                            fb = _normalize_fallback_verdict(fallback_judge(prompt, ra, rb))
                            if fb is not None:
                                pred["verdict"] = fb
                                pred["decided_by"] = "fallback_judge"
                            else:
                                pred["verdict"] = None
                                pred["decided_by"] = "fallback_unusable"
                        else:
                            pred["decided_by"] = "abstained_no_fallback"
                else:
                    fallback_routed += 1
                    if fallback_judge is not None:
                        fb = _normalize_fallback_verdict(fallback_judge(prompt, ra, rb))
                        if fb is not None:
                            pred["verdict"] = fb
                            pred["decided_by"] = "fallback_judge"
                        else:
                            pred["verdict"] = None
                            pred["decided_by"] = "fallback_unusable"
                    else:
                        pred["decided_by"] = "abstained_no_fallback"
            else:
                pred["decided_by"] = "pajama_stage0"
            pred["index"] = idx
            if "category" in row:
                pred["category"] = str(row["category"])
            results.append(pred)

        n = len(pairs)
        fallback_rate = (fallback_routed / n) if n else 0.0
        if efficient_jev_judge is None:
            return {
                "n": n,
                "fallback_count": fallback_routed,
                "fallback_rate": fallback_rate,
                "results": results,
                "manifest": self.to_manifest(fallback_rate=fallback_rate),
            }

        jev_cfg = getattr(efficient_jev_judge, "config", None)
        jev_task_mode = (
            jev_cfg.task_mode
            if (jev_cfg is not None and hasattr(jev_cfg, "task_mode"))
            else getattr(efficient_jev_judge, "task_mode", "pairwise_choice_judge")
        )
        jev_summary = {
            "stage": "cascade_stage1_efficient_jev",
            "reference": "arXiv:2612.17597",
            "task_mode": str(jev_task_mode),
            "k": int(getattr(efficient_jev_judge, "k", 2)),
            "m": int(getattr(efficient_jev_judge, "m", 2)),
            "kvr_enabled": bool(getattr(efficient_jev_judge, "kvr_enabled", False)),
            "exact_mode": not bool(getattr(efficient_jev_judge, "kvr_enabled", False)),
            "agreement_threshold": jev_tau,
            "stage0_routed_count": stage0_routed,
            "stage0_routed_rate": (stage0_routed / n) if n else 0.0,
            "stage1_accepted_count": stage1_accepted,
            "stage1_escalated_count": stage1_escalated,
            "stage1_escalation_rate": (stage1_escalated / stage0_routed) if stage0_routed else None,
            "mean_layout_agreement": (sum(agreements) / len(agreements)) if agreements else None,
        }
        return {
            "n": n,
            "stage0_routed_count": stage0_routed,
            "stage0_routed_rate": (stage0_routed / n) if n else 0.0,
            "stage1_efficient_jev_accepted": stage1_accepted,
            "stage1_efficient_jev_escalated": stage1_escalated,
            "fallback_count": fallback_routed,
            "fallback_rate": fallback_rate,
            "efficient_jev": jev_summary,
            "results": results,
            "manifest": self.to_manifest(fallback_rate=fallback_rate, efficient_jev=jev_summary),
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

    def to_manifest(
        self,
        *,
        fallback_rate: float | None = None,
        efficient_jev: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Full reproducibility manifest: rubric SHA-256 hashes, calibrated ``tau_j``, weights, thresholds."""
        payload: dict[str, Any] = {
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
        if efficient_jev is not None:
            payload["efficient_jev"] = dict(efficient_jev)
        return payload


class PairwiseEfficientJevJudge:
    """Pairwise (A vs B) Binary Balanced XOR adapter (K=2, M=2, KVR OFF) for PAJAMA Stage-1 routing (#1417).

    Evaluates every pair in both balanced orderings ``(response_a, response_b)`` and
    ``(response_b, response_a)`` using ``score_ordered_pair_fn(prompt, first_resp, second_resp)``
    which returns ``(score_first, score_second)``. Escalates to a generative fallback judge iff
    layout agreement ``a < agreement_threshold`` (or scores tie).
    """

    def __init__(
        self,
        score_ordered_pair_fn: Callable[[str, str, str], tuple[float, float]],
        *,
        agreement_threshold: float = 1.0,
        kvr_enabled: bool = False,
        allow_approximate_kvr: bool = False,
        aggregation: str = "mean_score",
        fallback_judge: Callable[[str, str, str], str | None] | None = None,
    ):
        from .efficient_jev import (
            EfficientJevConfig,
            generate_binary_balanced_xor_design,
        )

        self._score_ordered_pair_fn = score_ordered_pair_fn
        self._fallback_judge = fallback_judge
        self.config = EfficientJevConfig(
            task_mode="pairwise_choice_judge",
            agreement_threshold=agreement_threshold,
            kvr_enabled=kvr_enabled,
            allow_approximate_kvr=allow_approximate_kvr,
            aggregation=aggregation,
        )
        self.choices: tuple[str, ...] = ("A", "B")
        self.design = generate_binary_balanced_xor_design(2)
        self.k: int = self.design["k"]
        self.m: int = self.design["m"]

    @property
    def kvr_enabled(self) -> bool:
        return self.config.kvr_enabled

    @property
    def agreement_threshold(self) -> float:
        return self.config.agreement_threshold

    def evaluate_pair(
        self,
        prompt: str,
        resp_a: str,
        resp_b: str,
        *,
        agreement_threshold: float | None = None,
        run_fallback: bool = True,
    ) -> dict[str, Any]:
        """Run Binary Balanced XOR (M=2: (A, B) and (B, A)) on one pair and escalate iff ``a < tau``."""
        from .efficient_jev import EfficientJevChoiceJudge

        p_str, a_str, b_str = str(prompt), str(resp_a), str(resp_b)

        def _score_layout(_prefix: str, ordered_choices: Sequence[str]) -> tuple[float, float]:
            if tuple(ordered_choices) == ("A", "B"):
                return self._score_ordered_pair_fn(p_str, a_str, b_str)
            if tuple(ordered_choices) == ("B", "A"):
                return self._score_ordered_pair_fn(p_str, b_str, a_str)
            raise ValueError(f"Unexpected pairwise layout order: {ordered_choices!r}")

        fb_fn = (
            (lambda _resp, _req: _normalize_fallback_verdict(self._fallback_judge(p_str, a_str, b_str)))
            if self._fallback_judge is not None
            else None
        )
        judge = EfficientJevChoiceJudge(
            choices=self.choices,
            score_layout_fn=_score_layout,
            generative_fallback_fn=fb_fn,
            prompt_builder=lambda _resp, req: req,
            config=self.config,
            name="pajama_efficient_jev_pairwise",
        )
        return judge.evaluate_one(
            "",
            p_str,
            agreement_threshold=agreement_threshold,
            run_fallback=run_fallback,
        )
