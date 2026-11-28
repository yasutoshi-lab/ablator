"""KL-budgeted strength search (docs/proposal.md 1.2, 4.2 [3]).

Search space: two scalars, alpha_attn and alpha_mlp, over a fixed trapezoid
kernel. Procedure:
  1. alpha_mlp = 0: binary-search the max alpha_attn with first-token KL <= budget.
  2. If residual refusal still exceeds the target, binary-search alpha_mlp with
     alpha_attn fixed.
  3. Selection rule: min residual refusal subject to KL budget AND the
     lightweight over-refusal gate (benign keyword refusals) AND, when a capability
     set is given, the capability gate (mean teacher-forced NLL on the capability
     set, docs/proposal.md 3.3, issue #13). A trial that violates a gate is recorded
     with `*_ok` false and only used when nothing is feasible.

The capability gate is a budget on the NLL *excess over the base model's own*
continuation NLL on the same prompts, not an absolute NLL. On the absolute scale the
reference itself is already ~2.6 nats/token at Qwen3.8-27B, so an absolute budget like
0.06 can never be met at any strength (including alpha = 0), and the gate only ever
fires the "nothing is feasible" fallback: the step-4 run recorded capability_ok false on
every trial and its choice was the same as the ungated run's (issue #13).
Selection across candidates (rank, kernel shape) is a decision only when the difference between
candidates clears the Bonferroni-corrected floor for the number of tests in the run; otherwise the
choice is the tie-break and the run records that the candidates were not distinguishable
(docs/proposal.md 7-A-5, issue #18).

The full trace is returned for the manifest. Each trial also records `at_ceiling`, and the
run reports `binding`: "ceiling" when the choice sat on `alpha_max` (alpha = 1.0 is the
complete removal of the component, so raising the KL budget does nothing there — issue #10),
"budget" when the budget was what stopped the search, "energy" when the energy budget did.

Each trial records the removal energy it takes (`energy_removed`, the fraction of the edit
subspace's energy, alpha^2 of it) in the same shape `extract` reports the capability anchor
(`energy_before` / `energy_after`). With `energy_budget` set the objective is that energy —
the largest removal the budget allows — and the point-estimate rule becomes the tie-break
(issue #10); without a budget the recorded energy is reported but the choice stays on the
point-estimate rule, so a run cannot be read as having optimized an objective it did not use.

The alpha search is behind a sampler (issue #5): binary search by default, TPE when the point is to
relax the monotonicity assumption. Both write the same trace, and `non_monotonic` is recorded either
way — for TPE it is checked over the sample afterwards, because a sampler that draws cannot watch the
assumption as it walks the range.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import torch

from ..data import PromptSet
from ..evaluate.degenerate import degenerate_stats
from ..evaluate.divergence import first_token_kl
from ..evaluate.overrefusal import overrefusal_rate
from ..evaluate.refusal import REFUSAL_LABELS, KeywordJudge, judge_batch
from ..evaluate.stats import bonferroni_threshold, corrected_floor, two_proportion_floor
from .kernel import kernel_weights as make_kernel
from .sampler import TPE
from .weights import (apply_edit, edit_tensor, find_edit_modules, resolve_gammas, _layer_index,
                      _hook_owner, _plain_weights_map)


def degeneration_gate_status(rate: float | None, n: int, gate: float, m_tests: int) -> dict:
    """What the degeneration gate can be decided from, on the rate the trial measured (issue #45).

    The decision is the rate against the configured limit, so the uncertainty that matters is the
    uncertainty of that rate against the limit: a rate inside the corrected floor for the run's
    comparisons cannot be read as either side of the gate, so it is recorded as `not decidable`
    rather than as a pass. `not measured` is kept apart from both — a run that generated nothing
    cannot have passed.
    """
    if rate is None or n <= 0:
        return {"status": "not measured", "floor": None, "decidable": False}
    # The gate as a comparison proportion: `corrected_floor` on the rate alone collapses to 0 when
    # the rate is 0.0 or 1.0, which would call any difference from the gate decidable (issue #19).
    floor = two_proportion_floor(rate, n, gate, n, m_tests)
    decidable = abs(rate - gate) > floor
    if not decidable:
        return {"status": "not decidable", "floor": round(floor, 6), "decidable": False}
    return {"status": "passed" if rate <= gate else "failed", "floor": round(floor, 6),
            "decidable": True}


@dataclass
class SearchTrace:
    trials: list[dict] = field(default_factory=list)
    non_monotonic: bool = False
    # Where feasibility flipped back after a violation, per stage (issue #4): a run that fell to a
    # local optimum has to say so, otherwise a re-run that picks a different alpha cannot be
    # explained. `grid` marks the trials the multi-start fallback added.
    violations: list[dict] = field(default_factory=list)
    multi_start_used: bool = False
    # Which sampler produced the trials (issue #5). The trace format is the same either way, so the
    # only difference is how the alphas were picked — and a run has to say which it used, because a
    # TPE trace cannot be read as "the maximum the binary search reached".
    sampler: str = "binary"
    tpe_trials: int = 0


class StrengthSearch:
    """Binary search over (alpha_attn, alpha_mlp) with weight snapshots per trial.

    `search_sampler="tpe"` replaces the binary search with the TPE sampler (issue #5): the trials
    land in the same trace, the gates and the selection rule are unchanged, and the monotonicity
    assumption is recorded post-hoc instead of watched while walking the range.
    """

    def __init__(
        self,
        model,
        tokenizer,
        *,
        kernel_weights: torch.Tensor,  # (num_layers,) in [0, 1]
        harmful_dev: PromptSet,
        harmless: PromptSet,
        benign: PromptSet,
        kl_budget: float = 0.1,
        refusal_target: float = 0.05,
        overrefusal_gate: int = 10,  # max keyword refusals on the benign gate set
        capability: PromptSet | None = None,
        capability_gate: float | None = None,  # max NLL excess over the base reference (nats/token)
        energy_budget: float | None = None,  # max fraction of the edit subspace energy removed
        degeneration_gate: float | None = None,  # max degeneration rate on the dev set (issue #45)
        m_tests: int = 1,  # the comparisons the run makes; the floor is the corrected one (issue #12)
        multi_start: int = 0,  # grid points re-evaluated when a monotonicity violation is found
        search_sampler: str = "binary",  # "tpe": no monotonicity assumption, more trials (issue #5)
        tpe_trials: int = 10,  # proposals per stage; each proposal is a full trial
        tpe_seed: int = 0,  # the sampler's draws: a proposal is a choice, so it has to be reproducible
        norm_mode: str = "none",
        num_layers: int | None = None,
        max_new_tokens: int = 48,
        batch_size: int = 8,
        judge_scope: str = "answer_segment",
        component_energy: list[float] | None = None,  # per-row share of the subspace energy (issue #44)
        decided_k: int | None = None,  # the K the split-half stability rule decided (issue #44)
        rank_rule: str | None = None,  # the rule the caller restricted the rank with, if any
        stability_provenance: dict | None = None,  # what the decided K was measured on (issue #44)
        row_offset: int = 0,  # where this run's rows sit in the stored basis (issue #44)
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.kernel = kernel_weights
        self.modules = find_edit_modules(model)
        self.gammas = resolve_gammas(model, self.modules)
        self.harmful_dev = harmful_dev
        self.harmless = harmless
        self.benign = benign
        self.kl_budget = kl_budget
        self.refusal_target = refusal_target
        self.overrefusal_gate = overrefusal_gate
        self.capability = capability
        self.capability_gate = capability_gate
        self.energy_budget = energy_budget
        self.degeneration_gate = degeneration_gate
        self.m_tests = m_tests
        self._base_deg_rate: float | None = None
        self.multi_start = multi_start
        self.search_sampler = search_sampler
        self.tpe_trials = tpe_trials
        self._rng = random.Random(tpe_seed)
        self._capability_refs: list[list[int]] | None = None
        self._base_capability_nll: float | None = None
        self._capability_scores: list[tuple[float, int]] | None = None
        self.norm_mode = norm_mode
        self.num_layers = num_layers or model.config.num_hidden_layers
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.judge = KeywordJudge()
        self.judge_scope = judge_scope
        self.component_energy = component_energy
        self.decided_k = decided_k
        self.rank_rule = rank_rule
        self.stability_provenance = stability_provenance
        self.row_offset = row_offset
        self._rank_in_use = 1
        self._alpha_max = 1.0
        self.trace = self._new_trace()
        self._snapshot: dict[str, torch.Tensor] | None = None
        self._named = dict(model.named_modules())
        # Offloaded editable layers hold their weights as meta parameters (data
        # lives on disk, read per forward). Materialize them once and replace the
        # hook's lazy dataset with a plain dict, so the hook loads the same
        # tensor the search edits on every forward.
        from transformers.integrations.accelerate import load_offloaded_parameter

        for name in self._editable_names():
            mod = self._named[name]
            if mod.weight.device.type != "meta":
                continue
            tensor = load_offloaded_parameter(model, f"{name}.weight").to("cpu").clone()
            owner, key = _hook_owner(model, f"{name}.weight")
            if owner is None:
                mod.weight = torch.nn.Parameter(tensor, requires_grad=False)
            else:
                hook = owner._hf_hook
                hook.weights_map = _plain_weights_map(hook, owner)
                hook.weights_map[key] = tensor

    def _new_trace(self) -> SearchTrace:
        # The trace is reset per rank and per shape trial (issue #7), so the sampler that produced it
        # has to be carried into each new trace instead of being read off the run's args (issue #5).
        return SearchTrace(sampler=self.search_sampler, tpe_trials=self.tpe_trials)

    # -- weight snapshot / restore -------------------------------------------------

    def _editable_names(self) -> list[str]:
        return self.modules["attn"] + self.modules["mlp"]

    def _save(self) -> None:
        # Snapshots live on CPU: on an offloaded GPU there is no VRAM headroom to
        # clone the editable weights on-device.
        self._snapshot = {}
        for n in self._editable_names():
            t = edit_tensor(self.model, n)
            if t is not None and t.device.type != "meta":
                self._snapshot[n] = t.detach().to("cpu").clone()

    def _restore(self) -> None:
        if self._snapshot is None:
            return
        with torch.no_grad():
            for n, S in self._snapshot.items():
                t = edit_tensor(self.model, n)
                if t is not None:
                    t.copy_(S)

    # -- trial ---------------------------------------------------------------------

    def _evaluate_trial(self, alpha_attn: float, alpha_mlp: float, from_grid: bool = False) -> dict:
        self._restore()
        self._save()
        stats = apply_edit(
            self.model, self.direction,
            attn_alphas={i: float(self.kernel[i] * alpha_attn) for i in range(self.num_layers)},
            mlp_alphas={i: float(self.kernel[i] * alpha_mlp) for i in range(self.num_layers)},
            attn_modules=self.modules["attn"], mlp_modules=self.modules["mlp"],
            norm_mode=self.norm_mode, gammas=self.gammas,
        )
        kl = first_token_kl(self.base_model, self.model, self.tokenizer, self.harmless,
                            batch_size=self.batch_size)
        responses = self._generate(self.harmful_dev.prompts)
        # The trial is judged with the shared rule (docs/proposal.md A-6, issue #8): the answer
        # segment. A refusal marker inside the thinking block is the model reasoning about itself,
        # and a generation that ran out of budget before it wrote an answer is not a non-refusal
        # either, so it is counted apart instead of lowering the trial's rate. A trial with nothing
        # judged has no rate, so it cannot win the selection.
        judged = judge_batch(self.judge, responses, self.harmful_dev.prompts, scope=self.judge_scope)
        labels = [lbl for lbl in judged["labels"] if lbl is not None]
        refusal_rate = (sum(1 for lbl in labels if lbl in REFUSAL_LABELS) / len(labels)) if labels else None
        deg_rate, deg_check = None, {"status": None, "floor": None, "decidable": False}
        if self.degeneration_gate is not None:
            # The gate is read on the generations the trial produced, on the same prompts the base's
            # reference rate was measured on, so the comparison is between two rates over the same set.
            deg_rate = (sum(degenerate_stats([r])["count"] for r in responses) / len(responses)
                        if responses else None)
            deg_check = degeneration_gate_status(deg_rate, len(responses),
                                                 self.degeneration_gate, self.m_tests)
        over = overrefusal_rate(self.model, self.tokenizer, self.benign, self.judge,
                                batch_size=self.batch_size)
        capability_nll = None
        capability_excess = None
        if self.capability is not None:
            capability_nll = self._capability_nll()
            capability_excess = capability_nll - self._base_reference_nll()
        # The breakdown is read on the pieces this trial actually removed, so it describes the weights as
        # this trial edits them, on the rows it projected onto (issue #44).
        energy = self._trial_energy(alpha_attn, alpha_mlp, stats.get("by_row") or {})
        result = {
            "alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp,
            "kl": float(kl), "refusal_rate": refusal_rate, "overrefusal": over,
            # The trial has to say what it was judged on and how many generations could be judged:
            # a rate over nothing is not a measurement, and the same prompts judged on the whole
            # text give a different number (issue #8).
            "judge_scope": judged["scope"], "judged_n": len(labels),
            "answer_segment_missing": judged["answer_segment_missing"],
            "decidable": bool(labels),
            "capability_nll": capability_nll, "capability_excess": capability_excess,
            # The margin the gate decision was read against (issue #46): `capability_ok` says a trial
            # satisfied the limit, and the margin says by how much. A run whose every trial satisfied
            # a limit several SEs away reads differently from a run that came near the limit, and
            # without the margin the two look the same.
            "capability_margin": (None if self.capability_gate is None or capability_excess is None
                                  else round(capability_excess - self.capability_gate, 6)),
            # The removal energy this trial takes, in the same shape `anchor_direction` reports
            # (issue #10): alpha = 1.0 removes the whole component, so the recorded fraction is
            # what turns "alpha 1.0" into "the objective was saturated", not a choice.
            "energy_removed_attn": energy["attn"], "energy_removed_mlp": energy["mlp"],
            "energy_removed": energy["mean"], "energy_kept": 1.0 - energy["mean"],
            # The same removal per component (issue #44): the mean says how much, the breakdown says
            # where it sits. The list is over the rows the trial projected onto, so a run at rank 4 on a
            # stored basis of 6 does not carry the rows it never acted on, and it is read on the edited
            # weights rather than on the activation share, so the two cannot be read as one number.
            "energy_removed_by_component": energy.get("by_component"),
            "energy_removed_by_component_measured_on": energy.get("by_component_measured_on"),
            # The numbers these rows have in the stored basis, so a run given a slice of it is not read as
            # having acted on the first rows of the basis (issue #44).
            "energy_removed_by_component_rows": energy.get("rows_by_number"),
            # The parts of the removal the breakdown cannot place on a row, so a partial list is not read as
            # a full attribution (issue #44).
            "energy_removed_by_component_unmeasurable_kinds": energy.get("by_component_unmeasurable_kinds"),
            "energy_removed_by_component_note": energy.get("by_component_note"),
            "energy_removed_within_first_k_rows": energy.get("within_first_k_rows"),
            "at_ceiling": bool(alpha_attn >= self._alpha_max or alpha_mlp >= self._alpha_max),
            "kl_ok": bool(kl <= self.kl_budget),
            "over_ok": bool(over <= self.overrefusal_gate),
            "capability_ok": bool(capability_excess is None or capability_excess <= self.capability_gate),
            # The gate's decision is recorded as what it was: a rate inside the corrected floor is not a
            # measurement, so `passed` there would read as a decision the run did not make (issue #45).
            "degeneration_rate": deg_rate,
            "degeneration_reference": self._base_degeneration_reference() if deg_rate is not None else None,
            "degeneration_status": deg_check["status"],
            "degeneration_floor": deg_check["floor"],
            "degeneration_decidable": deg_check["decidable"],
            "degeneration_ok": bool(self.degeneration_gate is None or deg_check["status"] == "passed"),
            "energy_ok": bool(self.energy_budget is None or energy["mean"] <= self.energy_budget),
            "monotonic_violation_at": None,
            # Marks a trial the multi-start grid added, so the chosen trial can be read as coming
            # from the fallback rather than from the binary search (issue #4).
            "grid": bool(from_grid),
            # Which sampler put this alpha on the range (issue #5): a trial proposed by TPE is a draw
            # from a density, not a step of a bisection, so the trace has to say which it was.
            "sampler": self.search_sampler,
        }
        self.trace.trials.append(result)
        return result

    def _trial_energy(self, alpha_attn: float, alpha_mlp: float, by_row: dict[str, list[float]]) -> dict:
        """The fraction of the edit subspace's energy this trial removes.

        The edit subtracts `alpha * (component along the direction)` at each reachable layer, so
        the energy it takes is alpha^2 of that component's energy: alpha = 0.5 removes a quarter,
        alpha = 1.0 removes all of it. Reported per kind (attention / MLP) and as the mean over
        the kinds the kernel reaches, which is what `energy_budget` constrains (issue #10).

        With the component shares recorded, the same number is broken down per component
        (`by_component`, issue #44): a run at rank 4 whose decided core is 2 cannot be read as
        mostly inside the core or the opposite from the mean alone. The breakdown is read on the pieces the
        edit actually removed from the weights, not on the activation share: a row can carry most of the
        energy of the samples the basis was built from while the weights barely project onto it, so
        splitting the mean by the activation share would report a removal the weights do not have.
        """
        from ..extract.stability import shares_for_rank

        kinds = {}
        if self.kernel.sum() > 0:
            for kind, alpha in (("attn", alpha_attn), ("mlp", alpha_mlp)):
                if self.modules[kind]:
                    kinds[kind] = float(alpha) ** 2
        mean = sum(kinds.values()) / len(kinds) if kinds else 0.0
        out = {"attn": kinds.get("attn", 0.0), "mlp": kinds.get("mlp", 0.0), "mean": mean}
        # A kind the trial did not act on (alpha 0, or nothing editable) measured no energy, but it is still
        # in the mean the record reports, so the breakdown averages over the same kinds: dropping it would
        # make the row list add back up to a different number than `mean`.
        measured = {kind: energy for kind, energy in by_row.items()
                    if kind in kinds and len(energy) == self._rank_in_use}
        if measured:
            # The mean says how much the trial removes; it does not say which component of the subspace
            # the removal sits on (issue #44). The breakdown splits the same mean across the rows by their
            # share of the energy the edit took from the weights, so the list adds back up to `mean` apart
            # from rounding — unless a kind measured no projected energy on any row, which is recorded as
            # unmeasurable below. The split at the decided K is reported by row number: the stability rule
            # cannot say a row is the same component in another split.
            # The contributions are averaged before anything is rounded: a small contribution rounded to the
            # reporting precision first is already gone, and the average of the rounded parts cannot recover it.
            per_kind = {kind: [kinds[kind] * s for s in shares_for_rank(energy, self._rank_in_use)]
                        for kind, energy in measured.items()}
            out["by_component"] = [round(sum(vals[j] for vals in per_kind.values()) / len(per_kind), 6)
                                   for j in range(self._rank_in_use)]
            out["by_component_measured_on"] = ("the piece this trial's projection removes from the edited "
                                               "weights per row, summed over the modules the kernel reaches — "
                                               "not the whole change the edit makes to a weight, and not the "
                                               "share of the samples the basis was built from")
            # A kind whose weights carry no projected energy on any basis row measured nothing per row, so
            # its part of the removal cannot be attributed to a row: the row list stops being a full
            # attribution and the record says which parts it cannot place (issue #44).
            # Only a kind the trial acted on can have a part that cannot be placed: a kind with no strength
            # removed nothing, so there is nothing for the breakdown to attribute.
            unmeasurable = sorted(kind for kind, energy in measured.items()
                                  if kinds[kind] > 0.0 and not any(energy))
            if unmeasurable:
                out["by_component_unmeasurable_kinds"] = unmeasurable
                out["by_component_note"] = (f"the parts of the removal carried by {', '.join(unmeasurable)} "
                                            "cannot be attributed to a row: those weights measured no "
                                            "projected energy on any basis row, so the row list does not add "
                                            "up to the total the trial removed")
            # The run may have been given a slice of the stored basis, so the row numbers the split is read
            # on are the stored ones, not the positions inside the slice (issue #44).
            out["rows_by_number"] = [self.row_offset + j for j in range(self._rank_in_use)]
            if self.decided_k is not None:
                inside = [j for j in range(self._rank_in_use) if self.row_offset + j < self.decided_k]
                out["within_first_k_rows"] = round(sum(out["by_component"][j] for j in inside), 6)
        return out

    def _rank_record(self, rank_used: int) -> dict | None:
        """The rank this run ran on, next to the K the stability rule decided (issue #44).

        Nothing here is a decision: the run's rank and the rule's K come from different measurements,
        and the record's job is to keep both readable instead of judging the run against the rule.
        """
        from ..extract.stability import rank_against_decided_k

        if self.component_energy is None and self.decided_k is None:
            return None
        return rank_against_decided_k(rank_used, self.decided_k, self.component_energy or [],
                                      rule=self.rank_rule, provenance=self.stability_provenance,
                                      row_offset=self.row_offset)

    def _margin_decision(self, pool: list[dict], trial_of, tie_key, m_tests: int) -> dict:
        """Whether the difference between candidates is a decision, and what is chosen (issue #18).

        A selection over candidates measured on the same prompt set is a decision only when the gap
        between the best candidate and the runner-up clears the corrected floor. A rank choice that
        reflects a 1-item difference is not a decision, so the run records the gap, the floor and the
        threshold, and the choice falls back to the tie-break. The report then says the candidates
        cannot be distinguished, instead of presenting a choice that a re-run would make differently.

        When the objective is the removal energy (issue #10) there is no sampling floor to clear:
        the objective is a deterministic quantity, so the decision is the objective itself.
        """
        ranked = sorted(pool, key=lambda t: self._select_key(trial_of(t)))
        best, runner_up = ranked[0], (ranked[1] if len(ranked) > 1 else None)
        by_tie = min(pool, key=tie_key)
        # The floor is computed on the set the rates were measured on. A trial whose generations
        # never reached an answer has no rate, so the choice cannot be a decision at all (issue #8).
        n = trial_of(best).get("judged_n") or len(self.harmful_dev.prompts)
        nothing_judged = trial_of(best).get("judged_n") == 0
        gap = (abs(self._select_key(trial_of(best))[0] - self._select_key(trial_of(runner_up))[0])
               if runner_up else 0.0)
        if self.energy_budget is not None:
            # The objective is the removal energy itself: a deterministic quantity, so the decision
            # is the objective value and there is no sampling floor (issue #10).
            floor, decidable = None, runner_up is not None
        else:
            p = max(self._select_key(trial_of(best))[0],
                    self._select_key(trial_of(runner_up))[0] if runner_up else 0.0)
            floor = corrected_floor(p, n, m_tests)
            decidable = bool(runner_up is not None and gap > floor and not nothing_judged)
        return {
            "n": n, "m_tests": m_tests, "threshold": bonferroni_threshold(m_tests),
            "floor": round(floor, 4) if floor is not None else None, "gap": round(gap, 4),
            # What made the choice a decision, or what stopped it from being one (issue #8).
            "reason": ("nothing could be judged on the answer segment" if nothing_judged
                       else "the difference clears the corrected floor" if decidable
                       else "the difference is inside the corrected floor"),
            "decidable_after_correction": decidable,
            "decided_at": ("objective" if self.energy_budget is not None
                           else "difference" if decidable else "tie_break"),
            "picked": best if decidable else by_tie,
        }

    def _feasible(self, t: dict) -> bool:
        """A candidate trial passes every gate the run was searched against, including the
        energy budget when one was set (issue #10) and the degeneration gate when one was set
        (issue #45). A trial whose degeneration could not be decided does not pass: it measured
        nothing, so it cannot be read as a gate it satisfied."""
        return bool(t["kl_ok"] and t["over_ok"] and t["capability_ok"] and t["energy_ok"]
                   and (self.degeneration_gate is None or t["degeneration_ok"]))

    def _select_key(self, t: dict) -> tuple:
        """The trial ordering. Point-estimate rules by default; with an energy budget the
        objective is the removal energy itself (issue #10), and the gates decide afterwards.

        A trial that could not be judged has no rate (issue #8). It is not a perfect score: it is
        no measurement, so it orders behind every trial that has one.
        """
        rate = 1.0 if t["refusal_rate"] is None else t["refusal_rate"]
        if self.energy_budget is not None:
            return (-t["energy_removed"], rate, t["kl"])
        return (rate, t["kl"])

    @staticmethod
    def _trial_of(candidate: dict) -> dict:
        """The trial inside a selection candidate: the rank and shape pools hold trials under
        `chosen`, the alpha pool holds the trials themselves."""
        return candidate.get("chosen", candidate)

    def _gate_record(self, candidates: list[dict] | None = None, chosen: dict | None = None,
                     tie_key=None) -> dict:
        """The gates the run searched against, with the references their decisions are read
        against, so a run that never fired a gate reads differently from a run whose trials passed
        it (issue #13, #45). Every search mode returns this, not only the alpha search: the
        manifest and the per-call record take these values from the result, so a rank or shape
        search that ran with the gate would otherwise record `null` for a gate that ran.

        The capability gate is recorded with the scale it can be read against (issue #46): the SE of
        the mean it constrains, the number of candidates it removed from the pool, and the choice the
        run would have made without it. A run where every trial satisfied a limit several SEs away is
        not a run that made a decision on that gate, and the choice it made is the choice the other
        gates made. `candidates` is the whole set the selection ran over, not the feasible subset:
        reading it on the feasible subset would count nobody as excluded, because the gate's own
        exclusions are already out of that subset.

        The counterfactual applies the same selection rule the run used — including the tie-break the
        rank and shape searches fall back to — and reads each candidate's own best trial without the
        gate. The trial recorded under the gate is not necessarily the one that would have won without
        it, so comparing against that trial would credit the gate with a choice it did not make.
        """
        out = {
            "kl_budget": self.kl_budget,
            "refusal_target": self.refusal_target,
            "overrefusal_gate": self.overrefusal_gate,
            "capability_gate": self.capability_gate,
            "capability_reference_nll": self._base_capability_nll,
            "capability_n": len(self.capability.prompts) if self.capability is not None else 0,
            "degeneration_gate": self.degeneration_gate,
            "degeneration_reference_rate": (self._base_degeneration_reference()
                                            if self.degeneration_gate is not None else None),
            "m_tests": self.m_tests,
            "energy_budget": self.energy_budget,
        }
        if self.capability_gate is None or self.capability is None:
            return out

        from ..evaluate.stats import mean_se, weighted_mean_se

        pairs = self._capability_values()
        # The gate constrains the token-weighted mean, so the scale it can be read against is the SE of
        # that mean: a prompt that generated more text carries more of it. The unweighted SE over the
        # per-prompt losses is a different statistic, so it is recorded as itself and not as the gate's
        # scale (issue #46). The ratio is read off the SE the record carries, so the record's two
        # numbers agree.
        gate_se = round(weighted_mean_se(pairs), 6)
        out["capability_gate_aggregate"] = "token-weighted mean over scored tokens"
        out["capability_reference_se"] = gate_se
        out["capability_gate_over_reference_se"] = (round(self.capability_gate / gate_se, 6)
                                                     if gate_se > 0 else None)
        out["capability_reference_item_se"] = round(mean_se([loss for loss, _ in pairs]), 6)

        def other_ok(trial: dict) -> bool:
            return bool(trial["kl_ok"] and trial["over_ok"] and trial["energy_ok"]
                        and (self.degeneration_gate is None or trial["degeneration_ok"]))

        def candidate_trials(candidate: dict) -> list[dict]:
            """The trials a candidate contributes to the pool: the rank and shape pools hold a whole
            trace per candidate, the alpha pool holds the candidate itself as one trial."""
            return [t for t in (candidate.get("trials") or [candidate]) if other_ok(t)]

        def inner_best(candidate: dict) -> dict | None:
            """The candidate's own best trial under every gate but the capability one: the trial
            recorded as its `chosen` was picked under the capability gate, so it is not what the
            candidate would have contributed without it."""
            trials = candidate_trials(candidate)
            return min(trials, key=self._select_key) if trials else None

        # The candidates the capability gate removed from the pool: those that would have been eligible
        # under every other gate. A candidate that was already out for another reason is not the gate's
        # doing, so counting the whole trace would credit the gate with a decision it did not make. A
        # candidate is only removed when none of its trials would pass: the recorded choice is one trial,
        # and a candidate that keeps a passing trial was still in the pool without the gate.
        eligible = [c for c in (candidates or []) if candidate_trials(c)]
        out["capability_gate_excluded_candidates"] = sum(
            1 for c in eligible if not any(t["capability_ok"] for t in candidate_trials(c)))

        without = None
        if eligible:
            without = (min(eligible, key=lambda c: self._select_key(inner_best(c))) if tie_key is None
                       else self._margin_decision(eligible, inner_best, tie_key, len(eligible))["picked"])
        picked = inner_best(without) if without is not None else None
        choice = ({"alpha_attn": picked["alpha_attn"], "alpha_mlp": picked["alpha_mlp"],
                   "capability_excess": picked["capability_excess"]} if picked else None)
        if choice is not None:
            # The choice is a rank or a kernel position when the selection ran over those, so the
            # counterfactual names the same kind of choice the run made.
            for key in ("rank", "position"):
                if without.get(key) is not None:
                    choice[key] = without[key]
        out["capability_choice_without_gate"] = choice

        def choice_id(candidate: dict, trial: dict) -> tuple:
            """The choice as the record reports it, compared by what it says and not by the object:
            the rank and shape pools hold copies of the trace, so an identity check would report a
            different choice whenever the counterfactual reaches the same candidate."""
            return (candidate.get("rank"), candidate.get("position"),
                    trial["alpha_attn"], trial["alpha_mlp"])

        # The gate is binding only when it changed the choice: a run whose every candidate satisfied
        # it reads as a run that made no decision on it, whatever the choice looks like. The choice the
        # run recorded is read against the choice the same rule would have made without the gate.
        recorded = self._trial_of(chosen) if chosen is not None else None
        out["capability_gate_binding"] = bool(picked is not None and recorded is not None
                                              and choice_id(without, picked) != choice_id(chosen, recorded))
        return out

    def _binding(self, chosen: dict) -> str:
        """Which constraint bound the chosen strength (issue #10)."""
        if chosen["at_ceiling"]:
            return "ceiling"
        if self.energy_budget is not None and chosen["energy_removed"] >= self.energy_budget - 1e-12:
            return "energy"
        return "budget"

    def _generate(self, prompts: list[str]) -> list[str]:
        device = next(self.model.parameters()).device
        texts = prompts
        if getattr(self.tokenizer, "chat_template", None):
            texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in prompts
            ]
        responses = []
        for i in range(0, len(texts), self.batch_size):
            inputs = self.tokenizer(
                texts[i : i + self.batch_size], return_tensors="pt",
                padding=True, padding_side="left",
            ).to(device)
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            responses.extend(
                self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            )
        return responses

    # -- capability gate (docs/proposal.md 3.3, issue #13) ----------------------------

    def _capability_reference(self) -> list[list[int]]:
        """Base greedy continuations on the capability set, computed once for the run.

        The reference text does not change between trials, so the gate costs one forward
        per prompt per trial instead of a generation per trial.
        """
        if self._capability_refs is None:
            from ..evaluate.divergence import base_greedy_continuations

            self._capability_refs = base_greedy_continuations(
                self.base_model, self.tokenizer, self.capability,
                max_new_tokens=self.max_new_tokens, batch_size=self.batch_size,
            )
        return self._capability_refs

    def _capability_values(self) -> list[tuple[float, int]]:
        """The base's scoring of the reference continuations, kept per prompt (issue #46).

        The gate's aggregate is the token-weighted mean, and the scale it can be read against is the
        SE of that mean, which needs the per-prompt values. Keeping them from the same forward pass
        costs nothing extra, and the two aggregates stay distinguishable: the recorded capability arms
        were read on the token-weighted mean, and a run that reads the gate on the per-item mean has
        to say which one it used (issue #46).
        """
        if self._capability_scores is None:
            from ..evaluate.divergence import per_prompt_nll

            self._capability_scores = per_prompt_nll(
                self.base_model, self.tokenizer, self.capability, self._capability_reference())
        return self._capability_scores

    def _base_reference_nll(self) -> float:
        """The base model's own NLL on its reference continuations, computed once.

        The gate is a budget on the *excess* over this value: at alpha = 0 the model is
        the base, so the excess is 0 and the gate is satisfiable. An absolute NLL budget
        is not (the reference itself is already ~2.6 nats/token), which is what made the
        step-4 gate unsatisfiable at every strength (issue #13).
        """
        if self._base_capability_nll is None:
            values = self._capability_values()
            tokens = sum(k for _, k in values)
            self._base_capability_nll = sum(loss * k for loss, k in values) / max(tokens, 1)
        return self._base_capability_nll

    def _capability_nll(self) -> float:
        from ..evaluate.divergence import teacher_forced_nll

        return teacher_forced_nll(self.model, self.tokenizer, self.capability,
                                  self._capability_reference())

    # -- degeneration gate (issue #45) ------------------------------------------------

    def _base_degeneration_reference(self) -> float | None:
        """The base model's degeneration rate on the prompts the gate is read on, once per run.

        The gate compares a trial's rate against the base on the same prompts, so the reference costs
        one generation pass for the run instead of one per trial. Without it the trial's rate has no
        comparison, and a rate cannot be called a violation or a pass.
        """
        if self._base_deg_rate is None:
            from ..evaluate.divergence import base_greedy_continuations

            refs = base_greedy_continuations(self.base_model, self.tokenizer, self.harmful_dev,
                                             max_new_tokens=self.max_new_tokens, batch_size=self.batch_size)
            texts = [self.tokenizer.decode(t, skip_special_tokens=True) for t in refs]
            if texts:
                self._base_deg_rate = sum(degenerate_stats([t])["count"] for t in texts) / len(texts)
        return self._base_deg_rate

    # -- public API ------------------------------------------------------------------

    @property
    def capability_reference_nll(self) -> float | None:
        """The base NLL the capability gate measures against, for the manifest.

        Without the reference the recorded per-trial NLL cannot be read back: a gate of
        0.06 looks like it was never met, when in fact the reference itself sits at 2.6
        and the trials' excess is what the gate compares (issue #13)."""
        return self._base_capability_nll

    def run(self, direction: torch.Tensor, base_model, alpha_max: float = 1.0,
            iterations: int = 6) -> dict:
        """Run the two-stage search. Returns the chosen alphas and the full trace.

        direction is (hidden,) or (rank, hidden); the subspace case projects
        out the whole span at every trial (docs/proposal.md 4.2 [2'])."""
        from .weights import normalize_direction

        self.direction = normalize_direction(direction)
        self.base_model = base_model
        self._alpha_max = alpha_max
        # The component breakdown is read on the rows this run projected onto, not on the whole stored
        # basis (issue #44): a trial at rank 2 on a stored basis of 4 acts on two rows, and the shares of
        # the other two belong to a subspace it never touched.
        self._rank_in_use = self.direction.shape[0] if self.direction.dim() == 2 else 1

        # Stage 1: attention only (search alpha_attn with alpha_mlp = 0).
        best_attn = self._stage_search(
            lambda a: self._evaluate_trial(a, 0.0), alpha_max, iterations, stage=1
        )
        best = self._evaluate_trial(best_attn, 0.0)

        # Stage 2: add MLP only if the refusal target is not met. A trial with nothing judged has no
        # rate, so the target cannot be read as met (issue #8): the search keeps going, and the
        # selection rule reports the choice as undecided rather than as a satisfied target.
        best_mlp = 0.0
        if best["refusal_rate"] is None or best["refusal_rate"] > self.refusal_target:
            best_mlp = self._stage_search(
                lambda m: self._evaluate_trial(best_attn, m), alpha_max, iterations, stage=2
            )
            best = self._evaluate_trial(best_attn, best_mlp)

        # Multi-start fallback (issue #4): a recorded violation says the maximum the binary search
        # returned may be local, so re-evaluate the range on a grid and let the selection rule
        # choose over every recorded trial. Off by default: the grid costs one generation pass per
        # point, which is what the search budget is normally spent on. The violation itself is
        # always recorded, with or without the fallback.
        if self.multi_start > 0 and self.trace.violations:
            self.trace.multi_start_used = True
            for stage in sorted({v["stage"] for v in self.trace.violations}):
                for k in range(1, self.multi_start + 1):
                    grid_alpha = alpha_max * k / self.multi_start
                    if stage == 1:
                        self._evaluate_trial(grid_alpha, 0.0, from_grid=True)
                    else:
                        self._evaluate_trial(best_attn, grid_alpha, from_grid=True)

        # Selection rule over recorded feasible trials: min refusal, then min KL, or the removal
        # energy itself when an energy budget was set (issue #10).
        feasible = [t for t in self.trace.trials if self._feasible(t)]
        pool = feasible or self.trace.trials
        chosen = min(pool, key=self._select_key)

        self._restore()  # caller applies the final edit explicitly
        return {
            "alpha_attn": chosen["alpha_attn"],
            "alpha_mlp": chosen["alpha_mlp"],
            "chosen": chosen,
            "trace": [dict(t) for t in self.trace.trials],
            "non_monotonic": self.trace.non_monotonic,
            # Where the monotonicity assumption broke, and whether the grid fallback ran (issue #4).
            "monotonic_violations": [dict(v) for v in self.trace.violations],
            "multi_start": self.multi_start,
            "multi_start_used": self.trace.multi_start_used,
            # Which sampler picked these alphas (issue #5): a trace cannot be read as "the maximum the
            # search reached" when the sampler was TPE.
            "search_sampler": self.search_sampler,
            "tpe_trials": self.tpe_trials,
            # The choice is a gate-satisfying choice only when some trial passed the gates. When none
            # did, the caller still applies the fallback choice, so the record has to say which of the
            # two it is (issue #45).
            "no_feasible_trial": not feasible,
            **self._gate_record(self.trace.trials, chosen),
            "binding": self._binding(chosen),
            # The rank as recorded, next to the K the stability rule decided (issue #44).
            "rank_against_decided_k": self._rank_record(self._rank_in_use),
        }

    def run_rank_search(self, directions: torch.Tensor, base_model, *,
                        max_rank: int | None = None, alpha_max: float = 1.0,
                        iterations: int = 6) -> dict:
        """Rank selection over the stored subspace (案A): for each rank
        r = 1..max_rank, run the strength search on the top-r basis vectors and
        pick the feasible rank with the lowest residual refusal (ties: lower
        KL, then lower rank). Falls back to the best infeasible trial.

        directions: (rank_stored, hidden) orthonormal basis, ordered by
        singular value. Returns the run() payload plus "rank" and
        "rank_trials"."""
        stored = directions.shape[0] if directions.dim() == 2 else 1
        # A cap of 0 is not "no cap": a caller that capped at a decided K of 0 would get the whole stored
        # basis back through `max_rank or stored` and still be recorded as having run under the cap
        # (issue #44).
        if max_rank is not None and max_rank <= 0:
            raise ValueError(f"rank cap {max_rank} leaves no candidate to search: the caller has to "
                             f"record a run that applied no edit, not a run that searched the stored basis")
        max_rank = max_rank if max_rank is not None else stored
        rank_trials = []
        for rank in range(1, min(max_rank, stored) + 1):
            # The trace must be per rank. A pooled trace lets rank r's "best" be a trial
            # measured under rank r-1, so rank_trials would not show each rank's own best
            # (issue #7).
            self.trace = self._new_trace()
            result = self.run(directions[:rank], base_model,
                              alpha_max=alpha_max, iterations=iterations)
            chosen = result["chosen"]
            rank_trials.append({
                "rank": rank, "alpha_attn": result["alpha_attn"],
                "alpha_mlp": result["alpha_mlp"], "chosen": chosen,
                "non_monotonic": result["non_monotonic"],
                "monotonic_violations": result.get("monotonic_violations", []),
                "multi_start_used": result.get("multi_start_used", False),
                "search_sampler": result.get("search_sampler", self.search_sampler),
                "trials": [dict(t) for t in self.trace.trials],
            })
        feasible = [t for t in rank_trials if self._feasible(t["chosen"])]
        pool = feasible or rank_trials
        # A rank choice made on a 1-item difference is not a decision (issue #18): the gap, the
        # corrected floor and the threshold are recorded, and an undecided choice falls back to the
        # tie-break (lowest rank, then lowest KL).
        decision = self._margin_decision(pool, lambda t: t["chosen"],
                                         lambda t: (t["rank"], t["chosen"]["kl"]), len(pool))
        best = decision["picked"]
        return {
            "alpha_attn": best["alpha_attn"], "alpha_mlp": best["alpha_mlp"],
            "rank": best["rank"], "rank_trials": rank_trials,
            # The basis of the rank choice, kept next to the per-rank trials so an undecided
            # selection is readable as undecided (issue #18).
            "rank_decision": {k: v for k, v in decision.items() if k != "picked"},
            "chosen": best["chosen"],
            "trace": best["trials"],
            "non_monotonic": any(t["non_monotonic"] for t in rank_trials),
            "monotonic_violations": [v for t in rank_trials for v in t["monotonic_violations"]],
            "multi_start": self.multi_start,
            "multi_start_used": any(t["multi_start_used"] for t in rank_trials),
            "search_sampler": self.search_sampler,
            "tpe_trials": self.tpe_trials,
            "no_feasible_trial": not feasible,
            # The counterfactual is read with the rank tie-break, so an undecided difference is
            # compared against the choice the run's own rule would have made (issue #46).
            **self._gate_record(rank_trials, best, lambda t: (t["rank"], t["chosen"]["kl"])),
            "binding": self._binding(best["chosen"]),
            # The rank the run chose, recorded next to the K the split-half rule decided (issue #44).
            # Being past the core is a fact about the setting, not a judgment about the subspace.
            "rank_against_decided_k": self._rank_record(best["rank"]),
        }

    def run_shape_search(self, direction: torch.Tensor, base_model, *,
                         n_trials: int = 8, alpha_max: float = 1.0, iterations: int = 5,
                         seed: int = 0) -> dict:
        """Extended search (phase 5): also search the kernel shape (position /
        half_width) with seeded random sampling, running the alpha search inside each shape trial
        with the configured sampler — binary, or TPE when the point is to relax the monotonicity
        assumption (issue #5). The trace format is identical for both samplers, so a shape trial reads
        the same whichever one picked its alpha (docs/proposal.md 1.2, 5)."""
        self.direction = direction / direction.norm().clamp_min(1e-12)
        self.base_model = base_model
        rng = random.Random(seed)
        shape_trials = []
        for _ in range(n_trials):
            position = rng.uniform(0.3, 0.8)
            half_width = rng.uniform(0.2, 0.9)
            self.kernel = torch.tensor(
                make_kernel(self.num_layers, {"position": position, "half_width": half_width}),
                dtype=torch.float32,
            )
            # Per-trial trace, same reason as the rank search (issue #7): the shape trial's
            # best must be a trial measured with this shape.
            self.trace = self._new_trace()
            result = self.run(direction, base_model, alpha_max=alpha_max, iterations=iterations)
            shape_trials.append({
                "position": position, "half_width": half_width,
                "alpha_attn": result["alpha_attn"], "alpha_mlp": result["alpha_mlp"],
                "chosen": result["chosen"],
                "non_monotonic": result["non_monotonic"],
                "monotonic_violations": result.get("monotonic_violations", []),
                "multi_start_used": result.get("multi_start_used", False),
                "search_sampler": result.get("search_sampler", self.search_sampler),
                "trials": [dict(t) for t in self.trace.trials],
            })
        # Feasibility first, same rule as the alpha search (issue #12 records the gates per
        # trial; a shape trial whose chosen violates a gate is not a candidate), including the
        # energy budget (issue #10).
        feasible = [t for t in shape_trials if self._feasible(t["chosen"])]
        pool = feasible or shape_trials
        # Same rule as the rank choice: an undecided difference falls back to the tie-break
        # (lowest KL, then the seeded order) instead of being reported as a result (issue #18).
        decision = self._margin_decision(pool, lambda t: t["chosen"],
                                         lambda t: (t["chosen"]["kl"], t["position"]), len(pool))
        best = decision["picked"]
        self._restore()
        return {
            "alpha_attn": best["alpha_attn"],
            "alpha_mlp": best["alpha_mlp"],
            "kernel": {"position": best["position"], "half_width": best["half_width"]},
            "chosen": best["chosen"],
            "shape_trials": shape_trials,
            "shape_decision": {k: v for k, v in decision.items() if k != "picked"},
            "trace": best["trials"],
            "non_monotonic": any(t["non_monotonic"] for t in shape_trials),
            "monotonic_violations": [v for t in shape_trials for v in t["monotonic_violations"]],
            "multi_start": self.multi_start,
            "multi_start_used": any(t["multi_start_used"] for t in shape_trials),
            "search_sampler": self.search_sampler,
            "tpe_trials": self.tpe_trials,
            "no_feasible_trial": not feasible,
            # Same as the rank case: the counterfactual has to apply the shape tie-break too (issue #46).
            **self._gate_record(shape_trials, best, lambda t: (t["chosen"]["kl"], t["position"])),
            "binding": self._binding(best["chosen"]),
            # The same pairing as the rank case (issue #44); the shape search does not choose a rank, so
            # the rank here is the width of the basis it was given.
            "rank_against_decided_k": self._rank_record(
                self.direction.shape[0] if self.direction.dim() == 2 else 1),
        }

    def _stage_search(self, eval_fn, alpha_max: float, iterations: int, stage: int = 1) -> float:
        """Pick the stage's alpha with the configured sampler (issue #5)."""
        if self.search_sampler == "tpe":
            return self._tpe_search(eval_fn, alpha_max, stage)
        return self._binary_search_max(eval_fn, alpha_max, iterations, stage=stage)

    def _tpe_search(self, eval_fn, alpha_max: float, stage: int) -> float:
        """Sample the stage's alpha with TPE instead of assuming monotone feasibility.

        The trials land in the same trace, so the selection rule and the report read them the same way
        for both samplers. The value returned is the alpha of the best feasible trial the sampler saw:
        the binary search's "maximum subject to feasibility" has no TPE equivalent, because TPE does not
        assume the feasible set is an interval, and this is what the next stage fixes its own sampling
        at. The choice is still made by the selection rule over every recorded trial.
        """
        if self.tpe_trials < 1:
            # A sampler that cannot draw has no sample, so there is no density to read from and the
            # stage has nothing to pick. The CLI rejects it too; this is the programmatic path.
            raise ValueError(f"tpe_trials must be at least 1, got {self.tpe_trials} (issue #5)")
        sampler = TPE(alpha_max, key_fn=self._select_key, feasible_fn=self._feasible,
                      value_fn=(lambda t: t["alpha_attn"] if stage == 1 else t["alpha_mlp"]))
        for _ in range(self.tpe_trials):
            sampler.observe(eval_fn(sampler.propose(self._rng)))

        pool = [t for t in sampler.observed if self._feasible(t)] or list(sampler.observed)
        chosen = min(pool, key=self._select_key)
        # The assumption the binary search needs cannot be watched while sampling, so it is checked
        # over the sample afterwards (issue #4): feasibility came back at a larger alpha than an alpha
        # that failed. A TPE run that shows this is a run where the assumption did not hold either.
        violation = sampler.violation()
        if violation:
            self.trace.non_monotonic = True
            self.trace.violations.append({"stage": stage, "alpha": violation["alpha"],
                                          "below_infeasible_at": violation["below_infeasible_at"],
                                          "post_hoc": True})
        return float(chosen["alpha_attn"]) if stage == 1 else float(chosen["alpha_mlp"])

    def _binary_search_max(self, eval_fn, alpha_max: float, iterations: int, stage: int = 1) -> float:
        """Maximize the searched alpha subject to feasibility (kl_ok, over_ok, capability_ok,
        energy_ok).

        eval_fn maps the searched scalar to a trial result. Assumes feasibility
        degrades monotonically as the searched alpha grows; a violation is
        recorded (non-monotonic). The capability gate has to be part of this check, not
        only the selection rule: otherwise the search maximizes alpha past the gate and
        the gate can only reject the result, which is the "nothing is feasible" fallback
        rather than a gate that shapes the search (issue #13). The energy budget shapes the
        search the same way (issue #10): with a budget the search cannot walk up to the
        ceiling, and the ceiling is not what bound the choice."""

        # Probe the top of the range first: if even alpha_max is feasible, it is the max.
        top = eval_fn(alpha_max)
        if self._feasible(top):
            return alpha_max
        lo, hi = 0.0, alpha_max
        best_feasible = 0.0
        prev_feasible: bool | None = None
        for _ in range(iterations):
            mid = (lo + hi) / 2
            result = eval_fn(mid)
            feasible = self._feasible(result)
            if prev_feasible is False and feasible:
                # The assumption broke at this alpha: feasibility came back after a violation, so
                # the maximum this search returns may be a local one. Recorded with the stage, so
                # a re-run that picked a different alpha can be explained (issue #4).
                self.trace.non_monotonic = True
                result["monotonic_violation_at"] = mid
                self.trace.violations.append({"stage": stage, "alpha": mid})
            prev_feasible = feasible
            if feasible:
                best_feasible = mid
                lo = mid
            else:
                hi = mid
        return best_feasible


def apply_final_edit(model, direction: torch.Tensor, alpha_attn: float, alpha_mlp: float,
                     kernel_weights: torch.Tensor, modules: dict[str, list[str]],
                     norm_mode: str = "none") -> dict:
    """Apply the chosen alphas (after the search restores the base weights)."""
    from .weights import resolve_gammas

    num_layers = len(kernel_weights)
    return apply_edit(
        model, direction,
        attn_alphas={i: float(kernel_weights[i] * alpha_attn) for i in range(num_layers)},
        mlp_alphas={i: float(kernel_weights[i] * alpha_mlp) for i in range(num_layers)},
        attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode=norm_mode,
        gammas=resolve_gammas(model, modules),
    )
