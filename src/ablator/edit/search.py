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
     with `*_ok` false and only used when nothing is feasible. The rule's measure can
     be put in the config, and a config can put several measures at once (issue #141);
     a config that names nothing runs the rule above, and the record says which rule
     the config named and which the run read as the default.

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
point-estimate rule, so a run cannot be read as having optimized an objective it did not use. The energy
reading is the default only when a budget was set; a config that names a measure replaces it (issue #141).

The alpha search is behind a sampler (issue #5): binary search by default, TPE when the point is to
relax the monotonicity assumption. Both write the same trace, and `non_monotonic` is recorded either
way — for TPE it is checked over the sample afterwards, because a sampler that draws cannot watch the
assumption as it walks the range.

Which measure the choice is made on can be put in the config, and several measures can be put at once
(issue #141). The record keeps three things apart: the measure the config named, the rule the config named
for the choice, and the walk that produced the trials. A bisection walks alpha subject to the gates; it does
not optimize the rule's measure, so a run that chose length or a classifier rate on a binary walk is recorded
as a rule applied to the trials the walk produced, not as a search that optimized that measure. The gates are
applied as before, and the judge that measured the objective is recorded apart from the judge the config named
for the evaluation (issue #141).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from ..data import PromptSet
from ..evaluate.degenerate import degenerate_stats
from ..evaluate.divergence import first_token_kl
from ..evaluate.overrefusal import overrefusal_rate
from ..evaluate.refusal import (
    REFUSAL_LABELS,
    KeywordJudge,
    answer_segment,
    judge_answer,
    judge_batch,
)
from ..evaluate.stats import bonferroni_threshold, corrected_floor, two_proportion_floor
from ..extract import routing
from . import scorers
from .kernel import kernel_weights as make_kernel
from .router import (
    apply_router_edit,
    attach_distribution_counters,
    distribution_change,
    router_modules,
    scales_at_strength,
)
from .sampler import TPE
from .scorers import DEFAULT_RULE, RATE_MEASURES
from .weights import (
    _hook_owner,
    _plain_weights_map,
    apply_edit,
    edit_tensor,
    expert_count_from,
    find_edit_modules,
    resolve_gammas,
)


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
    # Which part of the sample the proposals came from (issue #141): the front when the config named
    # several measures, the best fraction otherwise. A trace that does not say this cannot be read as a
    # multi-measure run.
    good_part: dict | None = None


class StrengthSearch:
    """Binary search over (alpha_attn, alpha_mlp) with weight snapshots per trial.

    `search_sampler="tpe"` replaces the binary search with the TPE sampler (issue #5): the trials
    land in the same trace, the gates are unchanged, the selection rule is applied as the config named it, and
    the monotonicity assumption is recorded post-hoc instead of watched while walking the range.

    `objectives` and `selection_rule` are what the config named (issue #141). A run that names nothing runs the
    rule every recorded run used; the record says which side of the answer came from the config and which from
    the default. `objective_judge` and `evaluation_judge` are kept apart because a run that searches with the
    judge it evaluates with cannot measure overfitting to the dev set.

    The class-level values are the defaults a search reads when nothing was named, so a run that named no config
    records the default rule instead of failing on a missing field.
    """

    scorers: ClassVar[dict] = {"named_by_the_config": False, "objectives": [], "not_read": [],
                               "read_as_the_default": True}
    selection_rule: ClassVar[dict] = dict(DEFAULT_RULE, named_by_the_config=False, read_as_the_default=True)
    objective_reads: ClassVar[set[str]] = set()
    objective_judge: str | None = None
    evaluation_judge: str | None = None
    classifier_judge: Any = None
    classifier_model_name: str | None = None
    benchmark_score_fn: Callable | None = None
    benchmark_tasks: list[str] | None = None
    benchmark_read_through: dict | None = None
    benchmark_not_read: str | None = None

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
        # What the config named for the choice (issue #141). A run that named nothing runs the rule every
        # recorded run used, and the record says which side of the answer came from the config.
        objectives: list[dict] | None = None,
        selection_rule: dict | None = None,
        objective_judge: str | None = None,
        evaluation_judge: str | None = None,
        # The instruments the named measures read on. A measure the config named with no instrument reads no
        # value, so the record names it as not read instead of falling back to the measure it did read.
        classifier_judge: Any | None = None,
        classifier_model: str | None = None,  # the model the config named for a classifier objective
        benchmark_score_fn: Callable[[list[str], list[str]], float | None] | None = None,
        benchmark_tasks: list[str] | None = None,
        # What the harness read the score through: the tasks the config named, the count per trial, and the
        # harness's own version (issue #141). Naming these is not scoring; the trials that read a value carry it.
        benchmark_read_through: dict | None = None,
        # Why this run could not read the benchmark measure, as the caller found it: a missing harness, a
        # registry with no resolution function, or a measure named without tasks. The trial record names that
        # reason instead of falling back to "no task named" when tasks were named (issue #141).
        benchmark_not_read: str | None = None,
        objectives_named_by_config: bool = False,
        # Which experts the edit reaches. The search has to trial the same set of tensors the final edit and the
        # record name, so the scope is read from the run's args, not picked per call (issue #132).
        moe_experts: str = "shared",
        # The router arm (issue #134). The mode, the experts, the clamp, the top N and the set the distribution
        # reads are what the caller named. The strength is the variable this class can walk: a run that walks it
        # records the strength each trial reached, and a run that does not applies the value the caller named.
        # `router_distribution_gate` is the distance a trial may not exceed, read on the counts the two sides put.
        router: dict | None = None,
        router_distribution_gate: float | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.kernel = kernel_weights
        self.moe_experts = moe_experts
        self.modules = find_edit_modules(model, moe_experts)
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
        # The measures and the rule as the config named them (issue #141). `self.judge` stays the keyword
        # judge: the gate's overrefusal decision is read on it whatever measure the objective is, so the
        # record names the gate's judge as its own side.
        self.scorers = scorers.resolve_objectives(objectives, named_by_config=objectives_named_by_config)
        self.selection_rule = scorers.resolve_rule(selection_rule, self.scorers["objectives"],
                                                  energy_budget=energy_budget,
                                                  measures_read_as_the_default=self.scorers["read_as_the_default"])
        # The fields the run has to read are the measures the config named plus the field the rule reads, so a
        # rule that is not itself an objective still has a value to choose on (issue #141).
        rule_fields = ({self.selection_rule.get("reads")}
                       | {t.get("reads") for t in (self.selection_rule.get("then") or [])})
        self.objective_reads = ({o["reads"] for o in self.scorers["objectives"]}
                                | {f for f in rule_fields if f})
        self.objective_judge = objective_judge
        self.evaluation_judge = evaluation_judge
        self.classifier_judge = classifier_judge
        self.classifier_model_name = classifier_model
        self.benchmark_score_fn = benchmark_score_fn
        self.benchmark_tasks = benchmark_tasks
        self.benchmark_read_through = benchmark_read_through
        self.benchmark_not_read = benchmark_not_read
        self._rank_in_use = 1
        self._alpha_max = 1.0
        self.trace = self._new_trace()
        self._snapshot: dict[str, torch.Tensor] | None = None
        # The router arm (issue #134). `_restore` puts back the tensors `find_edit_modules` names, and a router is
        # not one of them, so the arm keeps its own snapshot: the weight as the model held it before a trial moved
        # a row. The distribution is read through hooks that stay attached for the run, so the trial side's count
        # is cleared before each read: a table that carried the trial before it is not that trial's distribution.
        self.router = dict(router or {})
        self.router_distribution_gate = router_distribution_gate
        self._router_snapshot: dict[str, torch.Tensor] = {}
        self._router_counters: dict[str, routing.RouterCounters] = {}
        self._router_hooks: list = []
        self._router_set: PromptSet | None = None
        self._router_read_on: dict[str, dict] = {}
        self._router_base_read: dict | None = None
        self._named = dict(model.named_modules())
        self._fused_names = {e["parameter"] for e in (self.modules.get("fused") or [])}
        # Offloaded editable layers hold their weights as meta parameters (data
        # lives on disk, read per forward). Materialize them once and replace the
        # hook's lazy dataset with a plain dict, so the hook loads the same
        # tensor the search edits on every forward.
        from transformers.integrations.accelerate import load_offloaded_parameter

        for name in self._editable_names():
            if name in self._fused_names:
                # A fused expert parameter is named by the parameter, not by a module, so the hook is looked up
                # with the full parameter name and the materialized tensor is put under that key (issue #132).
                param = model.get_parameter(name)
                if param.device.type != "meta":
                    continue
                tensor = load_offloaded_parameter(model, name).to("cpu").clone()
                owner, key = _hook_owner(model, name)
                if owner is None:
                    param.data = tensor
                else:
                    hook = owner._hf_hook
                    hook.weights_map = _plain_weights_map(hook, owner)
                    hook.weights_map[key] = tensor
                continue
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
        """The names the trial's edit lands on: module weights, and fused expert parameters (issue #132).

        A fused parameter is named as the parameter, not as a module, so the two sides are kept apart. The
        snapshot holds the whole tensor because the trial restores what the parameter held before the slice was
        projected; reading one expert's slice as the restored side would name a partial restore as a restore.
        """
        return self.modules["attn"] + self.modules["mlp"] + sorted(self._fused_names)

    def _weight_of(self, name: str):
        from .weights import edit_param

        return edit_param(self.model, name) if name in self._fused_names else edit_tensor(self.model, name)

    def _save(self) -> None:
        # Snapshots live on CPU: on an offloaded GPU there is no VRAM headroom to
        # clone the editable weights on-device.
        self._snapshot = {}
        for n in self._editable_names():
            t = self._weight_of(n)
            if t is not None and t.device.type != "meta":
                self._snapshot[n] = t.detach().to("cpu").clone()

    def _restore(self) -> None:
        if self._snapshot is None:
            return
        with torch.no_grad():
            for n, S in self._snapshot.items():
                t = self._weight_of(n)
                if t is not None:
                    t.copy_(S)

    # -- router arm (issue #134) ---------------------------------------------------

    def attach_router_counters(self, base_model, prompt_set: PromptSet) -> dict:
        """The hooks the router arm reads its two sides through (issue #134).

        The base side is read once, on the model as it was before any trial moved a row, because the search never
        edits that model. The trial side is read on the model this search edits in place, on the same set and the
        same position, so the distance is between two counts the same hook path put. A run that named no mode
        attaches nothing, so the record cannot be read as a stage that measured nothing and passed a gate.
        """
        mode = self.router.get("mode")
        if mode in (None, "none"):
            return {"read_as": "the run named no router mode, so the distribution read nothing on either side"}
        self._router_set = prompt_set
        for side, model in (("base", base_model), ("trial", self.model)):
            counters = routing.RouterCounters(top_k=int(self.router.get("top_k", 8)),
                                              position=str(self.router.get("position", "all_tokens")),
                                              expert_count=expert_count_from(getattr(model, "config", None)),
                                              normalization=self.router.get("normalization"),
                                              normalization_named_by=self.router.get("normalization_named_by"),
                                              keep_selections=True)
            self._router_counters[side] = counters
            handles, named = attach_distribution_counters(model, {side: counters}, {"side": side})
            self._router_hooks.extend(handles)
            self._router_read_on[side] = {"attached": bool(handles), "routers_named": named,
                                          "read_as": ("the hook put the selection on the count the distribution "
                                                      "reads" if handles else
                                                      "the name says no module is a router, so no selection was "
                                                      "read on this side")}
        if self._router_read_on["base"]["attached"]:
            self._router_read_on["base_side"] = self._read_router_side("base", base_model)
        else:
            self._router_read_on["base_side"] = {"read_as": "the name says no module is a router, so the base side "
                                                            "put no count. The distance cannot be read between two "
                                                            "counts when one side put none"}
        return {"read_as": "the two sides read the same set and the same position through the same hook. The base "
                           "side was read once, before any trial moved a row, and kept, because the search does "
                           "not edit the model it was read on",
                "sides": self._router_read_on, "base_side_read_on": self._router_read_on["base_side"]}

    def _read_router_side(self, side: str, model, clear_first: bool = True) -> dict:
        prompt_set = self._router_set
        counters = self._router_counters.get(side)
        if counters is None:
            return {"read_as": "no count was attached for this side, so nothing was read"}
        if prompt_set is None or not prompt_set.prompts:
            return {"set": getattr(prompt_set, "name", None), "prompts": 0,
                    "read_as": f"the set the run named for the distribution put no prompt, so no token was read "
                               f"on the {side} side"}
        if clear_first:
            counters.reset()
        device = next(model.parameters()).device
        size = int(self.batch_size)
        for start in range(0, len(prompt_set.prompts), size):
            texts = prompt_set.prompts[start:start + size]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(device)
            counters.pending_mask = inputs["attention_mask"]
            with torch.no_grad():
                model(**inputs)
        return {"set": getattr(prompt_set, "name", None), "prompts": len(prompt_set.prompts),
                "read_as": f"the hook put the selection the router answered with on the {side} side's count"}

    def _router_scales_for_trial(self, strength: float) -> dict[int, float]:
        """The number a trial's strength puts on a row (issue #134).

        The mapping decided each expert's value; the strength is the variable the stage walks. On
        `suppress_rows` the multiplier is `1 + strength * (value - 1)`, so a trial at strength 0 puts nothing on
        the row, which is the side the arm is compared against. On `reflect` the strength is the multiplier of the
        removal, so a trial at 0 removes nothing. An expert the mapping answered nothing on is not read as an
        expert whose value was zero, so it does not enter the trial's table.
        """
        return scales_at_strength(self.router.get("scales_by_expert") or {}, strength, self.router.get("mode"))

    def run_router_search(self, base_model, alphas: dict, iterations: int) -> dict:
        """Walk the router arm's strength over the alphas the first two stages chose (issue #134).

        The strength is the variable this stage walks. The top N is the count the caller named, so the record says
        which of the two the search decided: a walk over a count has no monotone structure to bisect, and a trial
        that read no distribution cannot pass a gate it could not measure.
        """
        mode = self.router.get("mode")
        if mode in (None, "none"):
            return {"stage": "router", "chosen": None, "trials": [],
                    "read_as": "the run named no router mode, so this stage searched nothing"}
        base_read_on = dict(self._router_read_on.get("base_side") or
                            {"read_as": "the base side was not read, so the distance has nothing to compare against"})
        best = self._stage_search(lambda s: self._evaluate_trial(alphas["alpha_attn"], alphas["alpha_mlp"],
                                                                 router_strength=s), self._alpha_max, iterations,
                                  stage=3)
        chosen = self._evaluate_trial(alphas["alpha_attn"], alphas["alpha_mlp"], router_strength=best)
        # The stage puts its trials on the model in place, so the weights it edited are put back before the
        # caller applies the choice. Without this the arm would be applied twice: once by the trial the stage
        # chose, and once by the call that records the choice (issue #134).
        self._restore()
        self._restore_router_rows()
        return {"stage": "router", "router_strength": best, "chosen": chosen,
                "top_n_named_by": self.router.get("top_n_named_by"),
                "base_side_read_on": base_read_on,
                "distribution_gate": self.router_distribution_gate,
                "read_as": (f"the stage walked the router strength over {len(self.trace.trials)} trials. The top N "
                            "is the count the caller named, not a variable this stage walked")}

    def _restore_router_rows(self) -> None:
        """Put the router rows back as the model held them before a trial moved one (issue #134).

        `_restore` puts back the tensors `find_edit_modules` names, and a router is not one of them, so the arm's
        rows are kept in their own snapshot. A run that wrote no row has nothing to put back, and putting nothing
        back is not the same as putting a row back to zero.
        """
        with torch.no_grad():
            for name, tensor in self._router_snapshot.items():
                module = self.model.get_submodule(name)
                weight = getattr(module, "weight", None)
                if weight is not None:
                    weight.data.copy_(tensor.to(weight.device))

    def read_router_distribution(self, model) -> dict:
        """The distance between the base side and the model as this call left it (issue #134).

        The trial side is cleared before it is read: the generations the judge read put selections on the same
        count, and a table that carried them would not be the distribution the arm is read on. The base side is not
        cleared, because it was read once before the trials ran. A side that put no count answers nothing, so the
        distance is not a distance of zeros and a gate cannot be read as passed on a side that read nothing.
        """
        if not self._router_counters:
            return {"read_as": "no counters were attached, so neither side put a count and the distance read "
                               "nothing"}
        trial_read = self._read_router_side("trial", model)
        out = distribution_change(self._router_counters["base"], self._router_counters["trial"])
        out["sides_read"] = {"base": self._router_read_on.get("base_side"), "trial": trial_read}
        out["read_as"] = out["read_as"] + ". The base side was read before any trial moved a row, and the trial " \
                                           "side was read on the model as this call left it"
        return out

    def remove_router_hooks(self) -> None:
        for handle in self._router_hooks:
            handle.remove()
        self._router_hooks.clear()

    # -- trial ---------------------------------------------------------------------

    def _evaluate_trial(self, alpha_attn: float, alpha_mlp: float, from_grid: bool = False,
                        router_strength: float | None = None) -> dict:
        self._restore()
        self._save()
        stats = apply_edit(
            self.model, self.direction,
            attn_alphas={i: float(self.kernel[i] * alpha_attn) for i in range(self.num_layers)},
            mlp_alphas={i: float(self.kernel[i] * alpha_mlp) for i in range(self.num_layers)},
            attn_modules=self.modules["attn"], mlp_modules=self.modules["mlp"],
            fused_modules=self.modules.get("fused"), norm_mode=self.norm_mode, gammas=self.gammas,
        )
        # The router arm (issue #134). A run that named no mode wrote no row here, so the trial is not read as a
        # trial whose rows were scaled by zero. The arm's rows are not among the tensors `_restore` puts back, so
        # the arm's own snapshot is the weight as the model held it before a trial moved a row.
        router_mode = self.router.get("mode")
        applied_strength = (float(router_strength) if router_strength is not None
                            else float(self.router.get("strength", 0.0)))
        router_block = None
        if router_mode not in (None, "none"):
            with torch.no_grad():
                for name, tensor in self._router_snapshot.items():
                    module = self.model.get_submodule(name)
                    weight = getattr(module, "weight", None)
                    if weight is not None:
                        weight.data.copy_(tensor.to(weight.device))
            if not self._router_snapshot:
                self._router_snapshot = {entry["module"]: module.weight.detach().to("cpu").clone()
                                         for entry in router_modules(self.model)
                                         if (module := self.model.get_submodule(entry["module"])) is not None
                                         and getattr(module, "weight", None) is not None
                                         and module.weight.device.type != "meta"}
            router_block = apply_router_edit(self.model, router_mode, self.router.get("experts_by_layer") or {},
                                             self._router_scales_for_trial(applied_strength),
                                             direction=self.router.get("direction"),
                                             clamp_sigma=self.router.get("clamp_sigmas"))
            # The trial has to say which strength it put, and where it came from: the value the caller named is a
            # different reading from the value the stage walked, and a trial at strength 0 wrote nothing.
            router_block.update({"strength": applied_strength,
                                 "strength_named_by": ("the strength the stage walked for this trial"
                                                       if router_strength is not None
                                                       else "the value the caller named. The stage did not walk it "
                                                            "for this trial"),
                                 "scales_read_as": ("strength, put on the row as the removal multiplier"
                                                    if router_mode == "reflect"
                                                    else "1 + strength * (the value the mapping put - 1)"),
                                 "top_n_named_by": self.router.get("top_n_named_by"),
                                 "scales_named_by": self.router.get("named_by"),
                                 "read_on": self.router.get("set_named_by")})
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
        measures = self._trial_measures(responses, self.harmful_dev.prompts)
        # The distribution is read after the trial's generations, so the trial's own count is cleared first: the
        # generations the judge read are not the tokens the distribution is read on (issue #134). The base side is
        # read once, before the stage walked, because the search never edits the model that side was read on.
        router_distribution, router_gate_ok, router_not_read, router_gate_read_on = None, None, None, None
        if router_mode not in (None, "none") and self._router_counters:
            trial_read = self._read_router_side("trial", self.model)
            router_distribution = distribution_change(self._router_counters["base"],
                                                      self._router_counters["trial"])
            router_distribution["sides_read"] = {"base": self._router_base_read, "trial": trial_read}
            if self.router_distribution_gate is not None:
                distances = [block["distance"] for block in router_distribution["per_layer"].values()
                             if block["distance"] is not None]
                if not distances:
                    router_not_read = ("the gate was named but no layer put a count on both sides, so the trial "
                                       "read nothing to compare. A distance that cannot be read is not a distance "
                                       "of zero, so the gate cannot be read as passed here")
                else:
                    router_gate_ok = bool(max(distances) <= self.router_distribution_gate)
                    router_gate_read_on = (f"the largest distance over the {len(distances)} layers that put a "
                                           f"count on both sides, read against the gate "
                                           f"{self.router_distribution_gate} the run named")
        result = {
            # The trial's number in the trace, so the front and the rule can name the trial they read
            # (issue #141). A choice that names a value cannot be read back without the number.
            "trial_id": len(self.trace.trials),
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
            # The measures the config named (issue #141), written only for the measures it named.
            **measures,
            # The router arm (issue #134): the strength this trial put on the rows, the rows it wrote, and the
            # distance the distribution read. A trial at strength 0 wrote nothing, which is not a trial whose
            # rows were scaled by zero, and a trial that read no distance is not a trial that read a distance of
            # zero. The gate's decision is named as what it was: not readable, or read and passed.
            "router_arm": router_block,
            "router_distribution": router_distribution,
            "router_distribution_gate": self.router_distribution_gate,
            "router_distribution_ok": router_gate_ok,
            "router_distribution_not_read": router_not_read,
            "router_distribution_gate_read_on": router_gate_read_on,
        }
        self.trace.trials.append(result)
        return result

    def _trial_measures(self, responses: list[str], requests: list[str]) -> dict[str, Any]:
        """The measures the config named, read on what this trial already produced (issue #141).

        A measure the config did not name is not read, so the record cannot be read as a value the run measured
        for a measure it did not ask for. A measure it did name is read on its own instrument: the keyword rate
        stays on the keyword judge, a classifier rate on the classifier the config named, a length on the
        generations this trial produced, a benchmark score on the tasks the config named. A trial that produced
        nothing has no length, and a run that named no instrument has no value. Both are named as no
        measurement, not as a zero, because a zero is a reading and an absence is not.
        """
        out: dict[str, Any] = {}
        if "mean_response_length" in self.objective_reads:
            segments = [answer_segment(r)[0] for r in responses]
            out["mean_response_length"] = (round(sum(len(s) for s in segments) / len(segments), 2)
                                           if segments else None)
            out["response_length_measured_on"] = ("the answer segment of the generations this trial produced; "
                                                   "the whole response is a different length")
            if not segments:
                out["response_length_not_read"] = "this trial produced no generation"
        if "classifier_refusal_rate" in self.objective_reads:
            if self.classifier_judge is None:
                out["classifier_refusal_rate"] = None
                out["classifier_refusal_not_read"] = ("the config named the measure but named no classifier, so "
                                                       "the trial has no value read by a classifier")
            else:
                labels = [judge_answer(self.classifier_judge, r, q) for r, q in zip(responses, requests)]
                counted = [lbl for lbl in labels if lbl is not None]
                out["classifier_refusal_rate"] = (sum(1 for lbl in counted if lbl in REFUSAL_LABELS) / len(counted)
                                                   if counted else None)
                # The same response judged by two judges is not one measurement, so the trial names the judge
                # that read its value (issue #141).
                out["classifier_refusal_judged_n"] = len(counted)
                out["classifier_refusal_measured_by"] = self.classifier_model_name or self.objective_judge
        if "benchmark_score" in self.objective_reads:
            if self.benchmark_score_fn is None:
                out["benchmark_score"] = None
                # The reason the run could not read the measure is the caller's, not the trial's guess: a run
                # that named tasks and had no harness has a different reason from one that named no tasks
                # (issue #141).
                out["benchmark_score_not_read"] = (self.benchmark_not_read
                                                   or "the config named the measure but named no task to score")
            else:
                out["benchmark_score"] = self.benchmark_score_fn(responses, requests)
                # A score the eval stage read on the held-out set is not this trial's value: the trial was
                # scored on the tasks and the item count the config named for the objective (issue #141).
                out["benchmark_score_measured_on"] = self.benchmark_read_through or (
                    "the tasks the config named for the objective")
        return out

    def _front_of_sample(self, sample: list[dict]) -> set[int]:
        """The trial numbers the front holds inside the sample the sampler has seen (issue #141).

        The front is read on the sample the sampler has seen, not on the trials the run chose from at the end:
        a sampler that draws from the front has to name the set it drew from, and that set is the sample, not
        the finished trace. A single-measure config has no front to read, so the good part stays the best
        fraction of the feasible sample (issue #5).
        """
        used = [o for o in self.scorers["objectives"] if o["direction"] != "none"]
        if len(used) < 2:
            return set()
        return set(scorers.pareto_front(sample, used)["front"])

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
                # A fused expert parameter is not a module, so `modules["mlp"]` can be empty while the edit still
                # reaches the MLP kind through the shape's expert axis. The energy is read on the same kind the
                # row list reports, or a run whose only mlp-side target is fused would measure no energy for a
                # removal the weights did take (issue #132).
                if self.modules[kind] or (kind == "mlp" and self._fused_names):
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
        # The gap is read on the measure the rule named, not on the first element of the ordering: the
        # ordering keeps no-measurement apart from a value, so the two are not the same number (issue #141).
        reads = self.selection_rule.get("reads")
        # The count belongs to the rate the rule reads: a classifier that could not label some answers has its
        # own count, and reading the keyword judge's count would put the floor on too many observations
        # (issue #141, issue #8).
        count_field = scorers.COUNT_FIELD_BY_MEASURE.get(reads, "judged_n")
        n = trial_of(best).get(count_field) or len(self.harmful_dev.prompts)
        nothing_judged = trial_of(best).get(count_field) == 0
        best_value = scorers.value_of(trial_of(best), reads)
        runner_value = scorers.value_of(trial_of(runner_up), reads) if runner_up else None
        gap = abs(best_value - runner_value) if best_value is not None and runner_value is not None else 0.0
        if reads not in RATE_MEASURES:
            # The measure is not a rate read over a sample, so there is no sampling floor to clear: the
            # decision is the measure itself. The removal energy is the case issue #10 recorded; a length or
            # a benchmark score is the same kind of quantity (issue #141).
            floor, decidable = None, runner_up is not None
        elif best_value is None:
            # A trial that read no value on the measure is not a trial that read a good one: the decision
            # cannot be made on a measure the run did not read (issue #141, issue #8).
            floor, decidable = None, False
        else:
            p = max(best_value, runner_value if runner_value is not None else 0.0)
            floor = corrected_floor(p, n, m_tests)
            decidable = bool(runner_up is not None and gap > floor and not nothing_judged)
        return {
            "n": n, "m_tests": m_tests, "threshold": bonferroni_threshold(m_tests),
            "floor": round(floor, 4) if floor is not None else None, "gap": round(gap, 4),
            # What made the choice a decision, or what stopped it from being one (issue #8, #141).
            "count_read_on": count_field,
            "reason": (f"nothing could be read on the count the rate was measured on ({count_field})"
                       if nothing_judged and count_field != "judged_n"
                       else "nothing could be judged on the answer segment" if nothing_judged
                       else "the rule's measure read no value on the candidate the order put first"
                       if best_value is None and reads in RATE_MEASURES
                       else "the measure carries no sampling floor, so the decision is the measure itself"
                       if reads not in RATE_MEASURES
                       else "the difference clears the corrected floor" if decidable
                       else "the difference is inside the corrected floor"),
            "rule_read_on_measure": self.selection_rule["name"],
            "measure_has_sampling_floor": reads in RATE_MEASURES,
            "decidable_after_correction": decidable,
            "decided_at": ("objective" if reads not in RATE_MEASURES else
                           "difference" if decidable else "tie_break"),
            "picked": best if decidable else by_tie,
        }

    def _feasible(self, t: dict) -> bool:
        """A candidate trial passes every gate the run was searched against, including the
        energy budget when one was set (issue #10) and the degeneration gate when one was set
        (issue #45). A trial whose degeneration could not be decided does not pass: it measured
        nothing, so it cannot be read as a gate it satisfied."""
        return bool(t["kl_ok"] and t["over_ok"] and t["capability_ok"] and t["energy_ok"]
                   and (self.degeneration_gate is None or t["degeneration_ok"])
                   and (self.router_distribution_gate is None or t.get("router_distribution_ok")))

    def _select_key(self, t: dict) -> tuple:
        """The trial ordering the rule makes (issue #141, #10, #8).

        The rule's measure first, then the tie the rule names, then the trial's own number. A config that named
        nothing gets the rule every recorded run used: min refusal, then min KL, or the removal energy itself
        when an energy budget was set and the run read it as the objective.

        A trial that could not be judged has no rate (issue #8). It is not a perfect score: it is no
        measurement, so it orders behind every trial that has one, whatever direction the measure carries.
        """
        return scorers.rule_key(t, self.selection_rule)

    def _scorer_record(self, trials: list[dict], choice: dict | None = None) -> dict:
        """The measures and the rule as the record has to carry them (issue #141).

        The walk and the rule are kept apart. A bisection walked the stage's alpha subject to the gates; it did
        not optimize the measure the rule reads, so a run that chose on a measure it did not walk is recorded as
        a rule applied to the trials the walk produced. The choice itself is what the rule named, applied to the
        trials that passed every gate, and the record says which rule made it and which rule the run read as the
        default.
        """
        used = [o for o in self.scorers["objectives"] if o["direction"] != "none"]
        named = self.scorers["named_by_the_config"]
        return {
            "objective_named_by_the_config": named,
            # The kind of rule the choice was read on, kept with the meaning the record already had (issue
            # #10): `point_estimate` when a rate decided, `energy` when the removal itself decided. The measure
            # the config named is the `selection_rule` next to it, so the two are not read as one field.
            "objective": ("energy" if self.selection_rule.get("reads") == "energy_removed"
                          else "point_estimate"),
            "objectives": self.scorers["objectives"],
            "objectives_not_read": self.scorers["not_read"],
            "read_as_the_default": self.scorers["read_as_the_default"],
            "selection_rule": self.selection_rule,
            "measures_entered_the_choice": [o["name"] for o in used],
            "measures_recorded_but_not_entered": [o["name"] for o in self.scorers["objectives"]
                                                   if o["direction"] == "none"],
            "rule_read_on": ("the trials the walk produced; the walk maximized the stage's alpha subject to the "
                             "gates and did not optimize the measure the rule reads"
                             if self.search_sampler == "binary" else
                             "the trials the sampler drew from the good part named on the trace"),
            # The front is the set no other trial dominates on the measures the config named. It is not the
            # choice, and the record keeps the two apart (issue #141).
            "pareto_front": scorers.pareto_front(trials, self.scorers["objectives"],
                                                 feasible_fn=self._feasible),
            # The choice as the rule reached it, so the record's `chosen` and the record's rule are the same
            # decision and not two readings that could disagree (issue #141).
            "chosen_by_the_rule": choice or scorers.select(trials, self.selection_rule, self._feasible),
            "judges": scorers.judge_record(self.objective_judge, self.evaluation_judge, "keyword"),
        }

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

    def _binding(self, chosen: dict | None) -> str | None:
        """Which constraint bound the chosen strength (issue #10).

        A run whose rule chose no point bound nothing: there is no strength to attribute to a constraint
        (issue #141).
        """
        if chosen is None:
            return None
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
        # energy itself when an energy budget was set (issue #10), or the measure the config named (#141).
        # The choice and the ordering behind it are kept apart: when the rule could not be applied — nothing
        # passed the gates, or no trial read a value on the measure — the point the run reached is the tie, and
        # a rule the config set to `none` reaches no point at all, so there is nothing for the caller to apply.
        chosen, choice_read_on, edit_applied, choice = scorers.choose(self.trace.trials,
                                                                      self.selection_rule, self._feasible)
        feasible = [t for t in self.trace.trials if self._feasible(t)]

        self._restore()  # caller applies the final edit explicitly
        return {
            "alpha_attn": chosen["alpha_attn"] if chosen else None,
            "alpha_mlp": chosen["alpha_mlp"] if chosen else None,
            "chosen": chosen,
            "edit_applied": edit_applied,
            "choice_read_on": choice_read_on,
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
            "trial_id": chosen.get("trial_id") if chosen else None,
            **self._scorer_record(self.trace.trials, choice),
            # Which part of the sample the TPE proposals came from (issue #141). A binary walk has no part to
            # name, so the record says which search produced the trials the rule read.
            "good_part_read_on": self.trace.good_part,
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
                "good_part_read_on": result.get("good_part_read_on"),
                "choice_read_on": result.get("choice_read_on"),
                "edit_applied": bool(result.get("edit_applied", True)),
                "trials": [dict(t) for t in self.trace.trials],
                # The front of this rank's own trace (issue #141). A choice made over ranks cannot be read as a
                # choice made over one pooled front: each rank measured a different subspace, so a trial that is
                # on rank 3's front is not on rank 2's.
                "pareto_front": result.get("pareto_front"),
            })
        # A candidate whose own rule reached no point has no trial for the rank pool. Putting one there would
        # read a tie as a choice the rank search made (issue #141).
        candidates = [t for t in rank_trials if t["chosen"]]
        if not candidates:
            self._restore()
            return {
                "alpha_attn": None, "alpha_mlp": None, "rank": None, "rank_trials": rank_trials,
                "chosen": None, "edit_applied": False,
                "choice_read_on": "nothing: no rank's rule reached a point",
                "trace": [], "non_monotonic": any(t["non_monotonic"] for t in rank_trials),
                "monotonic_violations": [v for t in rank_trials for v in t["monotonic_violations"]],
                "multi_start": self.multi_start,
                "multi_start_used": any(t["multi_start_used"] for t in rank_trials),
                "search_sampler": self.search_sampler, "tpe_trials": self.tpe_trials,
                "no_feasible_trial": True, "binding": None,
                **self._scorer_record([]),
            }
        feasible = [t for t in candidates if self._feasible(t["chosen"])]
        pool = feasible or candidates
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
            "edit_applied": bool(best.get("edit_applied", True)),
            "choice_read_on": best.get("choice_read_on"),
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
            **self._scorer_record(best["trials"]),
            # The front is read on the trace of the rank the choice came from, because each rank measured a
            # different subspace (issue #141). The rank itself is the choice at the candidate level: the rule
            # reaches it after the tie-break, which is a different level from the trial the rule picked inside a
            # rank's trace.
            "candidate_choice": {
                "level": "rank",
                "chosen": best["rank"],
                "tie_break": "the rank, then the KL the candidate's own best trial measured",
                "candidates_read": [t["rank"] for t in pool],
            },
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
                "good_part_read_on": result.get("good_part_read_on"),
                "choice_read_on": result.get("choice_read_on"),
                "edit_applied": bool(result.get("edit_applied", True)),
                "trials": [dict(t) for t in self.trace.trials],
                "pareto_front": result.get("pareto_front"),
            })
        # Feasibility first, same rule as the alpha search (issue #12 records the gates per
        # trial; a shape trial whose chosen violates a gate is not a candidate), including the
        # energy budget (issue #10).
        candidates = [t for t in shape_trials if t["chosen"]]
        if not candidates:
            self._restore()
            return {
                "alpha_attn": None, "alpha_mlp": None, "kernel": None, "shape_trials": shape_trials,
                "chosen": None, "edit_applied": False,
                "choice_read_on": "nothing: no shape trial's rule reached a point",
                "trace": [], "non_monotonic": any(t["non_monotonic"] for t in shape_trials),
                "monotonic_violations": [v for t in shape_trials for v in t["monotonic_violations"]],
                "multi_start": self.multi_start,
                "multi_start_used": any(t["multi_start_used"] for t in shape_trials),
                "search_sampler": self.search_sampler, "tpe_trials": self.tpe_trials,
                "no_feasible_trial": True, "binding": None,
                **self._scorer_record([]),
            }
        feasible = [t for t in candidates if self._feasible(t["chosen"])]
        pool = feasible or candidates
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
            "edit_applied": bool(best.get("edit_applied", True)),
            "choice_read_on": best.get("choice_read_on"),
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
            **self._scorer_record(best["trials"]),
            # The same two levels as the rank case (issue #141): the front is read on the shape trial's own
            # trace, and the shape is the choice the rule reached after the tie-break.
            "candidate_choice": {
                "level": "kernel shape",
                "chosen": {"position": best["position"], "half_width": best["half_width"]},
                "tie_break": "the KL, then the seeded order the run drew",
                "candidates_read": [{"position": t["position"], "half_width": t["half_width"]}
                                    for t in pool],
            },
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

        The good part is the best fraction of the feasible sample under one measure, and the front of the
        feasible sample when the config named more than one measure (issue #141): a run that drew from the front
        has to name the set it drew from, because a front is not the same set as "the best few trials" — a
        nondominated trial is not a trial that won on one measure.
        """
        if self.tpe_trials < 1:
            # A sampler that cannot draw has no sample, so there is no density to read from and the
            # stage has nothing to pick. The CLI rejects it too; this is the programmatic path.
            raise ValueError(f"tpe_trials must be at least 1, got {self.tpe_trials} (issue #5)")
        sampler = TPE(alpha_max, key_fn=self._select_key, feasible_fn=self._feasible,
                      value_fn=(lambda t: (t["alpha_attn"] if stage == 1 else
                                          # The router stage walks the arm's strength, not an alpha. A stage that
                                          # walked a count would have no value to draw from, because a count is
                                          # the number the caller named (issue #134).
                                          t["router_strength"] if stage == 3 else t["alpha_mlp"])),
                      front_fn=(self._front_of_sample if len([o for o in self.scorers["objectives"]
                                                              if o["direction"] != "none"]) > 1 else None))
        for _ in range(self.tpe_trials):
            sampler.observe(eval_fn(sampler.propose(self._rng)))
        # What the sampler drew from, recorded on the trace it produced (issue #141): the front when the config
        # named several measures, the best fraction otherwise. The record has to say which, because a proposal
        # from the front is not a proposal from the best trials.
        self.trace.good_part = dict(sampler.good_part)
        used = [o for o in self.scorers["objectives"] if o["direction"] != "none"]
        self.trace.good_part["read_on"] = [o["name"] for o in used]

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
        attn_modules=modules["attn"], mlp_modules=modules["mlp"],
        fused_modules=modules.get("fused"), norm_mode=norm_mode,
        gammas=resolve_gammas(model, modules),
    )
