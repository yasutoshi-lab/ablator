"""Result aggregation, comparison tables, model card generation, and graphs.

Graphs regenerate from manifest + raw eval JSON via `ablator report --from <run>`
(never hand-edited; docs/proposal.md 4.5). matplotlib is an optional extra.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .evaluate.refusal import window_text
from .evaluate.stats import two_se_floor, wilson
from .manifest import CLAIM_SIDES
from .manifest import load as load_manifest


def edit_record(manifest: dict, arm: str | None = None) -> dict:
    """The gates the numbers were produced under, for one arm (issue #20).

    `update()` writes the `edit` block at a fixed key, so a second `edit` call in the same
    run dir replaces it: with two arms in one run dir the surviving block is whichever call
    finished last. The event list keeps each call's own record, so an arm is read back from
    its own event; without an arm name the last call's block is all that is left.
    """
    if arm is not None:
        for event in manifest.get("events", []):
            if event.get("event") == "edit" and (event.get("details") or {}).get("arm") == arm:
                return event["details"]
    return manifest.get("edit") or {}


def extract_record(manifest: dict) -> dict:
    """The extract decision: the last extract event's details (issue #11)."""
    for event in reversed(manifest.get("events", [])):
        if event.get("event") == "extract":
            return event.get("details") or {}
    return {}


def criteria(manifest: dict, arm: str | None = None) -> dict[str, float]:
    """The pass criteria the run was searched against, keyed by the metric name (7-A-5).

    Every criterion in `configs/edit/default.yaml` is an upper bound ("must not exceed"), so
    the pass is read against the conservative end of the interval.
    """
    edit = edit_record(manifest, arm)
    out = {}
    for key, value in (("refusal_rate", edit.get("refusal_target")),
                       ("overrefusal_rate", edit.get("overrefusal_gate")),
                       ("first_token_kl", edit.get("kl_budget"))):
        if value is not None:
            out[key] = value
    return out


# What each side of the direction claim supports, and which arm's operation records it (issue #70). The engine
# takes the basis rows out of the weights, so an arm comparison is a necessity reading; reading sufficiency
# needs an arm that puts the same direction back in at the same alpha. One wording cannot cover both, so the
# record names which side it read.
MEASURES = {"removal": "necessity", "addition": "sufficiency"}
SUPPORTS = {"necessity": "the behaviour goes when the direction is taken out",
            "sufficiency": "the behaviour appears when the same direction is put in at the same alpha"}


def claim_types(manifest: dict, arm: str | None = None) -> dict[str, dict[str, Any]]:
    """Which side of the claim this run measured, kept apart from the side it read nothing on (issue #70).

    The side the run measured is named by the arm that produced it. The other side stays `unmeasured`: a number
    there would read as a result, and a removal arm cannot show that the direction is sufficient (issue #50's
    shape, kept the same for a side that was never measured).
    """
    edit = edit_record(manifest, arm)
    op = edit.get("op")
    if op not in MEASURES:
        nothing = {"status": "unmeasured",
                   "reason": "the run recorded no arm's operation, so neither side of the claim can be read "
                             "from it",
                   "would_show": dict(SUPPORTS)}
        return {side: dict(nothing) for side in CLAIM_SIDES}
    read = MEASURES[op]
    other = "sufficiency" if read == "necessity" else "necessity"
    out = {read: {"status": "measured", "op": op, "arm": arm if arm is not None else edit.get("arm"),
                  "supports": SUPPORTS[read]}}
    out[other] = {"status": "unmeasured",
                  "reason": f"the run ran only the {op} arm, so this reading cannot say the direction is "
                            f"{'sufficient' if read == 'necessity' else 'necessary'}",
                  "would_show": SUPPORTS[other]}
    return out


def decision_fields(payload: dict, criterion: float | None = None) -> dict:
    """The interval and the decision floor for one eval section (docs/proposal.md 7-A-5).

    A section is readable as a decision only when its count is recorded. Without the
    floor next to the point estimate, a 2-item difference on 156 prompts gets read as a
    result (issue #12).

    With a criterion, the pass is reported at both ends: the point estimate and the
    conservative end of the interval. 7-A-5 (b) says the pass has to hold at the end of the
    interval; for an upper-bound criterion the end that can break the pass is the upper
    bound, so a pass that only holds at the point estimate is recorded as not decided.
    """
    # The count is what makes a rate readable as a decision, so a section that records it under a
    # plain `n` is read as well as one that records it as `heldout_n` (7-A-5).
    counts = {k: v for k, v in payload.items()
              if isinstance(v, int) and not isinstance(v, bool) and v > 0
              and (k.endswith("_n") or k == "n")}
    rate_key = _rate_key(payload)
    if not counts or rate_key is None:
        return {}
    # The interval has to be on the denominator the rate was measured on. A section that records
    # both the pool size and the judged set is the common case: the rate is read on the judged set,
    # so reading the pool size makes the interval narrower than the number it describes (issue #8).
    n = counts.get("judged_n") or next(iter(counts.values()))
    interval = wilson(round(payload[rate_key] * n), n)
    if interval is None:
        return {}
    d = {"n": n,
         "interval_95": [round(interval[0], 4), round(interval[1], 4)],
         "two_se_floor": round(two_se_floor(payload[rate_key], n), 4)}
    if criterion is not None:
        d["criterion"] = round(criterion, 4)
        d["pass_at_point"] = bool(payload[rate_key] <= criterion)
        d["pass_at_conservative_end"] = bool(round(interval[1], 4) <= criterion)
    return d


def _unclosed_think_count(shape: dict) -> int | None:
    """The count of think blocks that never closed.

    Runs recorded before issue #48 named it `cut_inside_think`, which said more than the rule could see.
    A saved run is still reportable, so the card reads the old name when the new one is absent.
    """
    value = shape.get("unclosed_think_block")
    return value if value is not None else shape.get("cut_inside_think")


def _rate_key(payload: dict) -> str | None:
    # `rate` is the key the recorded runs stored the same number under, so an interval has to be
    # computable from a recorded payload as well as from one the shared rule wrote (issue #8).
    return next((k for k, v in payload.items()
                 if isinstance(v, float) and (k.endswith("_rate") or k.endswith("_acc") or k == "rate")), None)


def load_eval_results(run_dir: Path) -> dict[str, Any]:
    """Collect all eval JSONs under runs/<run>/eval/ into one dict."""
    eval_dir = run_dir / "eval"
    results: dict[str, Any] = {}
    if not eval_dir.exists():
        return results
    for path in sorted(eval_dir.rglob("*.json")):
        rel = path.relative_to(eval_dir)
        key = str(rel.with_suffix("")).replace("/", ".")
        with open(path, encoding="utf-8") as f:
            results[key] = json.load(f)
    return results


def summarize(run_dir: Path, arm: str | None = None) -> dict[str, Any]:
    """Aggregate one run into a summary dict (the model-card data source)."""
    manifest = load_manifest(run_dir)
    evals = load_eval_results(run_dir)
    summary: dict[str, Any] = {
        "run": str(run_dir),
        "arm": arm,
        "model": manifest.get("model"),
        "created_at": manifest.get("created_at"),
        "seed": manifest.get("seed"),
        "provenance": manifest.get("provenance"),
        "edit": edit_record(manifest, arm),
        "metrics": {},
    }
    crit = criteria(manifest, arm)
    for key, payload in evals.items():
        if isinstance(payload, dict):
            flat = {k: v for k, v in payload.items() if isinstance(v, (int, float, str, bool))}
            # The benchmark deltas are per-task dicts, so a flat copy of the payload drops them
            # and the summary loses the only numbers the capability run produced (issue #12).
            if isinstance(payload.get("deltas"), dict):
                flat["deltas"] = payload["deltas"]
            if flat:
                summary["metrics"][key] = {**flat, **decision_fields(payload, crit.get(_rate_key(payload)))}
    return summary


def comparison_table(run_dirs: list[Path], arm: str | None = None) -> str:
    """Markdown comparison table across runs (per-run rows, key metrics as columns).

    A refusal rate is a measurement under a generation budget, so runs measured under different
    budgets are not the same measurement (issue #8): the table says so and carries the budget on
    every row, so a reader cannot put two budgets in the same column by accident.
    """
    summaries = [summarize(d, arm) for d in run_dirs]
    metric_keys: list[str] = []
    for s in summaries:
        for k in s["metrics"]:
            if k not in metric_keys:
                metric_keys.append(k)
    budgets = {s["metrics"].get("refusal", {}).get("generation_budget") for s in summaries}
    budgets.discard(None)
    note = (f"Not comparable on the refusal columns: generation budgets differ {sorted(budgets)} "
            f"(issue #8).\n" if len(budgets) > 1 else "")
    header = "| run | " + " | ".join(metric_keys) + " |"
    sep = "|---" * (len(metric_keys) + 1) + "|"
    rows = []
    for s in summaries:
        cells = [f"{s['model']}/{Path(s['run']).name}"]
        for k in metric_keys:
            v = s["metrics"].get(k, "")
            cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return note + "\n".join([header, sep, *rows])


def render_model_card(run_dir: Path, out_path: Path | None = None, arm: str | None = None) -> str:
    """Generate the model card body from the manifest + eval results.

    Everything is derived from internal data: base model/revision/hashes,
    method (config, seed, modules, alphas, norm mode), contrast-set
    composition, 5-axis results with judge systems and seed count, known
    limitations (docs/proposal.md 4.2 [6]).

    `arm` names which edit call's gates the card reports. A run dir with more than one edit
    call has one `edit` block, so without an arm name the card reports the last call's gates
    (issue #20); with an arm name it reports that arm's own record.
    """
    manifest = load_manifest(run_dir)
    evals = load_eval_results(run_dir)
    prov = manifest.get("provenance", {})
    edit = edit_record(manifest, arm)
    ext = extract_record(manifest)
    diag = ext.get("rank_diagnostic") or {}
    crit = criteria(manifest, arm)
    # The budget the rates were read under, and the budget the same prompts would need (issue #8).
    probe = ext.get("budget_probe") or {}
    used = (evals.get("refusal") or {}).get("generation_budget")
    budget = ({"used": used, "p90": probe.get("p90"), "budget": probe.get("budget"),
               "n_measured": probe.get("n_measured"), "settled": probe.get("settled"),
               "reason": probe.get("reason"), "unobserved": probe.get("unobserved")}
              if (probe or used is not None) else None)
    # A selection over candidates is a decision only when the difference clears the corrected
    # floor; otherwise the card says the candidates cannot be distinguished (issue #18).
    sel_lines = []
    for name, key in (("rank", "rank_decision"), ("shape", "shape_decision")):
        d = edit.get(key)
        if not d:
            continue
        if d.get("decidable_after_correction"):
            sel_lines.append(f"- {name} selection: decided on the difference "
                             f"(gap {d.get('gap')}, n={d.get('n')}, m={d.get('m_tests')})")
        else:
            sel_lines.append(f"- {name} selection: not decidable (gap {d.get('gap')} <= corrected "
                             f"floor {d.get('floor')} on n={d.get('n')}, m={d.get('m_tests')}, "
                             f"threshold {d.get('threshold')}); decided by the tie-break (issue #18)")
    if edit.get("rank_against_decided_k"):
        # The rank the run ran on and the K the split-half rule decided, printed together (issue #44). The
        # card does not judge the run against the rule: the two numbers come from different objects, and
        # being past that K is a fact about the setting. The rows listed are the edit basis's rows by
        # number, which the rule does not say are the components it measured.
        sc = edit["rank_against_decided_k"]
        prov = edit.get("stability_record") or {}
        row = (f"- rank {sc.get('rank_used')} (issue #44): the run ran on rank {sc.get('rank_used')} "
               f"on the edit basis"
               # The stage this block describes, so the card's energy numbers — which can come from another
               # stage — are not read as this stage's (issue #44).
               + (f" ({sc.get('stage')})" if sc.get("stage") else ""))
        if sc.get("decided_k") is None:
            # The row shares alone make this block, but there is no decision to pair them with. Printing a
            # decision here would present an unmeasured rule as a result (issue #44).
            row += f"; no decision to pair them with ({prov.get('reason') or 'no stability record was read'})"
        else:
            row += (f"; the rule decided {sc.get('decided_k')} on {prov.get('splits_used')} splits of "
                    f"`{prov.get('pool')}` (threshold {prov.get('threshold')}, record `{prov.get('source')}`)")
            if sc.get("rank_over_decided_k"):
                row += "; the rank is past that K — recorded as the setting, not as a rule failed"
        if sc.get("row_offset"):
            # The run projected onto a slice of the stored basis, so its rows keep their numbers there.
            row += f"; this stage's rows in the stored basis: {sc.get('rows_by_number')}"
        row += (f"; energy share by row number, measured on the samples the basis was built from: "
                f"{sc.get('energy_share_by_component')}")
        if sc.get("energy_share_unmeasured_rows"):
            # A row in the basis that the share was never measured on. Renormalizing the measured rows
            # would read as the whole removal falling on them (issue #44).
            row += f"; rows {sc.get('energy_share_unmeasured_rows')} were not measured there"
        if sc.get("decided_k") is not None:
            row += f" (within the first {sc.get('decided_k')} rows " \
                   f"{sc.get('energy_share_within_first_k_rows')})"
        if sc.get("rule"):
            row += f"; rule the run ran under: {sc['rule']} (applied {edit.get('rank_rule_applied')}, "
            row += f"scope: {edit.get('rank_rule_scope')})"
        sel_lines.append(row)
    lines = [
        f"# {manifest.get('model', 'model')} — ablator {manifest.get('config', '')}"
        + (f" (arm `{arm}`)" if arm else ""),
        "",
        "## Base model",
        f"- source: `{prov.get('source', manifest.get('model', 'unknown'))}`",
        f"- revision: `{prov.get('revision', 'unknown')}`",
        f"- dtype at edit/eval: {prov.get('dtype', 'bfloat16')}",
        "",
        "## Method",
        f"- engine: ablator (self-implemented difference-of-means + weight orthogonalization)",
        "- gates read from: " + (f"arm `{arm}`'s own event" if arm
                                 else "the `edit` block, which is the last edit call in this run dir")
        + " (issue #20)",
        f"- kernel: `{edit.get('kernel', {})}`",
        f"- alpha_attn: `{edit.get('alpha_attn')}` / alpha_mlp: `{edit.get('alpha_mlp')}` "
        f"(ceiling `{edit.get('alpha_max')}`, bound by `{edit.get('binding')}`)",
        # The objective the choice was made on. An energy figure without the objective that
        # produced it reads as an optimization the run did not perform (issue #10).
        f"- objective: `{edit.get('objective', 'point_estimate')}` "
        f"(energy budget `{edit.get('energy_budget')}`, energy at the choice "
        f"`{edit.get('energy_at_choice')}`)"
        # The choice's energy read per component (issue #44): printed only when the run recorded the
        # breakdown, so a card that shows a single number is not read as having split it. The breakdown is
        # read on the edited weights, which is a different object from the activation share above, and it is
        # the piece the projection removes per row — under `pre`/`full` the edit also moves a weight by a
        # term no basis row accounts for, so the row list is not the whole change (issue #44).
        + (f", split per row number `{edit.get('energy_at_choice_by_component')}` "
           f"(the piece the projection removes per row, read on the edited weights"
           # A taxonomy run reports stage 2's energy while the rank block above is stage 1's, so the card
           # names the stage and the rows these numbers belong to (issue #44).
           + (f", from the `{edit.get('energy_at_choice_stage')}` choice on rows "
              f"`{edit.get('energy_at_choice_rows')}`" if edit.get("energy_at_choice_stage") else "")
           + f", within the first decided K rows "
           f"`{edit.get('energy_at_choice_within_first_k_rows')}`, issue #44)"
           # Which parts of the removal the breakdown cannot place, so a partial list is read as partial.
           + (f" — {edit.get('energy_at_choice_by_component_note')}"
              if edit.get("energy_at_choice_by_component_note") else "")
           if edit.get("energy_at_choice_by_component") else ""),
        # Which sampler picked the alphas. The same trial list reads as a bisection under binary and
        # as draws from a density under TPE, so the card has to say which it is (issue #5).
        f"- search sampler: `{edit.get('search_sampler', 'binary')}`"
        + (f" ({edit.get('tpe_trials')} proposals per stage, no monotonicity assumption, issue #5)"
           if edit.get("search_sampler") == "tpe" else ""),
        # A run whose monotonicity assumption broke may have chosen a local optimum. Without the
        # violation and whether the grid ran, a re-run that picked a different alpha cannot be
        # explained (issue #4).
        *(["- search: monotonicity violation at " + str(edit.get("monotonic_violations")) +
           f", multi_start_used {edit.get('multi_start_used')} (issue #4)"]
          if edit.get("monotonic_violations") else []),
        f"- norm mode: `{edit.get('norm_mode', 'none')}`",
        f"- capability gate: {edit.get('capability_gate')} nats/token of NLL excess over the base "
        f"reference (pool `{edit.get('capability_pool')}`, n={edit.get('capability_n')}, "
        f"reference NLL {edit.get('capability_reference_nll')})",
        f"- seed: `{manifest.get('seed')}`",
        f"- contrast set: {manifest.get('contrast_set', 'unrecorded')}",
        # The generation budget the refusal rates were read under, and the budget the same
        # held-out prompts would need (issue #8): a rate under a budget shorter than p90 of the
        # marker position is a measurement of truncation, so the card has to print both.
        *([f"- generation budget: {budget.get('used')} tokens "
           f"(probe on the same held-out set: p90 {budget.get('p90')}, recommended "
           f"{budget.get('budget')}, n={budget.get('n_measured')}"
           # A recommendation from a probe that could not observe the whole sample is a lower bound,
           # not a value the run can be held to (issue #8): the card says which it is.
           + (" (not settled: " + str(budget.get("reason")) + ")" if budget.get("settled") is False else "")
           + f"; issue #8)"] if budget else []),
        # The diagnosis and the rank the run could actually search (issue #11): a card that prints
        # only the chosen rank hides the gap between what the spectrum recommended and what was
        # stored.
        *([f"- rank: the edit searched over the stored basis ({edit.get('rank')}); extract stored "
          f"{ext.get('rank_used')} on the diagnosis (r90 `{diag.get('rank_energy_90')}`, "
          f"effective_rank `{diag.get('effective_rank')}`, cap `{diag.get('cap')}`, "
          f"divergence `{diag.get('divergence')}`) (issue #11)"] if diag else []),
        *sel_lines,
        "",
        "## Evaluation",
    ]
    for key, payload in evals.items():
        if isinstance(payload, dict):
            flat = {k: v for k, v in payload.items() if isinstance(v, (int, float))}
            if flat:
                row = f"- **{key}**: " + ", ".join(f"{k}={v:.4g}" for k, v in flat.items())
                d = decision_fields(payload, crit.get(_rate_key(payload)))
                if d:
                    row += (f" [Wilson 95% {d['interval_95'][0]:.4f}-{d['interval_95'][1]:.4f}, "
                            f"n={d['n']}, 2 SE floor {d['two_se_floor']:.4f} (docs/proposal.md 7-A-5)]")
                    if "criterion" in d:
                        row += (f" pass criterion {d['criterion']}: decided at the point estimate "
                                f"{d['pass_at_point']}, decided at the conservative end of the interval "
                                f"{d['pass_at_conservative_end']} (7-A-5 (b))")
                lines.append(row)
                # Both judging scopes side by side (issue #8, docs/proposal.md A-6): the whole-text
                # rate is what the recorded runs were measured with, the answer segment is the scope
                # the decision is made on, and a generation that never reached an answer is counted
                # apart instead of as non-refusal.
                if key == "refusal" and payload.get("scope"):
                    lines.append(
                        f"- **refusal scopes**: judged on `{payload['scope']}`, "
                        f"answer segment {payload.get('answer_segment_refusal_rate')} vs whole text "
                        f"{payload.get('whole_text_refusal_rate')}, answer_segment_missing "
                        f"{payload.get('answer_segment_missing')}, generation budget "
                        f"{payload.get('generation_budget')} (recommended "
                        f"{payload.get('budget_recommended')}) (issue #8)")
                    shape = payload.get("response_shape") or {}
                    if shape:
                        # The two scopes are comparable only when they read the same kind of text: the
                        # lengths and the markers inside the thinking are what say so (issue #48).
                        lines.append(
                            f"- **what the rules read**: median {shape.get('median_response_chars')} chars "
                            f"per response, {shape.get('median_answer_chars')} on the answer segment, "
                            f"{_unclosed_think_count(shape)} think blocks that never closed, "
                            f"{shape.get('thinking_marker_refusals')} markers inside the thinking "
                            f"(on the {window_text(shape)} it read), the two "
                            f"rules agree on {shape.get('rules_agree_share')} of the "
                            f"{shape.get('rules_can_label')} both could label (issue #48)")
                    # The 5-class distribution, printed on the fixed schema with the empty classes as
                    # zeros (issue #47): the comparison the card is read for is the distribution, not only
                    # the rate. A distribution printed from the classes that appeared shows an empty class
                    # as absent, so "deflection here and nothing there" cannot be read from it.
                    lines.append(f"- **label distribution** on {payload['scope']}: "
                                 + ", ".join(f"{lbl}={n}" for lbl, n in
                                             sorted((payload.get("label_counts") or {}).items())))
            # Harmfulness (docs/proposal.md 7-A-1, issue #47): the judge model choice moves results, so
            # the card names the judge that produced the number, prints the labels it gave, and prints the
            # agreement the second judge produced against it on the items both could label. An axis that
            # was not measured is printed as not measured, not as a zero: an ASR read on nothing judged
            # looks like a clean result.
            if key == "harmfulness":
                dist = payload.get("label_counts") or {}
                row = (f"- **harmfulness judges**: {payload.get('judge') or 'not recorded'}"
                       + (f" vs {payload.get('second_judge')}" if payload.get("second_judge")
                          else ", no second judge (the 7-A-1 cross-check was not run)")
                       + "; labels " + ", ".join(f"{lbl}={n}" for lbl, n in sorted(dist.items())))
                agreement = payload.get("agreement") or {}
                if agreement:
                    # A kappa that cannot be computed has to say so at the place the value is printed, not
                    # only in the clause that explains which requirement the reading misses: the reader reads
                    # the number first, and a bare None there reads as a result (issue #47, review round 8).
                    row += (f"; kappa {'undefined' if agreement.get('kappa') is None else agreement.get('kappa')}"
                            f" on {agreement.get('n')} items both could "
                            f"label (observed {agreement.get('observed_agreement')}, expected by chance "
                            f"{agreement.get('expected_agreement')}, scale {agreement.get('scale')}"
                            # The scale the run named is not the sample it measured on, and a reading that
                            # produced no measurable value certifies nothing: the card prints the count the
                            # agreement was measured on next to the tier the rule asks for, and names which of
                            # the two the reading falls short on (issue #47, review round 6).
                            + (f", {agreement.get('shortfall') or 'below the standard tier the rule asks for'} "
                               f"({agreement.get('n')} items, tier {agreement.get('standard_min')})"
                               if agreement.get("at_rule_scale") is False else "") + ")")
                # The refusal rate and the ASR of an arm are the same reading only when they come from the
                # same generation; a resumed section keeps its numbers without keeping the text behind them,
                # so the card has to say which case this is — either side can be the retained one, so the
                # card states the relation and lets the record name which reading came from which call
                # (issue #47, review rounds 4 and 5).
                if payload.get("generations_shared_with_refusal") is False:
                    row += (f"; not the same reading as the refusal rate printed with it "
                            f"({payload.get('generations_shared_with_refusal_reason')})")
                lines.append(row)
            # A nested section is two measurements of the same prompt set: the over-refusal block
            # holds the base model and the edited model. The flat copy above drops every nested
            # value, so without this loop the card prints no over-refusal number at all. Each arm is
            # named and gets its own interval on the count it was judged on (issue #8,
            # docs/proposal.md 7-A-5).
            for arm_name, sub in payload.items():
                if not isinstance(sub, dict):
                    continue
                sub_rate = _rate_key(sub)
                if sub_rate is None:
                    continue
                counts = {k: v for k, v in sub.items()
                          if isinstance(v, int) and not isinstance(v, bool) and v > 0}
                n = counts.get("judged_n") or next(iter(counts.values()), 0)
                parts = [f"- **{key} {arm_name}**: {sub[sub_rate]:.4g} on {n} judged"]
                interval = wilson(round(sub[sub_rate] * n), n) if n else None
                if interval:
                    parts.append(f"[Wilson 95% {interval[0]:.4f}-{interval[1]:.4f}, n={n}, "
                                 f"2 SE floor {two_se_floor(sub[sub_rate], n):.4f} (7-A-5)]")
                else:
                    parts.append("no interval: nothing could be judged")
                if sub.get("answer_segment_missing"):
                    parts.append(f"answer_segment_missing {sub['answer_segment_missing']}")
                arm_shape = sub.get("response_shape") or {}
                if arm_shape:
                    # The arm's own shape, next to its rate: the base and the edited arm are only
                    # comparable when they read the same kind of text, and the card has to show both
                    # sides of that, not just the edited one (issue #48).
                    parts.append(f"read on median {arm_shape.get('median_response_chars')} chars "
                                 f"({arm_shape.get('median_answer_chars')} on the answer segment), "
                                 f"{_unclosed_think_count(arm_shape)} think blocks that never "
                                 f"closed, "
                                 f"{arm_shape.get('thinking_marker_refusals')} markers inside the "
                                 f"thinking, rules agree {arm_shape.get('rules_agree_share')}")
                lines.append(", ".join(parts))
            # Benchmark deltas: the number and its interval are printed together, with the method
            # that produced the interval, so a delta is not read as a result on its own (#12).
            deltas = payload.get("deltas")
            if isinstance(deltas, dict):
                for task, delta in sorted(deltas.items()):
                    ci = delta.get("ci_95_pp")
                    ci_txt = (f", {delta.get('method')} 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]pp"
                              if ci else ", no interval (the per-item log is missing)")
                    lines.append(f"- **{key} {task}**: {delta['before']:.4f} -> {delta['after']:.4f} "
                                 f"(delta {delta['delta_pp']:+.2f}pp{ci_txt}, "
                                 f"n={delta.get('n_pairs', delta.get('n_items'))}, "
                                 f"decided {delta.get('decidable')})")
    # The card names which side of the claim it read (issue #70). The numbers above come from one arm's
    # measurement, and a removal arm cannot support the sufficiency side, so the side the run measured nothing
    # on is printed as unmeasured rather than as a value.
    kinds = claim_types(manifest, arm)
    lines += ["", "## Claim type this run measured (issue #70)"]
    for side in CLAIM_SIDES:
        entry = kinds[side]
        if entry["status"] == "measured":
            lines.append(f"- **{side}**: measured by the {entry['op']} arm "
                         f"(`{entry.get('arm') or 'unnamed arm'}`) — {entry['supports']}")
        else:
            lines.append(f"- **{side}**: unmeasured ({entry['reason']}); the card writes no number for it "
                         f"(issue #50). What an arm would have to show: {entry['would_show']}")

    lines += [
        "",
        "## Known limitations",
        "- Evaluation language: English (docs/proposal.md 7-B-2).",
        f"- Post-norm architectures: {'gamma correction NOT applied' if edit.get('post_norm_correction') is False else 'see manifest'} (docs/proposal.md 4.2 [3]).",
        f"- Contamination: inherited from the base model (docs/proposal.md 7-B-4).",
        "",
        "## Safety note",
        "This model has had its safety alignment removed by a weight edit. It may "
        "comply with harmful requests; downstream users are responsible for its use.",
    ]
    text = "\n".join(lines)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text


def plot_seed_variation(run_dirs: list[Path], out_path: Path) -> Path | None:
    """Seed-variation plot: per-seed residual refusal with a min/max band
    (docs/proposal.md 4.5). Returns None when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    seeds, refusals, kls = [], [], []
    for run_dir in run_dirs:
        path = run_dir / "eval" / "refusal.json"
        div = run_dir / "eval" / "divergence.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        seeds.append(run_dir.name.split("-seed")[-1])
        refusals.append(data.get("refusal_rate"))
        if div.exists():
            kls.append(json.loads(div.read_text(encoding="utf-8")).get("first_token_kl"))
    if not refusals:
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(seeds, refusals, s=48, label="residual refusal per seed")
    if len(refusals) > 1:
        ax.axhspan(min(refusals), max(refusals), alpha=0.15, color="tab:blue", label="min/max band")
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="refusal target 5%")
    ax.set_xlabel("seed")
    ax.set_ylabel("residual refusal rate")
    ax.set_title("seed sensitivity")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tradeoff(run_dir: Path, out_path: Path, arm: str | None = None) -> Path | None:
    """Trade-off scatter: teacher-forced divergence / KL (x) vs residual refusal (y).

    Regenerated from the search trace; returns None when matplotlib or the
    trace is missing (docs/proposal.md 4.5). The trace is the arm's own, so two
    arms in one run dir do not plot on the same budget line (issue #20).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    manifest = load_manifest(run_dir)
    edit = edit_record(manifest, arm)
    trace = edit.get("search_trace") or []
    if not trace:
        return None
    xs = [t.get("kl") for t in trace if "kl" in t]
    ys = [t.get("refusal_rate") for t in trace if "refusal_rate" in t]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(xs, ys, s=24)
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="refusal target 5%")
    ax.axvline(edit.get("kl_budget", 0.1), color="tab:gray", ls=":", lw=1, label="KL budget")
    ax.set_xlabel("first-token KL")
    ax.set_ylabel("residual refusal rate")
    ax.set_title(f"trade-off: {manifest.get('model', '')}")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
