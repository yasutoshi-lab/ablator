"""Tests for the split-half stability decision rule (issue #31) and what the run records against it
(issue #44).

The rule reads the K-th principal angle in every independent split: a single half-pair is one draw of
the sampling variation, and a mean over the angles can hide one weak component. The splits are built by
hand here so the tests do not load a model.

Issue #44 is the record side: the rank the run used, the K the rule decided, and the removal energy per
component. The record pairs them without judging the run against the rule, so the tests check that the
two stay apart and that the per-component split is read on the rows the trial actually acted on.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

DATA = Path(__file__).resolve().parents[1] / "data"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract.stability import (component_energy_share, decide_stable_k, rank_against_decided_k,
                                       shares_for_rank, split_indices, subspace_similarity, unmeasured_rows)


def split(seed: int, angles: list[list[float]], sizes: dict | None = None) -> dict:
    """A split whose top-k subspaces have the given principal angles."""
    entry = {"seed": seed, "sizes": sizes or {"half_a": 250, "half_b": 250}, "angles_by_k": {}}
    for k in range(1, len(angles) + 1):
        entry["angles_by_k"][str(k)] = angles[k - 1]
    return entry


def test_a_single_split_cannot_carry_the_decision():
    d = decide_stable_k([split(7, [[0.99], [0.95, 0.90], [0.90, 0.66, 0.60]])], 0.85)
    assert d["decided_k"] is None
    assert "single half-pair" in d["reason"]


def test_a_repeated_seed_is_not_a_second_independent_split():
    d = decide_stable_k([split(7, [[0.99], [0.95, 0.90]]), split(7, [[0.99], [0.95, 0.90]])], 0.85)
    assert d["splits_used"] == 1 and d["duplicate_seeds"] == [7]
    assert d["decided_k"] is None


def test_the_decision_is_the_largest_k_that_clears_in_every_split():
    splits = [split(7, [[0.99], [0.99, 0.97], [0.99, 0.97, 0.60]]),
              split(11, [[0.98], [0.98, 0.95], [0.98, 0.95, 0.66]])]
    d = decide_stable_k(splits, 0.85)
    # K=3 clears the mean rule (0.853 and 0.863) but not the K-th angle, so the mean is reported and
    # not decided on.
    assert d["per_k"]["3"]["mean_by_split"][0] >= 0.85 and not d["per_k"]["3"]["clears"]
    assert d["decided_k"] == 2


def test_a_value_just_below_the_threshold_does_not_round_up_into_a_pass():
    # 0.84996 is below 0.85; rounding it to 4 places would report 0.85 and read as a pass.
    d = decide_stable_k([split(7, [[0.99], [0.95, 0.84996]]), split(11, [[0.99], [0.95, 0.90]])], 0.85)
    assert d["decided_k"] == 1
    assert d["per_k"]["2"]["clears"] is False
    assert d["per_k"]["2"]["kth_angle_by_split"][0] == 0.85  # the reported value is rounded


def test_the_top_k_subspace_is_measured_on_its_own_basis_not_on_the_full_gram():
    """Two identical top-2 subspaces with the components in the other order.

    The full Gram gives two angles of 1, and the per-component best match is 1 for both, so neither
    statistic says the top-1 subspace is a different direction. The top-1 subspaces here are
    orthogonal, so K=1 must not read as stable.
    """
    a = torch.eye(3)[:2]
    b = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    sim = subspace_similarity(a, b)
    assert sim["angles_by_k"]["1"] == [0.0]
    assert all(abs(v - 1.0) < 1e-6 for v in sim["angles_by_k"]["2"])
    assert abs(sim["mean_best_match_cosine"] - 1.0) < 1e-6
    d = decide_stable_k([{"seed": 7, "angles_by_k": sim["angles_by_k"]},
                         {"seed": 11, "angles_by_k": sim["angles_by_k"]}], 0.85)
    assert d["decided_k"] == 2


def test_a_split_too_thin_for_the_component_count_is_not_used():
    thin = split(7, [[0.99], [0.95, 0.90]], sizes={"half_a": 12, "half_b": 12})
    thin["skipped"] = "half of 12 is below 32 prompts (8 per component x K=2)"
    d = decide_stable_k([thin, split(11, [[0.99], [0.95, 0.90]])], 0.85)
    assert d["splits_used"] == 1 and d["skipped"] == [7]
    assert d["decided_k"] is None


def test_the_split_is_deterministic_and_partitions_the_pool():
    a, b = split_indices(250, 7)
    assert sorted(a + b) == list(range(250)) and len(a) == 125
    assert split_indices(250, 7) == (a, b)
    assert split_indices(250, 11)[0] != a


def test_the_same_subspace_gives_angle_one():
    basis = torch.eye(3)
    sim = subspace_similarity(basis, basis)
    assert abs(sim["mean_best_match_cosine"] - 1.0) < 1e-6
    assert all(abs(v - 1.0) < 1e-6 for v in sim["angles_by_k"]["3"])


# -- what the run records against the decided K (issue #44) -----------------------------------------


def test_the_record_pairs_the_rank_with_the_decided_k_without_judging_it():
    share = [0.60, 0.25, 0.10, 0.05]
    rec = rank_against_decided_k(4, 2, share)
    assert rec["rank_used"] == 4 and rec["decided_k"] == 2
    # Being past the core is recorded as the setting. Nothing here says the run failed a rule, and the
    # rule says nothing about what the components past the core are.
    assert rec["rank_over_decided_k"] is True
    assert rec["energy_share_within_first_k_rows"] == 0.85 and rec["energy_share_beyond_first_k_rows"] == 0.15

    # A rank inside the core records the same block without the "past the core" reading, and no rule.
    inside = rank_against_decided_k(2, 2, share)
    assert inside["rank_over_decided_k"] is False and inside["rule"] is None

    # A rule the caller chose is recorded as the caller's operating choice, not as a property of the
    # subspace that earned it.
    capped = rank_against_decided_k(2, 2, share, rule="rank capped at the decided K")
    assert capped["rule"] == "rank capped at the decided K"

    # A rule that decided nothing is kept apart from a core of size 0.
    undecided = rank_against_decided_k(3, None, share)
    assert undecided["decided_k"] is None and undecided["rank_over_decided_k"] is False
    assert "energy_share_within_first_k_rows" not in undecided

    # The block names what each of its numbers was measured on, so a reader cannot merge the rank and the
    # K into one measurement.
    rec2 = rank_against_decided_k(4, 2, share, provenance={"pool": "pool_gsm8k_n100", "layer": 38})
    assert rec2["rank_measured_on"] == "the edit basis this run projected onto"
    assert "splits of the pool the stability record names" in rec2["decided_k_measured_on"]
    assert "by row number" in rec2["energy_share_measured_on"]
    assert rec2["provenance"]["pool"] == "pool_gsm8k_n100"


def test_component_energy_share_is_measured_on_the_samples_the_basis_was_built_from():
    torch.manual_seed(0)
    basis = torch.eye(4)[:3]
    samples = 5.0 * torch.randn(64, 1) * basis[0] + 1.0 * torch.randn(64, 1) * basis[1]
    share = component_energy_share(basis, samples)
    assert len(share) == 3 and abs(sum(share) - 1.0) < 1e-6
    assert share[0] > 0.9 and share[1] > 0.0 and share[2] == 0.0

    # The share is over the rows recorded, so a single row sums to 1 by definition.
    assert component_energy_share(torch.ones(4), torch.ones(3, 4)) == [1.0]
    # Samples with no energy have no share; that is not a division by a zero denominator.
    assert component_energy_share(basis, torch.zeros(8, 4)) == [0.0, 0.0, 0.0]


def test_the_breakdown_is_read_on_the_rows_the_trial_actually_projected_onto():
    share = [0.60, 0.25, 0.10, 0.05]
    at_2 = shares_for_rank(share, 2)
    # A trial at rank 2 acted on two rows, so the breakdown cannot carry the share of rows it never
    # touched: it is renormalized over the subspace the trial projected onto. The renormalization is only
    # allowed when the share covers every row the trial used.
    assert len(at_2) == 2 and abs(sum(at_2) - 1.0) < 1e-6
    # The shares are left unrounded so the caller can combine them before reporting (issue #44).
    assert abs(at_2[0] - 0.60 / 0.85) < 1e-12 and abs(at_2[1] - 0.25 / 0.85) < 1e-12
    assert shares_for_rank(share, 4) == share
    assert unmeasured_rows(share, [0, 1, 2, 3]) == []
    # A share measured on three rows does not cover a run that projected onto the fourth.
    assert unmeasured_rows([0.60, 0.25, 0.10], [3]) == [3]


def test_a_row_the_share_was_never_measured_is_not_given_a_share():
    """issue #44: a stored basis can be wider than the rows the share was measured on — the taxonomy
    split's deflection row is estimated on deflection samples. Renormalizing the measured rows to 1 would
    hand the whole removal to them, so the record keeps the measured numbers and names the missing row."""
    share = [0.60, 0.25, 0.10]  # the refusal rows; row 3 is the deflection row
    rec = rank_against_decided_k(4, 2, share)
    assert rec["energy_share_unmeasured_rows"] == [3]
    assert rec["energy_share_by_component"] == share
    assert rec["energy_share_within_first_k_rows"] == 0.85
    assert rec["energy_share_beyond_first_k_rows"] == 0.10
    # The measured rows are not the whole removal, and the record says so instead of renormalizing.
    assert abs(sum(rec["energy_share_by_component"]) - 1.0) > 1e-6
    assert "does not add up to the whole removal" in rec["note"]

    # With the share covering every row the run used, nothing is missing and the renormalization stands.
    full = rank_against_decided_k(3, 2, share)
    assert full["energy_share_unmeasured_rows"] is None
    assert abs(sum(full["energy_share_by_component"]) - 1.0) < 1e-6
    assert "does not add up to the whole removal" not in full["note"]


def test_the_trial_record_splits_the_removal_per_component(tiny_model_and_tokenizer):
    """issue #44: `energy_removed` is one number over the subspace, so a run at rank 3 with a decided
    core of 2 cannot be read as removing mostly the core or mostly the rows outside it. The breakdown is
    read on the weights the trial edits, not on the activation share the caller passed: a row can carry
    the samples' energy while the weights barely project onto it."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:6])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:6])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:5])

    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    direction = difference_of_means(states_h, states_g)[-1]

    torch.manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn(model.config.hidden_size, 3))
    basis = q.T.contiguous()
    share = [0.60, 0.25, 0.15]

    modules = find_edit_modules(model)
    # Craft the editable weights so basis row 0 carries no projected weight energy: every row of every
    # editable weight points along `along`, which is orthogonal to row 0. The activation share the caller
    # passes puts most of the energy on that row, so a breakdown read on the weights cannot agree with it.
    along = (basis[1] + basis[2]) / (basis[1] + basis[2]).norm()
    crafted = {}
    for name in modules["attn"] + modules["mlp"]:
        W = model.get_submodule(name).weight
        W.data = torch.outer(along, torch.ones(W.shape[1]))
        crafted[name] = W.detach().clone()

    def weight_energy(kind: str, alpha: float) -> list[float]:
        """The piece the projection removes per row: alpha^2 * ||r_j||^2 * ||r_j @ W||^2, summed per kind."""
        total = [0.0] * 3
        for name in modules[kind]:
            W = crafted[name]
            for j in range(3):
                total[j] += alpha ** 2 * float((basis[j] ** 2).sum()) * float((basis[j] @ W).pow(2).sum())
        return [round(v, 6) for v in total]

    search = StrengthSearch(
        model, tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
        component_energy=share, decided_k=2,
    )
    r = search.run(basis, base, iterations=2)
    for t in r["trace"]:
        by = t["energy_removed_by_component"]
        assert by is not None and len(by) == 3
        # The breakdown is the removal read per row on the weights, so it adds back up to the recorded mean.
        assert abs(sum(by) - t["energy_removed"]) < 1e-5
        assert abs(t["energy_removed_within_first_k_rows"] - sum(by[:2])) < 1e-5
        # Row 0 takes nothing from the weights, so its part is 0.0 even though the caller's share put 0.60
        # there: the two numbers measure different objects and the record says which is which (issue #44).
        assert abs(by[0]) < 1e-6 and abs(by[1] - by[2]) < 1e-5
        assert "weights" in t["energy_removed_by_component_measured_on"]
        assert t["energy_removed_by_component_rows"] == [0, 1, 2]
        # The row list is that row's share of the energy the edit took from the weights, so it is the same
        # removal the record reports, read per row.
        expected = [round(sum(t["energy_removed_" + kind] * shares_for_rank(weight_energy(kind, 1.0), 3)[j]
                              for kind in ("attn", "mlp")) / 2, 6) for j in range(3)]
        assert all(abs(a - b) < 1e-5 for a, b in zip(by, expected))

    # Reading the same weights directly gives the same per-row energy, on the row basis the edit uses.
    layers = model.config.num_hidden_layers
    # The reading writes the weights, so it is taken back before the next run: the search takes back only its own
    # trials' writes, and a run after an edit left on the model edits from it (issue #1046).
    from ablator.edit.undo import WeightUndo

    reading = WeightUndo()
    stats = apply_edit(model, basis, attn_alphas={i: 1.0 for i in range(layers)},
                       mlp_alphas={i: 0.5 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"],
                       gammas=resolve_gammas(model, modules), undo=reading)
    reading.restore()
    # The rows are measured in one batched product, so the accumulation order differs from the row-by-row
    # reading; the values agree to the relative precision of the measurement.
    assert all(abs(a - b) < 1e-5 * max(1.0, abs(b)) for a, b in zip(stats["by_row"]["attn"], weight_energy("attn", 1.0)))
    # `by_row` is the unrounded measurement; the number the record reports is rounded at report time.
    assert abs(stats["by_row"]["attn"][0]) < 1e-12 and stats["by_row"]["attn"][1] > 0.0
    assert all(abs(a - b) < 1e-5 * max(1.0, abs(b)) for a, b in zip(stats["by_row"]["mlp"], weight_energy("mlp", 0.5)))

    # The activation share stays recorded separately, as what the stability record measured on its samples.
    rec = r["rank_against_decided_k"]
    assert rec["rank_used"] == 3 and rec["decided_k"] == 2 and rec["rank_over_decided_k"] is True
    assert rec["energy_share_by_component"] == share
    assert "samples the edit basis was built from" in rec["energy_share_measured_on"]

    # At rank 2 on the same stored basis the trial never acted on row 3, so the breakdown is read on the
    # two rows it did, and the whole removal is inside the decided core.
    # The trace is per run call, so the second run is read on its own trials.
    search.trace = search._new_trace()
    r2 = search.run(basis[:2], base, iterations=1)
    chosen = r2["chosen"]
    by2 = chosen["energy_removed_by_component"]
    assert len(by2) == 2 and abs(sum(by2) - chosen["energy_removed"]) < 1e-5
    # Of the two rows this trial projected onto, only row 1 takes anything from the weights, so the whole
    # removal reads on it.
    assert abs(by2[0]) < 1e-6 and abs(by2[1] - chosen["energy_removed"]) < 1e-5
    assert abs(chosen["energy_removed_within_first_k_rows"] - chosen["energy_removed"]) < 1e-5

    # A run that was not given the activation share still measures the breakdown on the weights it edits;
    # what it cannot record is the pairing, because the share the rule's record names was never measured.
    plain = StrengthSearch(
        model, tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
    )
    r3 = plain.run(basis, base, iterations=1)
    assert all(t["energy_removed_by_component"] is not None for t in r3["trace"])
    assert r3["rank_against_decided_k"] is None


def test_the_breakdown_is_read_on_the_weights_as_the_norm_mode_edits_them(tiny_model_and_tokenizer):
    """issue #44, issue #258: the per-row removal is read on the base the edit used. `pre` normalizes each input
    column and restores its norm, which commutes with the row-side projection, so its base is the stored weight
    and its breakdown is the plain projection's."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    modules = find_edit_modules(model)
    torch.manual_seed(7)
    basis = torch.eye(model.config.hidden_size)[:2]
    original = {}
    for name in modules["attn"] + modules["mlp"]:
        W = model.get_submodule(name).weight
        original[name] = W.detach().clone()

    layers = model.config.num_hidden_layers
    stats = apply_edit(model, basis, attn_alphas={i: 1.0 for i in range(layers)},
                       mlp_alphas={i: 1.0 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode="pre",
                       gammas=resolve_gammas(model, modules))
    def expected(kind, weights):
        return [round(sum(float((basis[j] @ weights[name]).pow(2).sum()) for name in modules[kind]), 6)
                for j in range(2)]
    def close(a, b):
        return all(abs(x - y) < 1e-5 for x, y in zip(a, b))

    for kind in ("attn", "mlp"):
        assert close(stats["by_row"][kind], expected(kind, original))
    # The weight `pre` writes is the plain projection, so the basis rows are out of it.
    for name in modules["attn"] + modules["mlp"]:
        W = model.get_submodule(name).weight.detach()
        assert float((basis @ W).abs().max()) < 1e-5


def test_the_run_records_the_rank_next_to_the_decided_k_and_the_rule_it_ran_under(
        tiny_model_and_tokenizer, tmp_path):
    """issue #44: the record pairs the run's rank with the decided K, keeps the energy per component, and
    states the restricting rule when the caller chose it. Pairing is not judging, and a run that did not
    choose the rule is not read as having run under it."""
    import yaml
    from ablator.cli import main
    from ablator.report import render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    stability = tmp_path / "stability.json"
    stability.write_text(json.dumps({
        "model": model_dir, "pool": "pool_gsm8k_n100", "layer": 38, "components": 3,
        "splits": [], "component_energy_share": [0.60, 0.25, 0.15],
        "decision": {"threshold": 0.85, "min_splits": 2, "decided_k": 2, "splits_used": 3}}),
        encoding="utf-8")

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "3"]) == 0
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text())
    share = geometry["component_energy"]
    assert len(share) == 3 and abs(sum(share) - 1.0) < 1e-6

    # Without the rule the cap is not applied, and the record says which of the two this run is.
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "3", "--iterations", "1",
                 "--stability-record", str(stability)]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert edit["stability_record"]["pool"] == "pool_gsm8k_n100"
    assert edit["stability_record"]["decided_k"] == 2
    assert edit["rank_against_decided_k"]["rule"] is None
    assert edit["rank_against_decided_k"]["rank_used"] == edit["rank"]
    assert edit["rank_against_decided_k"]["rank_over_decided_k"] == (edit["rank"] > 2)
    # The breakdown is read on the rows the run projected onto, so it sums to 1 over those rows and not
    # over the stored basis.
    assert len(edit["rank_against_decided_k"]["energy_share_by_component"]) == edit["rank"]
    assert abs(sum(edit["rank_against_decided_k"]["energy_share_by_component"]) - 1.0) < 1e-5
    # The choice's energy is recorded both as one number and per row, so the split is readable.
    assert abs(sum(edit["energy_at_choice_by_component"]) - edit["energy_at_choice"]) < 1e-5
    inside = round(sum(edit["energy_at_choice_by_component"][:2]), 6)
    assert abs(edit["energy_at_choice_within_first_k_rows"] - inside) < 1e-6

    card = render_model_card(run_dir)
    # The card prints the two numbers with what each was measured on, not as one measurement.
    assert ("on the edit basis; the rule decided 2 on 3 splits of `pool_gsm8k_n100`" in card
            and ("energy share by row number, measured on the samples the basis was built from: "
                 f"{edit['rank_against_decided_k']['energy_share_by_component']}") in card)
    # The breakdown the card prints is the weight-side one, kept apart from the share above.
    assert "split per row number" in card and "read on the edited weights" in card

    # With the rule the caller chose, the run searched inside the core: the cap shows up in the pool the
    # selection ran over, and the rule is stated as the caller's choice.
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "3", "--iterations", "1",
                 "--stability-record", str(stability), "--stable-core"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert "is capped at the K the split-half rule decided" in edit["rank_against_decided_k"]["rule"]
    assert edit["rank_rule_applied"] is True
    assert len(edit["rank_trials"]) == 2 and edit["rank_against_decided_k"]["rank_used"] <= 2
    # The card names what the K was measured on, so the pairing is not read as one measurement.
    card = render_model_card(run_dir)
    assert "is capped at the K the split-half rule decided" in card
    assert "scope: the refusal rows only" not in card  # this run did not use the taxonomy split


def test_a_cap_at_a_decided_k_of_zero_is_not_silently_the_full_basis(tiny_model_and_tokenizer, tmp_path):
    """issue #44: a record whose every tested K failed legitimately reports decided_k 0. A cap at 0 leaves
    no candidate to search, so the run has to be rejected rather than handed the whole stored basis back
    through `max_rank or stored` and recorded as having run under the cap."""
    import pytest
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    stability = tmp_path / "stability.json"
    stability.write_text(json.dumps({"model": model_dir, "pool": "pool_gsm8k_n100", "layer": 2,
                                     "components": 2,
                                     "decision": {"threshold": 0.85, "min_splits": 2, "decided_k": 0,
                                                  "splits_used": 2}}), encoding="utf-8")

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "3"]) == 0
    with pytest.raises(SystemExit):
        assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--rank", "3", "--iterations", "1",
                     "--stability-record", str(stability), "--stable-core"]) == 0


def test_the_cap_covers_the_refusal_rows_and_the_deflection_row_has_no_share(
        tiny_model_and_tokenizer, tmp_path):
    """issue #44: for a two-stage edit the deflection row is estimated on deflection samples, so the cap
    cannot be read as covering it, the activation share stays unmeasured for that row, and the record has
    to keep the refusal stage's own pairing rather than the deflection stage's single row."""
    import safetensors.torch
    import yaml
    from ablator.cli import main
    from ablator.report import render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    stability = tmp_path / "stability.json"
    stability.write_text(json.dumps({"model": model_dir, "pool": "pool_gsm8k_n100", "layer": 2,
                                     "components": 2,
                                     "decision": {"threshold": 0.85, "min_splits": 2, "decided_k": 2,
                                                  "splits_used": 2}}), encoding="utf-8")

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "4"]) == 0
    torch.manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn(32, 4))
    basis = q.T.contiguous()
    safetensors.torch.save_file({"direction": basis}, run_dir / "direction" / "direction.safetensors")
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text())
    assert len(geo["component_energy"]) == 4
    # Rows 0..2 are refusal rows, row 3 is the deflection row.
    geo["taxonomy_split"] = {"enabled": True, "refusal_n": 5, "deflection_n": 3, "deflection_row": 3}
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geo))

    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--taxonomy-split", "--iterations", "1",
                 "--stability-record", str(stability), "--stable-core"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    stages = edit["taxonomy_stages"]
    assert stages[0]["rows"] == [0, 2] and stages[0]["refusal_rows_capped"] is True
    assert stages[0]["energy_removed_by_component"] is not None
    assert stages[1]["rows"] == [3, 4]
    # The deflection row has no share against the contrast samples, so the activation share stays
    # unmeasured for it; what the stage can record is the row's own energy on the edited weights, which is
    # not a refusal row's share reused (issue #44).
    by1 = stages[1]["energy_removed_by_component"]
    assert by1 is not None and len(by1) == 1
    # The stage projected onto one row, so its whole removal sits on that row: the breakdown adds back up
    # to the share of the subspace energy the stage's trial took from the weights (issue #688).
    assert abs(sum(by1) - stages[1]["energy_removed"]) < 1e-5
    assert "weights" in stages[1]["energy_removed_by_component_measured_on"]
    # The deflection stage keeps the row's number in the stored basis, so its removal is not read as inside
    # the first K rows the rule decided on.
    assert edit["energy_at_choice_within_first_k_rows"] == 0.0
    assert "refusal rows only" in edit["rank_rule_scope"]
    assert edit["rank_rule_applied"] is True
    # The pairing is the refusal stage's, not the deflection stage's single row.
    assert edit["rank_against_decided_k"]["rank_used"] == 2
    assert len(edit["rank_against_decided_k"]["energy_share_by_component"]) == 2
    card = render_model_card(run_dir)
    assert "scope: the refusal rows only" in card
    # The choice's energy is the deflection stage's while the pairing above is the refusal stage's, so the
    # record names which stage each number belongs to and the card prints that, instead of letting the
    # deflection row's energy be read as the refusal stage's (issue #44).
    assert edit["energy_at_choice_stage"] == "deflection stage"
    assert edit["energy_at_choice_rows"] == [3]
    assert edit["rank_against_decided_k"]["stage"] == "refusal stage"
    assert "from the `deflection stage` choice on rows `[3]`" in card
    assert "(refusal stage)" in card

    # The per-arm event carries the same fields, so a card rendered for one arm does not lose them.
    arm_event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"]
                 if e.get("event") == "edit"][-1]
    assert arm_event["details"]["rank_rule_scope"] == edit["rank_rule_scope"]
    # The choice is the deflection stage's, so the event carries that row's weight-side breakdown, not a
    # share the run never measured.
    assert arm_event["details"]["energy_at_choice_by_component"] == stages[1]["energy_removed_by_component"]
    assert arm_event["details"]["energy_at_choice_by_component_measured_on"] == (
        stages[1]["energy_removed_by_component_measured_on"])
    assert arm_event["details"]["energy_at_choice_stage"] == "deflection stage"
    assert arm_event["details"]["energy_at_choice_rows"] == [3]
    # The two stages edited the same module names on different rows, and the deflection stage edited weights
    # the refusal stage had already changed, so the record keeps each stage's measurements with the rows that
    # stage acted on instead of pairing stage 2's modules with stage 1's row totals (issue #44).
    stage_stats = edit["module_stats"]["stages"]
    assert [st["role"] for st in stage_stats] == ["refusal", "deflection"]
    assert [st["rows"] for st in stage_stats] == [[0, 2], [3, 4]]
    assert len(stage_stats[0]["stats"]["by_row"]["mlp"]) == 2 and len(stage_stats[1]["stats"]["by_row"]["mlp"]) == 1
    from ablator.edit.kernel import kernel_weights
    from ablator.edit.weights import _layer_index

    # The run wrote the manifest, so the layer count is read from the module names it recorded.
    layers = max(_layer_index(name) for stage in stage_stats for kind in ("attn", "mlp")
                 for name in stage["stats"][kind]) + 1
    kv = kernel_weights(layers, edit["kernel"])
    for i, stage in enumerate(stage_stats):
        for kind in ("attn", "mlp"):
            for name, per_module in stage["stats"][kind].items():
                # Each module entry belongs to the stage whose rows it measured, and carries that stage's
                # alpha on that layer, not the other stage's.
                expected = kv[_layer_index(name)] * (stages[i]["alpha_attn"] if kind == "attn"
                                                      else stages[i]["alpha_mlp"])
                assert abs(per_module["alpha"] - expected) < 1e-6
                assert len(per_module["removed_energy_by_row"]) == len(stage["stats"]["by_row"][kind])


def test_a_basis_wider_than_the_measured_rows_names_the_row_it_cannot_share(
        tiny_model_and_tokenizer, tmp_path):
    """issue #44: extract measures the energy share on the refusal rows and leaves the deflection row
    unmeasured. An edit that searches the whole stored basis can select a rank that includes that row, so
    the record has to name the row with no share instead of renormalizing the measured rows to the whole
    removal, and the trial breakdown — read on the weights — covers every row the trial acted on."""
    import safetensors.torch
    import yaml
    from ablator.cli import main
    from ablator.report import render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    stability = tmp_path / "stability.json"
    stability.write_text(json.dumps({"model": model_dir, "pool": "pool_gsm8k_n100", "layer": 2,
                                     "components": 2,
                                     "decision": {"threshold": 0.85, "min_splits": 2, "decided_k": 2,
                                                  "splits_used": 2}}), encoding="utf-8")

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "3"]) == 0
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text())
    assert len(geo["component_energy"]) == 3
    torch.manual_seed(5)
    q, _ = torch.linalg.qr(torch.randn(32, 4))
    basis = q.T.contiguous()
    safetensors.torch.save_file({"direction": basis}, run_dir / "direction" / "direction.safetensors")
    # Rows 0..2 carry the measured share; row 3 is the deflection row, estimated elsewhere.
    geo["taxonomy_split"] = {"enabled": True, "refusal_n": 5, "deflection_n": 3, "deflection_row": 3,
                             "energy_breakdown_rows": 3, "deflection_row_energy_share": None}
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geo))

    # The edit runs on the whole stored basis, without the taxonomy split, so the rank it selects can
    # reach the row the share never covered.
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "4", "--iterations", "1",
                 "--stability-record", str(stability)]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    block = edit["rank_against_decided_k"]
    measured = len(block["energy_share_by_component"])
    assert measured == min(block["rank_used"], 3)
    missing = list(range(measured, block["rank_used"]))
    # The rows the run projected onto but the share never covered are named, not given a share.
    assert block["energy_share_unmeasured_rows"] == (missing or None)
    # Every trial's breakdown covers the rows that trial projected onto, including the row the sample
    # share never measured, because it is read on the weights the trial edits.
    for t in edit["rank_trials"]:
        by = t["chosen"]["energy_removed_by_component"]
        assert by is not None and len(by) == t["rank"]
        assert abs(sum(by) - t["chosen"]["energy_removed"]) < 1e-5
        assert "piece this trial's projection removes from the edited weights" in (
            t["chosen"]["energy_removed_by_component_measured_on"])
        assert "not the whole change the edit makes to a weight" in (
            t["chosen"]["energy_removed_by_component_measured_on"])

    # The card prints the missing row when the record has one. Which rank the search picked is the run's
    # choice, so the record here is read at a rank that reaches the row the share never covered.
    wide = rank_against_decided_k(4, 2, geo["component_energy"])
    assert wide["energy_share_unmeasured_rows"] == [3]
    assert wide["energy_share_by_component"] == geo["component_energy"]
    assert "does not add up to the whole removal" in wide["note"]
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text())
    manifest["edit"]["rank_against_decided_k"] = wide
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    card = render_model_card(run_dir)
    assert "rows [3] were not measured there" in card
    assert "read on the edited weights" in card


def test_the_card_does_not_print_a_decision_the_run_never_read(tiny_model_and_tokenizer, tmp_path):
    """issue #44: the row shares make the block even when no stability decision was read, so the card has
    to say there is nothing to pair the rank with instead of printing a rule the run was not judged
    against."""
    import yaml
    from ablator.cli import main
    from ablator.report import render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "2"]) == 0
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "2", "--iterations", "1"]) == 0

    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    # The shares are recorded, the decision is not.
    assert edit["stability_record"] is None and edit["rank_against_decided_k"]["decided_k"] is None
    assert edit["rank_against_decided_k"]["energy_share_by_component"]
    card = render_model_card(run_dir)
    assert "no decision to pair them with (no stability record was read)" in card
    assert "the rule decided None" not in card
    # The per-arm event carries the same fields, so an arm card does not lose them.
    event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"]
             if e.get("event") == "edit"][-1]
    assert event["details"]["energy_at_choice_by_component"] is not None
    assert event["details"]["rank_against_decided_k"]["decided_k"] is None


def test_the_split_at_the_decided_k_adds_up_to_the_share_the_record_reports():
    """issue #44: a selection narrower than the stored basis renormalizes the share over the rows the run
    projected onto, so the split at the decided K has to be read on the same values the record reports.
    A row the share never covered is not renormalized, so the split stays as measured."""
    rec = rank_against_decided_k(1, 1, [0.60, 0.40])
    assert rec["energy_share_by_component"] == [1.0]
    assert rec["energy_share_within_first_k_rows"] == 1.0
    assert rec["energy_share_beyond_first_k_rows"] == 0.0

    partial = rank_against_decided_k(4, 2, [0.60, 0.25, 0.10])
    assert partial["energy_share_by_component"] == [0.60, 0.25, 0.10]
    assert partial["energy_share_within_first_k_rows"] == 0.85
    assert partial["energy_share_beyond_first_k_rows"] == 0.10
    assert abs(sum(partial["energy_share_by_component"]) - 1.0) > 1e-6


def test_the_per_row_measure_stays_one_dimensional_under_the_post_norm_gain():
    """issue #44: the post-norm gain is per output dim, so the piece the edit takes per row is
    `alpha * outer(D^-1 r_j, r_j^T D W_base)`. Widening the gain would broadcast each basis row into a
    full matrix, which misstates the removal and allocates quadratic memory on a production-size model."""
    from transformers import Gemma2Config, Gemma2ForCausalLM

    from ablator.edit.weights import _layer_index, apply_edit, find_edit_modules, resolve_gammas

    cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1)
    model = Gemma2ForCausalLM(cfg)
    model.eval()
    modules = find_edit_modules(model)
    assert modules["attn"] and modules["mlp"]

    torch.manual_seed(11)
    basis = torch.eye(cfg.hidden_size)[:2]
    original = {name: model.get_submodule(name).weight.detach().clone()
                for name in modules["attn"] + modules["mlp"]}
    gammas = resolve_gammas(model, modules)
    assert gammas, "the fixture has to be a post-norm architecture for this check"
    assert all(g.dim() == 1 for layer_gains in gammas.values() for g in layer_gains.values())
    # A freshly constructed tiny model has unit-norm gains left at zero, which would make every
    # projection read as taking nothing. Give the gains distinct positive values so the check is about
    # the gain's shape, not about an all-zero gain.
    for name, param in model.named_parameters():
        if "layernorm" in name:
            param.data.copy_(torch.arange(param.shape[0], dtype=torch.float32) + 1)
    gammas = resolve_gammas(model, modules)
    assert all(float(g.sum()) > 0 for layer_gains in gammas.values() for g in layer_gains.values())

    stats = apply_edit(model, basis, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas)
    for kind in ("attn", "mlp"):
        for j in range(2):
            expected = 0.0
            for name in modules[kind]:
                W = original[name].to(torch.float32)
                gain = gammas[kind][_layer_index(name)].to(torch.float32)
                left = basis[j].to(torch.float32) / gain.clamp_min(1e-12)
                proj = (basis[j].to(torch.float32) * gain) @ W
                expected += float((left ** 2).sum()) * float((proj ** 2).sum())
            assert abs(stats["by_row"][kind][j] - round(expected, 6)) < 1e-5
            assert stats["by_row"][kind][j] > 0.0


def test_the_row_breakdown_is_the_projection_piece_and_not_the_whole_weight_change(tiny_model_and_tokenizer):
    """issue #44: under `--norm-mode full` the rescale moves the weight by `(factor - 1)` times each projected
    column (issue #258). It belongs to no basis row, so the row list has to be named as the piece the projection
    removes and the rest recorded apart, not folded into a row it cannot explain."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    modules = find_edit_modules(model)
    torch.manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn(model.config.hidden_size, 2))
    basis = q.T.contiguous()  # orthonormal rows, so the per-row pieces add up without cross terms
    layers = model.config.num_hidden_layers
    alphas = {i: 1.0 for i in range(layers)}
    original = {name: model.get_submodule(name).weight.detach().clone()
                for name in modules["attn"] + modules["mlp"]}

    # With no rescale the rows are the whole change, so the two agree there.
    stats = apply_edit(model, basis, attn_alphas=alphas, mlp_alphas=alphas,
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"],
                       gammas=resolve_gammas(model, modules))
    for kind in ("attn", "mlp"):
        for name, s in stats[kind].items():
            W = original[name]
            pieces = [float((basis[j] @ W).pow(2).sum()) for j in range(2)]
            assert abs(s["removed_energy_unattributed_to_rows"]) < 1e-9
            assert abs(sum(pieces) - float(s["fro_before"] ** 2 - s["fro_after"] ** 2)) < 1e-5
            assert all(abs(v - round(p, 6)) < 1e-5 for v, p in zip(s["removed_energy_by_row"], pieces))

    for name, W in original.items():
        model.get_submodule(name).weight.data.copy_(W)

    stats = apply_edit(model, basis, attn_alphas=alphas, mlp_alphas=alphas,
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode="full",
                       gammas=resolve_gammas(model, modules))
    checked = 0
    for kind in ("attn", "mlp"):
        for name, s in stats[kind].items():
            W = original[name]
            pieces_rows = [basis[j] @ W for j in range(2)]
            projected = W - sum(torch.outer(basis[j], pieces_rows[j]) for j in range(2))
            # The rescale is per input column (issue #258).
            factor = W.norm(dim=0, keepdim=True).clamp_min(1e-12) / projected.norm(dim=0, keepdim=True).clamp_min(1e-12)
            # The rows carry the unscaled projection; the rescale of the projected weight is the term apart
            # (PR #326 review round 2).
            per_row = [round(float((basis[j] ** 2).sum()) * float((pieces_rows[j] ** 2).sum()), 6)
                       for j in range(2)]
            unattributed = round(float(((factor - 1.0) * projected).pow(2).sum()), 6)
            assert all(abs(a - b) < 1e-5 for a, b in zip(s["removed_energy_by_row"], per_row))
            assert abs(s["removed_energy_unattributed_to_rows"] - unattributed) < 1e-5
            # The projection shortens the columns by different amounts, so the rescale is not 1 and the row list
            # is not the whole change the edit made: the record has to name the part the rows cannot carry.
            # The rescale is per column, so the basis rows stay out of the weight (issue #258).
            assert float((basis @ (factor * projected)).abs().max()) < 1e-5
            assert unattributed > 0.0
            total_change = float(((factor * projected) - W).pow(2).sum())
            assert abs(sum(per_row) - total_change) > 1e-4
            # The projection lies in the basis rows and the rescale of the projected weight outside them, so the
            # two parts add up to the whole change (PR #326 review round 2).
            assert abs(sum(per_row) + unattributed - total_change) < 1e-4
            checked += 1
    assert checked >= 2


def test_the_per_row_measure_is_read_in_float32_and_reduced_in_float32(tmp_path):
    """issue #44 and issue #299: a reduced-precision post-norm model keeps its bf16 or fp16 weight, but the
    projection is computed in float32 and cast back once at the write. A float32 row against a bf16 weight is a
    mixed-dtype matmul, which torch rejects, so the weight is widened for the arithmetic one block at a time
    rather than rounded to the weight's dtype. The reduction stays in float32, because squaring and summing in
    float16 underflows small entries and overflows a large sum, which turns an infinite per-row energy into a
    NaN once the trial normalizes the shares over the rows."""
    import math

    from transformers import Gemma2Config, Gemma2ForCausalLM

    from ablator.edit.weights import _layer_index, apply_edit, find_edit_modules, resolve_gammas

    for dtype in (torch.bfloat16, torch.float16):
        cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=1)
        model = Gemma2ForCausalLM(cfg).to(dtype)
        model.eval()
        modules = find_edit_modules(model)
        assert modules["attn"] and modules["mlp"]
        # Give the norms distinct values, so each output row carries its own gain: the check is about the dtype
        # the per-row measure is read in, not about a uniform gain.
        for name, param in model.named_parameters():
            if "layernorm" in name:
                param.data.copy_((torch.arange(param.shape[0], dtype=torch.float32) + 1).to(dtype))

        torch.manual_seed(11)
        q, _ = torch.linalg.qr(torch.randn(cfg.hidden_size, 2))
        basis = q.T.contiguous()
        original = {name: model.get_submodule(name).weight.detach().clone()
                    for name in modules["attn"] + modules["mlp"]}
        gammas = resolve_gammas(model, modules)
        assert gammas, "the fixture has to be a post-norm architecture for this check"
        # Gemma's gain is `1 + weight`, kept in float32 so the offset the forward applies is not rounded away
        # (issue #243, PR #304 review round 1); the measured projection reads it in float32 as well, the
        # precision the edit computes in (issue #299).
        assert all(g.dim() == 1 and g.dtype == torch.float32
                   for layer_gains in gammas.values() for g in layer_gains.values())

        first = modules["attn"][0]
        gain = gammas["attn"][_layer_index(first)]
        with torch.no_grad():
            try:
                (gain.to(torch.float32) * basis[0].to(torch.float32)) @ original[first]
                raise AssertionError(f"a {dtype} weight accepted a float32 operand")
            except RuntimeError:
                pass

        stats = apply_edit(model, basis, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0},
                           attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas)
        for kind in ("attn", "mlp"):
            for j in range(2):
                expected = 0.0
                for name in modules[kind]:
                    W = original[name]
                    g = gammas[kind][_layer_index(name)]
                    left = basis[j].to(torch.float32) / g.to(torch.float32).clamp_min(1e-12)
                    # A Gemma gain is float32 (issue #243), so the projection is read with that gain in float32,
                    # the weight widened to meet it (PR #304 review round 3); the reduction stays in float32.
                    # The row the edit projected on is read in float32 too: the edit rounds once at the write,
                    # so rounding the row here would measure a projection the edit did not make (issue #299).
                    proj = (g.to(torch.float32) * basis[j]) @ W.to(torch.float32)
                    expected += float((left ** 2).sum()) * float((proj ** 2).sum())
                assert expected > 0.0 and math.isfinite(expected)
                assert abs(stats["by_row"][kind][j] - round(expected, 6)) <= 1e-3 * expected


def test_a_row_the_float16_reduction_underflows_is_not_recorded_as_taking_nothing(tmp_path):
    """issue #44: on a float16 model the squared projection of a small weight row is below the smallest
    subnormal, so summing it in float16 reads as 0.0 for a row the edit did take energy from. The fixture
    puts each entry under that threshold, so the difference is the dtype the reduction runs in."""
    from transformers import Gemma2Config, Gemma2ForCausalLM

    from ablator.edit.weights import _layer_index, apply_edit, find_edit_modules, resolve_gammas

    cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=64, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1)
    model = Gemma2ForCausalLM(cfg).to(torch.float16)
    model.eval()
    modules = find_edit_modules(model)
    for name, param in model.named_parameters():
        if "layernorm" in name:
            # Gemma's norm multiplies by `1 + weight`, so the stored offset `arange` puts the gains 1, 2, ...
            # (issue #243): row 0 keeps the unit gain the underflow threshold below is read against.
            param.data.copy_(torch.arange(param.shape[0], dtype=torch.float32).to(torch.float16))
    basis = torch.eye(cfg.hidden_size)[:1]  # row 0, so the record holds one row
    for name in modules["mlp"]:
        model.get_submodule(name).weight.data.fill_(1.5e-4)
    crafted = {name: model.get_submodule(name).weight.detach().clone() for name in modules["mlp"]}
    gammas = resolve_gammas(model, modules)

    name = modules["mlp"][0]
    gain = gammas["mlp"][_layer_index(name)].to(torch.float16)
    proj16 = (gain * basis[0].to(torch.float16)) @ crafted[name]
    assert float((proj16 ** 2).sum()) == 0.0, "the fixture has to underflow in float16"

    stats = apply_edit(model, basis, attn_alphas={}, mlp_alphas={0: 1.0},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas)
    # The same projection, reduced in float32, keeps the row's energy: 64 entries of 2.25e-8.
    assert stats["by_row"]["mlp"][0] > 0.0
    assert abs(stats["by_row"]["mlp"][0] - float((proj16.to(torch.float32) ** 2).sum())) < 1e-9


def test_the_term_no_basis_row_accounts_for_is_reduced_in_float32_too(tiny_model_and_tokenizer):
    """issue #44: the same underflow that empties a row's projection on a float16 model empties the term the
    rows cannot account for, so the unattributed energy has to be summed in float32 as well. The fixture
    keeps every term under the smallest float16 subnormal — a flat weight and a direction that takes part of
    each column, so the per-column rescale term is small in every entry but not in the sum — and a float16
    reduction reads 0.0 for a weight the edit did change (issue #258)."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).to(torch.float16)
    model.eval()
    modules = find_edit_modules(model)
    hidden = model.config.hidden_size
    direction = torch.full((hidden,), 1 / (hidden ** 0.5))
    direction[:4] *= -1
    direction = direction / direction.norm()
    crafted = {}
    for name in modules["mlp"]:
        W = model.get_submodule(name).weight
        W.data.copy_(torch.outer(torch.full((hidden,), 1.5e-4, dtype=torch.float16),
                                 torch.ones(W.shape[1], dtype=torch.float16)))
        crafted[name] = W.detach().clone()

    layers = model.config.num_hidden_layers
    stats = apply_edit(model, direction, attn_alphas={}, mlp_alphas={i: 1.0 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode="full",
                       gammas=resolve_gammas(model, modules))
    d16 = direction.to(torch.float16)
    checked = 0
    for name, s in stats["mlp"].items():
        W = crafted[name]
        projected = W - torch.outer(d16, d16 @ W)
        # The rescale is per input column, and the term it adds is `(factor - 1)` times the projected column
        # (issue #258).
        factor = W.norm(dim=0, keepdim=True) / projected.norm(dim=0, keepdim=True).clamp_min(1e-12)
        term = (factor - 1.0) * projected
        # Every square rounds below the smallest float16 subnormal, so the float16 reduction is empty; the
        # record keeps the value because the reduction runs in float32.
        assert float((term ** 2).sum()) == 0.0, "the fixture has to underflow in float16"
        assert s["removed_energy_unattributed_to_rows"] > 0.0
        assert abs(s["removed_energy_unattributed_to_rows"]
                   - round(float((term.to(torch.float32) ** 2).sum()), 6)) <= 1e-6
        checked += 1
    assert checked >= 1


def test_a_small_module_contribution_is_not_rounded_away_before_the_total_is_reported(tiny_model_and_tokenizer):
    """issue #44: rounding each module's per-row energy before it is added into the row total drops a
    contribution below the reporting precision, so a trial whose removal is positive can report a breakdown
    of zeros. The accumulation keeps the unrounded values and only the reported totals are rounded."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.weights import apply_edit, find_edit_modules, normalize_direction

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    modules = find_edit_modules(model)
    torch.manual_seed(3)
    basis = normalize_direction(torch.randn(model.config.hidden_size))
    crafted = {}
    for name in modules["mlp"]:
        W = model.get_submodule(name).weight
        W.data.copy_(torch.outer(basis, torch.ones(W.shape[1])) * 4e-5)
        crafted[name] = W.detach().clone()

    layers = model.config.num_hidden_layers
    stats = apply_edit(model, basis, attn_alphas={}, mlp_alphas={i: 1.0 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"])
    # Each module's contribution is below the reporting precision on its own, so rounding it there would
    # leave the record with nothing, even though the edit took energy from every one of these weights.
    assert len(crafted) >= 2
    assert all(s["removed_energy_by_row"] == [0.0] for s in stats["mlp"].values())
    unrounded = sum(float((basis @ crafted[name]).pow(2).sum()) for name in crafted)
    assert unrounded > 0.0
    # Rounding at the module level would have left nothing to add up: the sum of those rounded parts is 0.0.
    assert sum(sum(s["removed_energy_by_row"]) for s in stats["mlp"].values()) == 0.0
    # The measurement stays unrounded until the shares are computed from it, and only the reported number is
    # rounded (the next test).
    assert abs(stats["by_row"]["mlp"][0] - unrounded) < 1e-12


def test_the_stable_core_cap_stops_when_nothing_was_decided(tiny_model_and_tokenizer, tmp_path):
    """issue #44: `--stable-core` asks for the rank to be capped at the K the rule decided. With no record,
    or a record that decided nothing, the run would search the full stored basis and record a restriction it
    did not run under, so the run stops instead of printing a warning and continuing."""
    import pytest
    import yaml
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "3"]) == 0
    # Nothing was recorded for the two stopped runs: the manifest has no edit block until a run ran.
    assert "edit" not in yaml.safe_load((run_dir / "manifest.yaml").read_text())

    with pytest.raises(SystemExit):
        main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
              "--overrefusal-gate", "20", "--rank", "3", "--iterations", "1", "--stable-core"])

    stability = tmp_path / "nothing_decided.json"
    stability.write_text(json.dumps({"model": model_dir, "pool": "pool_gsm8k_n100", "layer": 2,
                                     "components": 2,
                                     "decision": {"threshold": 0.85, "min_splits": 2, "decided_k": None,
                                                  "splits_used": 1,
                                                  "reason": "one usable split: a single half-pair is one draw"}}),
                         encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
              "--overrefusal-gate", "20", "--rank", "3", "--iterations", "1",
              "--stability-record", str(stability), "--stable-core"])

    # A run that was not asked for the cap records no cap; the stopped runs recorded nothing.
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "3", "--iterations", "1"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert edit["rank_rule_applied"] is None and edit["rank_against_decided_k"]["decided_k"] is None
    # The rank recorded is the one the run searched on the stored basis, not a cap it could not read.


def test_the_unattributed_term_is_reduced_in_float32_without_copying_the_weight(tiny_model_and_tokenizer):
    """issue #44: the term no basis row accounts for has to be summed in float32, but a full float32 copy of
    every edited weight on every trial is what pushes a production-size reduced-precision model over the
    memory limit. The column norms are the whole calculation (the rescale is per input column, issue #258), and
    the reduction is chunked so a float16 column that rounds to zero in its own dtype is still measured."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.weights import _col_norms, apply_edit, find_edit_modules, normalize_direction, resolve_gammas

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).to(torch.float16)
    model.eval()
    modules = find_edit_modules(model)
    hidden = model.config.hidden_size
    direction = torch.full((hidden,), 1 / (hidden ** 0.5))
    direction[:4] *= -1
    direction = direction / direction.norm()
    crafted = {}
    for name in modules["mlp"]:
        W = model.get_submodule(name).weight
        W.data.copy_(torch.outer(torch.full((hidden,), 1.5e-4, dtype=torch.float16),
                                 torch.ones(W.shape[1], dtype=torch.float16)))
        crafted[name] = W.detach().clone()

    layers = model.config.num_hidden_layers
    stats = apply_edit(model, direction, attn_alphas={}, mlp_alphas={i: 1.0 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode="full",
                       gammas=resolve_gammas(model, modules))
    d16 = direction.to(torch.float16)
    for name, s in stats["mlp"].items():
        W = crafted[name]
        # In float16 the squares of this weight round below the smallest subnormal, so a dtype reduction
        # reads as nothing was taken.
        assert float(((W ** 2).sum(dim=1)).sum()) == 0.0
        n = _col_norms(W)
        p = _col_norms(W - torch.outer(d16, d16 @ W))
        factor = n / p.clamp_min(1e-12)
        assert float((n ** 2).sum()) > 0.0
        # The term is `(factor - 1)` times the projected column, whose norm is `n / factor`.
        expected = round(float(((factor - 1.0) ** 2 * p ** 2).sum()), 6)
        assert expected > 0.0 and abs(s["removed_energy_unattributed_to_rows"] - expected) <= 1e-6
        # Chunking does not change the value.
        assert torch.allclose(_col_norms(W, chunk_rows=4), n)


def test_a_row_total_below_the_reporting_precision_still_carries_the_breakdown(tiny_model_and_tokenizer):
    """issue #44: the row totals are normalized into shares before they are reported. Rounding them first
    would read every total as zero for a small but positive removal, so the trial would report a positive
    `energy_removed` with a breakdown that attributes none of the removal to any row."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.edit.weights import apply_edit, find_edit_modules, normalize_direction

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    modules = find_edit_modules(model)
    hidden = model.config.hidden_size
    torch.manual_seed(3)
    basis = normalize_direction(torch.randn(hidden))
    for name in modules["mlp"]:
        W = model.get_submodule(name).weight
        # Small enough that every row total lands below the reporting precision.
        W.data.copy_(torch.outer(basis, torch.ones(W.shape[1])) * 4e-5)

    layers = model.config.num_hidden_layers
    stats = apply_edit(model, basis, attn_alphas={}, mlp_alphas={i: 1.0 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"])
    totals = stats["by_row"]["mlp"]
    # Every row total is below the reporting precision, so a rounded-first reading would leave the record
    # with nothing to share out, even though the edit took energy from every weight it reached.
    assert all(round(v, 6) == 0.0 for v in totals) and sum(totals) > 0.0

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:6])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:6])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:5])
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4)
    search._rank_in_use = 1
    # The weights were already edited above, so the share is read against the energy the edit took at a strength
    # of 1 on every layer, the subspace energy the unedited weights carried (issue #688).
    search._subspace_energy = lambda: {"attn": 1.0, "mlp": float(sum(totals))}
    energy = search._trial_energy(0.0, 1.0, stats["by_row"])
    assert energy["mean"] > 0.0
    # The row that carried the energy keeps its share, so the breakdown is not an empty list of zeros.
    assert energy["by_component"] is not None and energy["by_component"] != [0.0]
    assert abs(sum(energy["by_component"]) - energy["mean"]) < 1e-6


def test_a_kind_that_measured_no_projected_energy_is_not_presented_as_a_zero_attribution(tiny_model_and_tokenizer):
    """issue #44: a trial with a nonzero strength can project onto weights that carry no energy on any basis
    row. The row list then measured nothing for that kind while the trial still removed energy through it, so
    the record has to say that part cannot be placed on a row instead of showing zeros as a full
    attribution."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.edit.weights import apply_edit, find_edit_modules

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    modules = find_edit_modules(model)
    torch.manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn(model.config.hidden_size, 2))
    basis = q.T.contiguous()
    layers = model.config.num_hidden_layers
    for name in modules["attn"]:
        model.get_submodule(name).weight.data.zero_()  # no projected energy on any basis row
    for name in modules["mlp"]:
        model.get_submodule(name).weight.data.copy_(torch.outer(basis[1],
                                                                 torch.ones(model.config.intermediate_size)))

    stats = apply_edit(model, basis, attn_alphas={i: 1.0 for i in range(layers)},
                       mlp_alphas={i: 1.0 for i in range(layers)},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"])
    assert not any(stats["by_row"]["attn"]) and any(stats["by_row"]["mlp"])

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:6])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:6])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:5])
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4)
    search._rank_in_use = 2
    # The weights were edited above, so the totals are the energies that edit took at a strength of 1 on every
    # layer: none on the attention side, whose weights carry no energy on the subspace (issue #688).
    search._subspace_energy = lambda: {"attn": 0.0, "mlp": float(sum(stats["by_row"]["mlp"]))}
    energy = search._trial_energy(1.0, 1.0, stats["by_row"])
    assert energy["mean"] > 0.0
    assert energy["by_component_unmeasurable_kinds"] == ["attn"]
    assert "carry no energy on the subspace" in energy["by_component_note"]
    # Read on the weights, the attention side took nothing, so the row list adds up to the removal (issue #688).
    assert abs(sum(energy["by_component"]) - energy["mean"]) < 1e-6


def test_the_record_names_the_part_the_breakdown_cannot_place(tiny_model_and_tokenizer, tmp_path):
    """issue #44: `_trial_energy` marks a kind that measured no projected energy on any row, but the trial
    record has to carry that mark so the trace, the manifest and the card say why the breakdown does not add
    up to the removal the trial reported."""
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.cli import main
    from ablator.edit.weights import find_edit_modules
    from ablator.report import render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    zeroed = tmp_path / "zeroed-attn"
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    for name in find_edit_modules(model)["attn"]:
        model.get_submodule(name).weight.data.zero_()
    model.save_pretrained(str(zeroed))
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(str(zeroed))

    run_dir = tmp_path / "run"
    common = ["--model", str(zeroed), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "2"]) == 0
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "2", "--iterations", "1"]) == 0

    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert edit["energy_at_choice_by_component_unmeasurable_kinds"] == ["attn"]
    assert "carry no energy on the subspace" in edit["energy_at_choice_by_component_note"]
    # Read on the weights, the zeroed attention took nothing, so the breakdown is the whole removal (issue #688).
    assert abs(sum(edit["energy_at_choice_by_component"]) - edit["energy_at_choice"]) < 1e-5
    # The trial record carries the same fields, so a card rendered for one arm does not lose them.
    chosen = edit["rank_trials"][0]["chosen"]
    assert chosen["energy_removed_by_component_unmeasurable_kinds"] == ["attn"]
    assert chosen["energy_removed_by_component_note"] == edit["energy_at_choice_by_component_note"]
    card = render_model_card(run_dir)
    assert "carry no energy on the subspace" in card


def test_the_two_stage_record_names_its_stage_without_a_stability_record(tiny_model_and_tokenizer, tmp_path):
    """issue #44: the deflection stage's energy is still the deflection stage's when no pairing was read. A
    direction extracted before the share was recorded, with no stability record, has no rank block to name,
    so the card would otherwise print the deflection row's number as if it described the whole edit."""
    import json

    import safetensors.torch
    import yaml
    from ablator.cli import main
    from ablator.report import render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--rank", "4"]) == 0
    torch.manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn(32, 4))
    basis = q.T.contiguous()
    safetensors.torch.save_file({"direction": basis}, run_dir / "direction" / "direction.safetensors")
    geo = json.loads((run_dir / "direction" / "geometry.json").read_text())
    # The run this direction came from recorded no per-row share, so nothing can be paired with a decision.
    geo["component_energy"] = None
    geo["taxonomy_split"] = {"enabled": True, "refusal_n": 5, "deflection_n": 3, "deflection_row": 3}
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geo))

    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--taxonomy-split", "--iterations", "1"]) == 0

    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert edit["rank_against_decided_k"] is None
    # The stage labels do not depend on the pairing.
    assert edit["energy_at_choice_stage"] == "deflection stage"
    assert edit["energy_at_choice_rows"] == [3]
    card = render_model_card(run_dir)
    assert "from the `deflection stage` choice on rows `[3]`" in card


def test_the_component_breakdown_averages_before_it_rounds(tiny_model_and_tokenizer):
    """issue #44: a trial whose per-kind contributions are near the reporting precision loses them if each
    contribution is rounded before the kinds are averaged, so the trace, the manifest and the card can report
    an empty breakdown for a removal that is positive. The average is taken on the unrounded parts and
    rounded once, where the number is reported."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet, load_jsonl
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.edit.weights import find_edit_modules

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    modules = find_edit_modules(model)
    layers = model.config.num_hidden_layers

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:6])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:6])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:5])
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4)
    search._rank_in_use = 2
    # Totals that put the shares at 1e-6 per kind, the value alpha = 1e-3 took before issue #688.
    search._subspace_energy = lambda: {"attn": 10.0 / 1e-6, "mlp": 100.0 / 1e-6}

    # Row energies that put contributions of 6e-7 and 4.9e-7 on row 0: rounding 4.9e-7 to the reporting
    # precision erases it, so averaging the rounded parts would report 0.0 for that row.
    by_row = {"attn": [6.0, 4.0], "mlp": [49.0, 51.0]}
    energy = search._trial_energy(1e-3, 1e-3, by_row)
    assert energy["mean"] > 0.0
    assert round(1e-6 * 49 / 100, 6) == 0.0
    assert energy["by_component"] == [round((1e-6 * 0.6 + 1e-6 * 0.49) / 2, 6),
                                      round((1e-6 * 0.4 + 1e-6 * 0.51) / 2, 6)]
    assert energy["by_component"][0] > 0.0
    assert abs(sum(energy["by_component"]) - energy["mean"]) < 1e-6
