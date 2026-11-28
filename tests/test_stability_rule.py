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
    assert at_2 == [round(0.60 / 0.85, 6), round(0.25 / 0.85, 6)]
    assert shares_for_rank(share, 4) == share
    assert unmeasured_rows(share, 4) == []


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

    search = StrengthSearch(
        model, tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
        component_energy=share, decided_k=2,
    )
    r = search.run(basis, base, iterations=2)
    weight = search._row_weight_energy(basis)
    total = {kind: sum(v) for kind, v in weight.items()}
    assert total and all(v > 0 for v in total.values())

    for t in r["trace"]:
        by = t["energy_removed_by_component"]
        assert by is not None and len(by) == 3
        # The breakdown is the same removal read per row, so it adds back up to the recorded mean.
        assert abs(sum(by) - t["energy_removed"]) < 1e-5
        assert abs(t["energy_removed_within_first_k_rows"] - sum(by[:2])) < 1e-5
        # Each row's part is that row's share of the edited weight energy, so the breakdown is not the
        # activation share the caller passed: the two measure different objects (issue #44).
        expected = [round(sum(t["energy_removed_" + kind] * weight[kind][j] / total[kind]
                              for kind in weight) / len(weight), 6) for j in range(3)]
        assert all(abs(a - b) < 1e-5 for a, b in zip(by, expected))
        assert "projected weight energy" in t["energy_removed_by_component_measured_on"]

    # The activation share stays recorded separately, as what the stability record measured on its
    # samples, so a reader cannot merge it with the weight-side breakdown above.
    rec = r["rank_against_decided_k"]
    assert rec["rank_used"] == 3 and rec["decided_k"] == 2 and rec["rank_over_decided_k"] is True
    assert rec["energy_share_by_component"] == share
    assert "samples the edit basis was built from" in rec["energy_share_measured_on"]
    assert shares_for_rank(weight["attn"], 3) != share

    # At rank 2 on the same stored basis the trial never acted on row 3, so the breakdown is read on the
    # two rows it did, and the whole removal is inside the decided core.
    r2 = search.run(basis[:2], base, iterations=1)
    chosen = r2["chosen"]
    by2 = chosen["energy_removed_by_component"]
    assert len(by2) == 2 and abs(sum(by2) - chosen["energy_removed"]) < 1e-5
    assert all(abs(a - b) < 1e-5 for a, b in zip(
        by2, [round(sum(chosen["energy_removed_" + kind] * shares_for_rank(weight[kind], 2)[j]
                        for kind in weight) / len(weight), 6) for j in range(2)]))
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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0",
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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0",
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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0",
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
    # to the mean the trial recorded (alpha^2 over the kinds the kernel reaches).
    mean_at_stage1 = (stages[1]["alpha_attn"] ** 2 + stages[1]["alpha_mlp"] ** 2) / 2
    assert abs(sum(by1) - mean_at_stage1) < 1e-5
    assert "projected weight energy" in stages[1]["energy_removed_by_component_measured_on"]
    assert "refusal rows only" in edit["rank_rule_scope"]
    assert edit["rank_rule_applied"] is True
    # The pairing is the refusal stage's, not the deflection stage's single row.
    assert edit["rank_against_decided_k"]["rank_used"] == 2
    assert len(edit["rank_against_decided_k"]["energy_share_by_component"]) == 2
    card = render_model_card(run_dir)
    assert "scope: the refusal rows only" in card

    # The per-arm event carries the same fields, so a card rendered for one arm does not lose them.
    arm_event = [e for e in yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"]
                 if e.get("event") == "edit"][-1]
    assert arm_event["details"]["rank_rule_scope"] == edit["rank_rule_scope"]
    # The choice is the deflection stage's, so the event carries that row's weight-side breakdown, not a
    # share the run never measured.
    assert arm_event["details"]["energy_at_choice_by_component"] == stages[1]["energy_removed_by_component"]
    assert arm_event["details"]["energy_at_choice_by_component_measured_on"] == (
        stages[1]["energy_removed_by_component_measured_on"])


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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0",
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
        assert "projected weight energy" in t["chosen"]["energy_removed_by_component_measured_on"]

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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0",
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
