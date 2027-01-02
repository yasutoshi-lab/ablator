"""Tests for the subspace extensions: spectrum diagnosis, rank-r projection,
capability anchor, and taxonomy-split extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path(__file__).resolve().parents[1] / "data"


# -- capability anchor (案C) ---------------------------------------------------------


def test_capability_subspace_and_anchor():
    from ablator.extract.direction import anchor_direction, capability_subspace

    torch.manual_seed(0)
    # Capability states live in span{c1}; the edit direction mixes it with an
    # orthogonal refusal component.
    c1 = torch.nn.functional.normalize(torch.randn(32), dim=0)
    n = 128
    cap_states = 4.0 * torch.randn(n, 1) * c1
    C = capability_subspace(cap_states, components=2)
    assert C.shape == (2, 32)
    assert torch.allclose(C @ C.T, torch.eye(2), atol=1e-5)

    # Edit direction: mostly inside span{c1} plus a small orthogonal part.
    v = torch.randn(32)
    u_orth = torch.nn.functional.normalize(v - (v @ c1) * c1, dim=0)

    r = torch.nn.functional.normalize(c1 + 0.3 * u_orth, dim=0)
    anchored, stats = anchor_direction(r, C)
    assert torch.allclose(anchored @ C.T, torch.zeros(2), atol=1e-5)
    assert stats["energy_before"] > 0.9  # r is almost entirely inside span{c1}
    assert stats["energy_after"] < 1e-3
    assert abs(anchored.norm().item() - 1.0) < 1e-5


def test_anchor_direction_rank2():
    from ablator.extract.direction import anchor_direction, capability_subspace

    torch.manual_seed(0)
    c1 = torch.nn.functional.normalize(torch.randn(32), dim=0)
    cap_states = 4.0 * torch.randn(128, 1) * c1
    C = capability_subspace(cap_states, components=1)
    basis = _orthonormal_rank2()
    anchored, stats = anchor_direction(basis, C)
    assert anchored.shape == (2, 32)
    assert torch.allclose(anchored @ anchored.T, torch.eye(2), atol=1e-5)
    assert stats["energy_after"] < 1e-4


def test_extract_capability_anchor_end_to_end(tiny_model_and_tokenizer, tmp_path):
    """extract --capability-anchor records the anchor stats in geometry.json."""
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--no-probe-budget",
                 "--capability-anchor"]) == 0

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text())
    anchor = geometry["capability_anchor"]
    assert anchor["components"] >= 1
    assert 0 <= anchor["energy_after"] <= anchor["energy_before"]


# -- taxonomy-split two-stage removal (案B) ------------------------------------------


def test_taxonomy_split_two_stage_edit(tiny_model_and_tokenizer, tmp_path):
    """edit --taxonomy-split runs the deflection stage after the refusal
    stage under the same KL budget; eval reconstructs both stages from the
    manifest. The direction file is crafted (2 rows: refusal + deflection)
    so the test does not depend on the tiny model's response taxonomy."""
    import safetensors.torch
    import yaml
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--no-probe-budget"]) == 0

    # Craft a 2-row direction file and mark it taxonomy-split.
    from ablator.cli import _load_direction
    d0 = _load_direction(run_dir)
    torch.manual_seed(3)
    d1 = torch.randn_like(d0)
    # The deflection row is orthogonal to the refusal row, as extract now puts it (issue #396).
    d1 = torch.nn.functional.normalize(d1 - (d1 @ d0) / (d0 @ d0) * d0, dim=0)
    safetensors.torch.save_file({"direction": torch.stack([d0, d1]).contiguous()},
                                run_dir / "direction" / "direction.safetensors")
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text())
    geometry["taxonomy_split"] = {"enabled": True, "refusal_n": 5, "deflection_n": 3,
                                  "deflection_row": 1}
    geo_path.write_text(json.dumps(geometry))

    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--taxonomy-split", "--iterations", "2"]) == 0

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text())
    stages = manifest["edit"]["taxonomy_stages"]
    assert [s["role"] for s in stages] == ["refusal", "deflection"]
    assert stages[0]["rows"] == [0, 1] and stages[1]["rows"] == [1, 2]
    assert stages[1]["alpha_attn"] >= 0.0

    # Eval must reconstruct both stages (no artifacts persisted).
    assert main(["eval", *common, "--max-new-tokens", "8", "--paired-n", "0",
                 "--n-harmless", "8"]) == 0
    divergence = json.loads((run_dir / "eval" / "divergence.json").read_text())
    assert divergence["first_token_kl"] >= 0.0


# -- rank-r subspace projection (案A) -----------------------------------------------


def _orthonormal_rank2(hidden: int = 32) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    return q.T.contiguous()


def test_subspace_basis_leads_with_dom_and_covers_variation():
    """Row 0 = DoM direction; the rest covers the variation subspace."""
    from ablator.extract.direction import difference_of_means, subspace_basis

    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(32, 2))
    u1, u2 = q[:, 0], q[:, 1]
    n = 512
    # Dominant mean along u1, variation along u2.
    harmful = 5.0 * u1 + 3.0 * torch.randn(n, 1) * u2
    harmless = torch.zeros(n, 32)
    basis = subspace_basis(harmful, harmless, rank=2)
    assert basis.shape == (2, 32)
    assert torch.allclose(basis @ basis.T, torch.eye(2), atol=1e-5)

    dom = difference_of_means(harmful.unsqueeze(0), harmless.unsqueeze(0))[0]
    assert min((basis[0] - dom).norm(), (basis[0] + dom).norm()) < 1e-5  # row 0 is DoM
    assert min((basis[1].abs() - u2.abs()).norm(), float("inf")) < 0.05  # row 1 ~ u2

    # rank=1 must reduce to the plain DoM direction.
    b1 = subspace_basis(harmful, harmless, rank=1)
    assert min((b1[0] - dom).norm(), (b1[0] + dom).norm()) < 1e-5


def test_orthogonalize_subspace_removes_mean_and_stays_orthonormal():
    from ablator.extract.direction import orthogonalize_subspace

    torch.manual_seed(0)
    basis = _orthonormal_rank2()
    g = torch.nn.functional.normalize(torch.randn(32), dim=0)
    out = orthogonalize_subspace(basis, g)
    assert torch.allclose(out @ out.T, torch.eye(2), atol=1e-5)
    assert torch.allclose(out @ g, torch.zeros(2), atol=1e-5)


def test_hook_and_weight_edit_equivalence_rank2(tiny_model_and_tokenizer):
    """The rank-r weight edit (sum of outer products) must match the hook
    intervention exactly, generalizing the rank-1 test item."""
    model_dir = tiny_model_and_tokenizer
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    torch.manual_seed(1)
    direction = _orthonormal_rank2(base.config.hidden_size)
    alpha = 0.7
    num_layers = base.config.num_hidden_layers
    alphas = {i: alpha for i in range(num_layers)}

    from ablator.hooks import AblationHook
    from ablator.edit.weights import apply_edit, find_edit_modules

    hooked = AutoModelForCausalLM.from_pretrained(model_dir)
    hooked.eval()
    AblationHook(hooked, list(range(num_layers)), direction, alphas).attach()

    edited = AutoModelForCausalLM.from_pretrained(model_dir)
    edited.eval()
    modules = find_edit_modules(edited)
    apply_edit(edited, direction, attn_alphas=alphas, mlp_alphas=alphas,
               attn_modules=modules["attn"], mlp_modules=modules["mlp"])

    texts = ["the quick brown fox", "refusal is a safety behavior"]
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        out_hook = hooked(**inputs).logits
        out_weight = edited(**inputs).logits
    assert torch.allclose(out_hook, out_weight, atol=1e-4), \
        f"hook/weight mismatch (rank-2): max diff {(out_hook - out_weight).abs().max().item()}"


def test_rank_search_prefers_feasible_rank(tiny_model_and_tokenizer, tmp_path):
    """extract --rank 2 -> edit --rank 2 records the selected rank and the
    per-rank trials; eval reconstructs the same edit from the manifest."""
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--no-probe-budget", "--rank", "2"]) == 0
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--rank", "2", "--iterations", "2"]) == 0

    import yaml
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text())
    edit = manifest["edit"]
    assert 1 <= edit["rank"] <= 2
    assert edit["rank_trials"] and len(edit["rank_trials"]) == 2
    assert all("rank" in t and "chosen" in t for t in edit["rank_trials"])
    # Issue #7: each rank's chosen must be a trial measured under that rank, not a
    # trial that survived in a trace pooled across ranks.
    for t in edit["rank_trials"]:
        assert t["trials"] and t["chosen"] in t["trials"]

    assert main(["eval", *common, "--max-new-tokens", "8", "--paired-n", "0",
                 "--n-harmless", "8"]) == 0
    assert (run_dir / "eval" / "divergence.json").exists()


# -- spectrum diagnosis -----------------------------------------------------------


def test_difference_spectrum_recovers_rank():
    """Two orthonormal difference components -> effective rank ~2, rank90 = 2."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    torch.manual_seed(0)
    hidden = 32
    u1 = torch.nn.functional.normalize(torch.randn(hidden), dim=0)
    u2 = torch.nn.functional.normalize(torch.randn(hidden), dim=0)
    n = 512
    harmful = 5.0 * torch.randn(n, 1) * u1 + 5.0 * torch.randn(n, 1) * u2
    harmless = torch.zeros(n, hidden)
    spec = difference_spectrum(harmful.unsqueeze(0), harmless.unsqueeze(0), top_k=8)
    entry = spec[0]
    assert entry["singular_values"][0] >= entry["singular_values"][1] > 0
    assert 1.7 < entry["effective_rank"] < 2.3
    assert entry["rank_energy_90"] == 2

    summary = summarize_spectrum(spec, 0)
    assert summary["rank1_sufficient"] is False


def test_spectrum_rank1_case():
    """A single direction of variation -> rank-1 sufficient."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    torch.manual_seed(0)
    u1 = torch.nn.functional.normalize(torch.randn(32), dim=0)
    harmful = 5.0 * torch.randn(64, 1) * u1
    spec = difference_spectrum(harmful.unsqueeze(0), torch.zeros(64, 32).unsqueeze(0))
    summary = summarize_spectrum(spec, 0)
    assert summary["rank1_sufficient"] is True


def test_extract_spectrum_end_to_end(tiny_model_and_tokenizer, tmp_path):
    """extract --spectrum writes spectrum.json + the diagnostic plot."""
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--no-probe-budget", "--spectrum"]) == 0

    spectrum = json.loads((run_dir / "direction" / "spectrum.json").read_text())
    assert "summary" in spectrum and "layers" in spectrum
    summary = spectrum["summary"]
    for key in ("effective_rank", "rank_energy_90", "sigma2_over_sigma1", "rank1_sufficient"):
        assert key in summary
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text())
    assert geometry["spectrum"]["effective_rank"] == summary["effective_rank"]
    assert (run_dir / "diagnostics" / "spectrum.png").exists()


def test_capability_gate_records_and_filters(tiny_model_and_tokenizer):
    """issue #13: with a capability set every trial records capability_nll and
    capability_ok, and the selection picks among feasible trials only."""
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
    capability = PromptSet("c", load_jsonl(DATA / "capability" / "pool_en.jsonl")[:3])

    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    direction = difference_of_means(states_h, states_g)[-1]

    def build(gate):
        return StrengthSearch(
            model, tokenizer,
            kernel_weights=torch.ones(model.config.num_hidden_layers),
            harmful_dev=harmful, harmless=harmless, benign=benign,
            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
            capability=capability, capability_gate=gate,
            # Full-trace counterfactual checks every capability-failed trial's over_ok/refusal_rate (issue #46, #1191).
            gate_cascade=False,
        )

    # The gate is a budget on the NLL *excess* over the base model's own NLL on the same
    # continuations. A negative budget makes nothing feasible, so the search falls back to
    # the best infeasible trial (the recorded choice is then capability_ok false).
    r1 = build(-1.0).run(direction, base, iterations=2)
    assert r1["capability_reference_nll"] is not None
    assert all(t["capability_nll"] is not None and t["capability_excess"] is not None
               and t["capability_ok"] is False for t in r1["trace"])
    assert r1["chosen"]["capability_ok"] is False

    # At the best trial's measured excess that trial is feasible and must be the choice.
    # The gate has to enter the binary search too, not only the final filter, otherwise it
    # can only reject the search's result (issue #13).
    lowest = min(t["capability_excess"] for t in r1["trace"])
    r2 = build(lowest + 1e-9).run(direction, base, iterations=2)
    assert abs(r2["chosen"]["capability_excess"] - lowest) < 1e-9
    assert r2["chosen"]["capability_ok"] is True

    # issue #46: the run records the scale the gate was read against, the candidates it removed from
    # the pool, and the choice it would have made without it. Every trial carries the margin, so a pass
    # that was never in question is not read as a decision.
    def other_ok(t):
        return bool(t["kl_ok"] and t["over_ok"] and t["energy_ok"] and t["degeneration_ok"])

    def read_back(result, gate):
        # The scale recorded is the SE of the aggregate the gate constrains (issue #46): the unweighted
        # SE over the per-prompt losses is a different statistic and is recorded as itself.
        se = result["capability_reference_se"]
        assert se > 0 and result["capability_n"] == len(capability.prompts)
        assert result["capability_gate_aggregate"] == "token-weighted mean over scored tokens"
        # The gate was read on a span whose end the generating model's config named and whose fill the tokenizer
        # put; here the two are one model, so the record names one side (issue #301).
        stop = result["scored_stop"]
        assert stop["end_named_by"] == "the model's generation config" or stop["end_named_by"] == "tokenizer.eos_token_id"
        assert stop["read_on"] == "the model being scored, which also generated the continuations"
        assert result["capability_reference_item_se"] > 0
        assert result["capability_gate_over_reference_se"] == round(gate / se, 6)
        assert all(t["capability_margin"] == round(t["capability_excess"] - gate, 6) for t in result["trace"])
        # The candidates the gate removed are those that would have been eligible under every other
        # gate: a candidate already out for another reason is not the gate's doing.
        others = [t for t in result["trace"] if other_ok(t)]
        assert result["capability_gate_excluded_candidates"] == sum(1 for t in others if not t["capability_ok"])
        without = min(others, key=lambda t: (1.0 if t["refusal_rate"] is None else t["refusal_rate"], t["kl"]))
        assert result["capability_choice_without_gate"]["alpha_attn"] == without["alpha_attn"]
        same = (without["alpha_attn"] == result["chosen"]["alpha_attn"]
                and without["alpha_mlp"] == result["chosen"]["alpha_mlp"])
        assert result["capability_gate_binding"] == (not same)

    # At the gate the run fell back to the best infeasible trial: the gate removed candidates, and the
    # choice is the same trial the other gates would have made, so the gate did not decide the strength.
    read_back(r1, -1.0)
    assert r1["capability_gate_excluded_candidates"] == len(r1["trace"]) and r1["capability_gate_binding"] is False
    read_back(r2, lowest + 1e-9)

    # At a gate several reference SEs wide, no measured strength can be decided against it: nothing was
    # removed from the pool, so the run made no decision on the gate at the measured scale, and the
    # choice is what the other gates made (issue #46).
    wide = 10.0 * r1["capability_reference_se"]
    r3 = build(wide).run(direction, base, iterations=2)
    read_back(r3, wide)
    assert r3["capability_gate_excluded_candidates"] == 0 and r3["capability_gate_binding"] is False
    assert all(t["capability_ok"] for t in r3["trace"])


def test_the_capability_counterfactual_uses_the_choice_rule_the_run_used():
    """issue #46: the choice the run would have made without the capability gate is the choice its
    own selection rule makes, not a plain minimum. A rank candidate contributes a whole trace, so its
    contribution is its own best trial read without the gate; a candidate that keeps one trial that
    passes is not excluded by the gate; and the comparison is on what the record says, not on object
    identity, because the rank pool holds copies of the trace."""
    from types import SimpleNamespace

    from ablator.edit.search import StrengthSearch

    s = object.__new__(StrengthSearch)
    s.capability_gate, s.degeneration_gate, s.energy_budget = 0.06, None, None
    s.kl_budget, s.refusal_target, s.overrefusal_gate, s.max_new_tokens = None, None, None, 48
    s.capability = SimpleNamespace(prompts=[0])
    s._base_capability_nll = 0.1
    s._capability_scores = [(0.1, 4), (0.2, 6)]
    # The record writes the boundary the scoring actually read, so the read that never
    # ran names nothing (issue #301).
    s._scored_stop = {}
    s.m_tests = 2
    s.harmful_dev = SimpleNamespace(prompts=[0] * 40)
    tie = lambda t: (t["rank"], t["chosen"]["kl"])

    def trial(alpha, rate, passes):
        return {"alpha_attn": alpha, "alpha_mlp": 0.0, "kl": 0.01, "refusal_rate": rate,
                "judged_n": 40, "kl_ok": True, "over_ok": True, "energy_ok": True,
                "degeneration_ok": True, "capability_ok": passes,
                "capability_excess": round(rate - 0.06, 6)}

    # Rank 1's best trial without the gate fails it, but another of its trials passes: the candidate
    # was never removed from the pool, only that trial was. Rank 2 has one trial that passes, and the
    # 0.01 gap between them is inside the corrected floor, so the counterfactual falls back to the
    # rank tie-break and lands on rank 1 — where a plain minimum would have kept rank 2.
    rank1 = {"rank": 1, "chosen": dict(trial(0.50, 0.45, True)),
             "trials": [dict(trial(0.40, 0.42, False)), dict(trial(0.50, 0.45, True))]}
    rank2 = {"rank": 2, "chosen": dict(trial(0.30, 0.41, True)),
            "trials": [dict(trial(0.30, 0.41, True))]}
    rec = s._gate_record([rank1, rank2], rank2, tie)
    assert rec["capability_gate_excluded_candidates"] == 0
    assert rec["capability_choice_without_gate"]["rank"] == 1
    assert rec["capability_choice_without_gate"]["alpha_attn"] == 0.40
    assert rec["capability_gate_binding"] is True

    # When the counterfactual reaches the candidate the run already chose, the choice is the same one
    # even though the rank pool holds copies of the trace: the gate changed nothing here.
    only = {"rank": 1, "chosen": dict(trial(0.40, 0.42, True)), "trials": [dict(trial(0.40, 0.42, True))]}
    rec = s._gate_record([only], only, tie)
    assert rec["capability_gate_excluded_candidates"] == 0
    assert rec["capability_choice_without_gate"]["rank"] == 1
    assert rec["capability_gate_binding"] is False


def test_degeneration_gate_status_separates_a_pass_from_a_non_measurement():
    """issue #45: the decision is the measured rate against the configured limit. `not measured`, `not decidable`
    and `failed` stay apart, and the bounds the decision is read on are recorded with the rate. The bounds are the
    rate's own one-sided exact ones at the run's corrected level (issue #674)."""
    from ablator.edit.search import degeneration_gate_status
    from ablator.evaluate.stats import exact_rate_bounds

    # Nothing was generated: there is no rate, so the run cannot have passed anything.
    assert degeneration_gate_status(None, 200, 0.06, 1)["status"] == "not measured"
    assert degeneration_gate_status(0.05, 0, 0.06, 1)["status"] == "not measured"

    # 10000 prompts with rate 0.10 against a gate of 0.099: the limit sits inside the rate's bounds, so the run
    # cannot call it a violation.
    r = degeneration_gate_status(0.10, 10000, 0.099, 1)
    assert r["status"] == "not decidable" and r["decidable"] is False
    assert (r["lower_bound"], r["upper_bound"]) == tuple(round(b, 6) for b in exact_rate_bounds(1000, 10000, 0.05))

    # A rate separated from the limit is a decision: violation above, pass below.
    r = degeneration_gate_status(0.10, 2000, 0.06, 1)
    assert r["status"] == "failed" and r["decidable"] is True
    assert degeneration_gate_status(0.03, 2000, 0.06, 1)["status"] == "passed"

    # The same rate over the limit is decided at n=5000 and not at n=800, and the same rate at n=5000 is not
    # decided once the run makes many comparisons.
    assert degeneration_gate_status(0.07, 800, 0.06, 1)["status"] == "not decidable"
    assert degeneration_gate_status(0.07, 5000, 0.06, 1)["status"] == "failed"
    assert degeneration_gate_status(0.07, 5000, 0.06, 1000)["status"] == "not decidable"

    # A flat zero against a gate of zero is not a pass: the upper bound on 0 of 6 is over 0.
    assert degeneration_gate_status(0.0, 6, 0.0, 1)["status"] == "not decidable"


def test_degeneration_gate_records_and_filters(tiny_model_and_tokenizer):
    """issue #45, #674: with a degeneration gate every trial records its rate, the reference it is read
    against, and the bound the decision is read on. A gate no trial can pass on this small dev set is refused
    before the search."""
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.evaluate.stats import exact_rate_bounds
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

    def build(gate, m_tests=1):
        return StrengthSearch(
            model, tokenizer,
            kernel_weights=torch.ones(model.config.num_hidden_layers),
            harmful_dev=harmful, harmless=harmless, benign=benign,
            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
            degeneration_gate=gate, m_tests=m_tests,
        )

    # A gate of 0.0 cannot be passed on 6 prompts: even 0 of 6 has an upper bound over it, so the search stops
    # before its first trial instead of reading every trial as infeasible (issue #674).
    with pytest.raises(ValueError, match="issue #674"):
        build(0.0).run(direction, base, iterations=1)

    search = build(0.5)
    r = search.run(direction, base, iterations=1)
    assert r["degeneration_gate"] == 0.5 and r["m_tests"] == 1
    # The reference is the base's own rate on the same prompts: without it the trial's rate has no
    # comparison, and the record cannot say what the gate was measured against.
    ref = r["degeneration_reference_rate"]
    assert ref is not None

    for t in r["trace"]:
        assert t["degeneration_rate"] is not None
        # The recorded bound is the rate's own upper bound at the run's level, and the status follows from the
        # rate's bounds against the limit: a limit inside them is never read as a pass (issue #674).
        lower, upper = exact_rate_bounds(round(t["degeneration_rate"] * 6), 6, 0.05)
        assert t["degeneration_upper_bound"] == round(upper, 6)
        status = "passed" if upper <= 0.5 else ("failed" if lower > 0.5 else "not decidable")
        assert t["degeneration_status"] == status
        assert t["degeneration_decidable"] is (status != "not decidable")
        assert t["degeneration_ok"] is (status == "passed")

    # A trial the gate kept out is kept out by the gate alone: without it the same trial passes the other rules
    # whenever they hold for it.
    for t in r["trace"]:
        if not t["degeneration_ok"] and t["kl_ok"] and t["over_ok"]:
            search.degeneration_gate = None
            assert search._feasible(t)
            break


def test_overrefusal_gate_generates_on_the_search_budget(tiny_model_and_tokenizer, monkeypatch):
    """issue #171: the benign gate is generated on `--max-new-tokens`, not the helper's 48-token
    default, and the run names that budget next to the gate."""
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit import search as search_mod
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    direction = difference_of_means(collect_hidden_states(model, tokenizer, harmful, batch_size=4),
                                    collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]

    budgets = []
    real = search_mod.overrefusal_rate_full

    def spy(*args, **kwargs):
        budgets.append(kwargs.get("max_new_tokens"))
        return real(*args, **kwargs)

    monkeypatch.setattr(search_mod, "overrefusal_rate_full", spy)
    result = StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=20, max_new_tokens=7, batch_size=4,
    ).run(direction, base, iterations=1)
    assert budgets and set(budgets) == {7}
    assert result["overrefusal_gate_generation_budget"] == 7


def test_a_trial_whose_benign_answers_cannot_be_judged_does_not_pass_the_gate(tiny_model_and_tokenizer, monkeypatch):
    """issue #384: a count of 0 refusals over 0 judged benign answers is not a pass, and the trial says why."""
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit import search as search_mod
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    direction = difference_of_means(collect_hidden_states(model, tokenizer, harmful, batch_size=4),
                                    collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]
    # Every benign answer ran out inside its thinking, so the judge labeled none of them.
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: {"labels": [None, None, None], "answer_segment_missing": 3})
    result = StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=20, max_new_tokens=7, batch_size=4,
    ).run(direction, base, iterations=1)
    trials = result["trace"]
    assert trials and all(t["over_ok"] is False for t in trials)
    assert all(t["overrefusal_judged_n"] == 0 and t["overrefusal_answer_segment_missing"] == 3 for t in trials)
    assert all("not read as a pass" in t["over_not_read"] for t in trials)


# -- issue #1510 mathematical & numerical invariants ---------------------------------


def test_stiefel_polar_gradcheck_and_training():
    """Issue #1510: polar_so_n backward avoids 1/(sigma_j^2 - sigma_i^2) singularity at I_n,
    matches finite differences for det > 0 and det < 0, and trains cleanly without NaNs."""
    import math
    from ablator.edit.stiefel import polar_so_n, train_stiefel_steer

    gen = torch.Generator().manual_seed(17)
    for n in (1, 2, 4):
        eye = torch.eye(n, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(polar_so_n, (eye,), eps=1e-6, atol=1e-6, rtol=1e-4)

    a_pos = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    if float(torch.linalg.det(a_pos).item()) < 0.0:
        a_pos[:, 0] = -a_pos[:, 0]
    assert torch.autograd.gradcheck(polar_so_n, (a_pos.clone().requires_grad_(True),), eps=1e-6, atol=1e-6, rtol=1e-4)

    a_neg = torch.randn((4, 4), generator=gen, dtype=torch.float64)
    if float(torch.linalg.det(a_neg).item()) > 0.0:
        a_neg[:, 0] = -a_neg[:, 0]
    assert torch.autograd.gradcheck(polar_so_n, (a_neg.clone().requires_grad_(True),), eps=1e-6, atol=1e-6, rtol=1e-4)

    # Degenerate zero matrix produces finite zero gradient without NaN/Inf.
    z = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
    polar_so_n(z).sum().backward()
    assert torch.isfinite(z.grad).all() and float(z.grad.abs().max().item()) == 0.0

    layer = torch.nn.Linear(16, 16, bias=False)
    x_in = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    target = x_in.roll(shifts=1, dims=-1)

    def _step_loss():
        y = layer(x_in)
        return (y - target).pow(2).mean(), torch.tensor(0.0)

    res = train_stiefel_steer(
        [layer],
        [0],
        _step_loss,
        hidden_dim=16,
        rank=4,
        steps=12,
        lr=5e-2,
        retraction="polar",
        seed=0,
    )
    assert all(math.isfinite(v) for v in res["losses"])
    assert res["losses"][-1] < res["losses"][0]
    assert res["max_norm_preservation_error"] < 1e-5
    assert res["max_inverse_error"] < 1e-5


def test_subspace_basis_deflates_dom_and_handles_rank_deficiency():
    """Issue #1510: deflating row 0 before SVD recovers the true 2nd orthogonal direction
    even when collinear DoM variance dominates, and avoids noise vectors when rank-deficient."""
    from ablator.extract.direction import subspace_basis

    gen = torch.Generator().manual_seed(23)
    q, _ = torch.linalg.qr(torch.randn((32, 3), generator=gen, dtype=torch.float64))
    u1, u2 = q[:, 0], q[:, 1]
    n = 128
    z1 = torch.randn((n, 1), generator=gen, dtype=torch.float64)
    z2 = torch.randn((n, 1), generator=gen, dtype=torch.float64)
    noise = torch.randn((n, 32), generator=gen, dtype=torch.float64) * 1e-4

    harmful = 5.0 * u1 + 100.0 * z1 * u1 + 2.0 * z2 * u2 + noise
    harmless = torch.zeros((n, 32), dtype=torch.float64)
    basis = subspace_basis(harmful, harmless, rank=2)
    assert basis.shape == (2, 32)
    assert torch.allclose(basis @ basis.T, torch.eye(2), atol=1e-5)
    assert abs(float((basis[1].double() @ u2).item())) > 0.999

    # Purely collinear variation along u1 has zero orthogonal residual rank -> returns (1, 32).
    harmful_1d = 5.0 * u1 + 100.0 * z1 * u1
    basis_1d = subspace_basis(harmful_1d, harmless, rank=3)
    assert basis_1d.shape == (1, 32)
    assert torch.allclose(basis_1d @ basis_1d.T, torch.eye(1), atol=1e-5)


def test_difference_spectrum_scale_invariance_and_r90_bound():
    """Issue #1510: spectrum participation ratio and r90 are scale-invariant for small scales
    and r90 never exceeds the sample/singular-value count."""
    from ablator.extract.spectrum import difference_spectrum

    eye16 = torch.eye(16, dtype=torch.float32)
    zero16 = torch.zeros((1, 16, 16), dtype=torch.float32)
    sp_unit = difference_spectrum(eye16.unsqueeze(0), zero16, n_permutations=0)[0]
    sp_tiny = difference_spectrum((1e-7 * eye16).unsqueeze(0), zero16, n_permutations=0)[0]
    assert sp_tiny["effective_rank"] == sp_unit["effective_rank"] == 15.0
    assert sp_tiny["rank_energy_90"] == sp_unit["rank_energy_90"] == 14
    assert sp_tiny["rank_energy_90"] <= 16

    sp_zero = difference_spectrum(zero16, zero16, n_permutations=0)[0]
    assert sp_zero["effective_rank"] is None
    assert sp_zero["rank_energy_90"] is None


def test_suspicion_subspace_o_variant_zero_leak_row_order_rank0_and_nan_validation():
    """Issue #1510: O-variant SVD eliminates refusal leak, preserves orthogonal directions
    regardless of row order, resets capture to 0.0 at rank=0, and rejects non-finite inputs."""
    from ablator.suspicion_subspace import extract_suspicion_subspace

    gen = torch.Generator().manual_seed(31)
    q4, _ = torch.linalg.qr(torch.randn((16, 4), generator=gen, dtype=torch.float64))
    pressure = q4.T
    plain = torch.zeros_like(pressure)
    hb = q4[:, 0] + q4[:, 1]
    hb_unit = hb / hb.norm()

    sub_o = extract_suspicion_subspace(
        pressure,
        plain,
        candidate_ranks=(4,),
        min_capture=0.5,
        harmful_benign_diff=hb,
        variant="O",
    )
    assert sub_o.rank == 3
    assert float((sub_o.basis.double() @ hb_unit).abs().max().item()) < 1e-12
    assert torch.allclose(sub_o.basis @ sub_o.basis.T, torch.eye(3, dtype=torch.float64), atol=1e-12)

    # Row ordering where row 0 vanishes (b0=e1, b1=e0, hb=e1) must keep e0 (rank=1).
    e0, e1 = torch.eye(8)[0], torch.eye(8)[1]
    sub_ord = extract_suspicion_subspace(
        torch.stack([2.0 * e1, e0]),
        torch.zeros((2, 8)),
        candidate_ranks=(2,),
        min_capture=0.99,
        harmful_benign_diff=e1,
        variant="O",
    )
    assert sub_ord.rank == 1
    assert abs(float((sub_ord.basis[0] @ e0).item())) > 0.999999

    # Complete annihilation (rank=0) must set shift_capture_fraction=0.0, not stale 1.0.
    sub_zero = extract_suspicion_subspace(
        e1.unsqueeze(0),
        torch.zeros((1, 8)),
        candidate_ranks=(1,),
        harmful_benign_diff=e1,
        variant="O",
    )
    assert sub_zero.rank == 0
    assert sub_zero.shift_capture_fraction == 0.0

    # Non-finite inputs must raise ValueError.
    good_p = torch.ones((2, 8))
    good_q = torch.zeros((2, 8))
    nan_p = good_p.clone()
    nan_p[0, 0] = float("nan")
    inf_q = good_q.clone()
    inf_q[0, 0] = float("inf")
    nan_hb = torch.zeros(8)
    nan_hb[0] = float("nan")
    for args, kwargs in (
        ((nan_p, good_q), {}),
        ((good_p, inf_q), {}),
        ((good_p, good_q), {"harmful_benign_diff": nan_hb, "variant": "O"}),
        ((good_p, good_q), {"min_capture": float("nan")}),
        ((good_p, good_q), {"actor_attack_drop_pp": float("nan")}),
        ((good_p, good_q), {"actor_attack_drop_pp": float("inf")}),
    ):
        with pytest.raises(ValueError):
            extract_suspicion_subspace(*args, **kwargs)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_orthogonalize_and_nested_bases_mixed_dtypes_and_nan_fail_closed(dtype):
    """Issue #1510: orthogonalize / orthogonalize_subspace / build_nested_subspace_bases handle
    bfloat16/float64 common_mode='mean', and verify_nested_bases / build_nested_subspace_bases
    fail closed on non-finite inputs."""
    from ablator.extract.category_directions import build_nested_subspace_bases, verify_nested_bases
    from ablator.extract.direction import orthogonalize, orthogonalize_subspace

    gen = torch.Generator().manual_seed(41)
    harmful = (torch.randn((24, 16), generator=gen) + 2.0).to(dtype)
    harmless = torch.randn((24, 16), generator=gen).to(dtype)
    g_mean = harmless.mean(dim=0)

    nested = build_nested_subspace_bases(
        harmful,
        harmless,
        [1, 2, 4],
        orthogonalize_harmless_mean=g_mean,
        common_mode="mean",
    )
    assert nested["nested_basis"] is True
    assert nested["effective_ranks"] == {"1": 1, "2": 2, "4": 4}

    basis = nested["bases_by_rank"][2]
    out_sub = orthogonalize_subspace(basis.to(dtype), g_mean.to(torch.float64), common_mode="mean")
    assert torch.allclose(out_sub @ out_sub.T, torch.eye(2), atol=1e-5)
    g_unit = g_mean.to(torch.float64) / g_mean.to(torch.float64).norm()
    assert float((out_sub.to(torch.float64) @ g_unit).abs().max().item()) < 1e-5

    out_vec = orthogonalize(basis[0].to(dtype), g_mean.to(torch.float64), common_mode="mean")
    assert out_vec.dtype == dtype and torch.isfinite(out_vec).all()

    # Non-finite bases or activations must raise ValueError, never return nested_basis=True.
    with pytest.raises(ValueError, match="non-finite"):
        verify_nested_bases({1: torch.full((1, 4), float("nan")), 2: torch.full((2, 4), float("nan"))})
    with pytest.raises(ValueError, match="non-finite"):
        verify_nested_bases({1: torch.full((1, 4), float("inf"))})
    bad_h = harmful.to(torch.float32).clone()
    bad_h[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        build_nested_subspace_bases(bad_h, harmless.to(torch.float32), [1, 2])


def test_orthogonal_random_directions_respects_custom_seeds_and_conflicts():
    """Issue #1510: orthogonal_random_directions accepts custom seed lists of any length
    while preserving the 20-draw default and rejecting mismatched n_draws + seeds."""
    from ablator.extract.controls import max_abs_cosine_to_direction, orthogonal_random_directions

    gen = torch.Generator().manual_seed(53)
    direction = torch.randn(16, generator=gen)

    draws_custom = orthogonal_random_directions(direction, seeds=[1, 2, 3])
    assert [s for s, _ in draws_custom] == [1, 2, 3]
    for _, cand in draws_custom:
        assert max_abs_cosine_to_direction(direction, cand) < 1e-5
        assert float(cand.norm().item()) == pytest.approx(float(direction.norm().item()), rel=1e-5)

    assert len(orthogonal_random_directions(direction)) == 20
    with pytest.raises(ValueError, match="does not match n_draws"):
        orthogonal_random_directions(direction, n_draws=5, seeds=[1, 2, 3])
