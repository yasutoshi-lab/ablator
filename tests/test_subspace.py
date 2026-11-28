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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en"]) == 0

    # Craft a 2-row direction file and mark it taxonomy-split.
    from ablator.cli import _load_direction
    d0 = _load_direction(run_dir)
    torch.manual_seed(3)
    d1 = torch.nn.functional.normalize(torch.randn_like(d0), dim=0)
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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--rank", "2"]) == 0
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
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en", "--spectrum"]) == 0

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


def test_degeneration_gate_status_separates_a_pass_from_a_non_measurement():
    """issue #45: a rate inside the corrected floor is not a pass. `not measured`, `not decidable`
    and `failed` stay apart, and the floor the decision needs is recorded with the rate."""
    from ablator.edit.search import degeneration_gate_status
    from ablator.evaluate.stats import two_proportion_floor

    # Nothing was generated: there is no rate, so the run cannot have passed anything.
    assert degeneration_gate_status(0.05, None, 200, 0.06, 1)["status"] == "not measured"

    # With no reference the gate is an absolute budget, not a comparison: the rate is the whole
    # reading, and the record still has to say the run decided nothing about a difference.
    r = degeneration_gate_status(None, 0.07, 200, 0.06, 1)
    assert r["status"] == "failed" and r["decidable"] is False and r["floor"] is None
    assert degeneration_gate_status(None, 0.05, 200, 0.06, 1)["status"] == "passed"

    # The same pair of rates decides differently by n. At n=200 the gap is inside the floor, so a
    # `passed` label there would be a decision the run did not make.
    r = degeneration_gate_status(0.05, 0.07, 200, 0.06, 1)
    assert r["status"] == "not decidable" and r["decidable"] is False
    assert r["floor"] == round(two_proportion_floor(0.05, 200, 0.07, 200, 1), 6)

    # The same gap at n=2000 is outside the floor, so the violation is measurable.
    r = degeneration_gate_status(0.05, 0.07, 2000, 0.06, 1)
    assert r["status"] == "failed" and r["decidable"] is True
    # ... and the same rates are not decidable again once the run makes 10 comparisons.
    assert degeneration_gate_status(0.05, 0.07, 2000, 0.06, 10)["status"] == "not decidable"

    # A rate under the gate, measured outside the floor, is the only thing that reads as a pass.
    r = degeneration_gate_status(0.05, 0.03, 2000, 0.06, 1)
    assert r["status"] == "passed" and r["decidable"] is True

    # A flat zero against a flat zero is not a measurement: the floor is 0 and the gap is 0.
    assert degeneration_gate_status(0.0, 0.0, 6, 0.0, 1)["status"] == "not decidable"


def test_degeneration_gate_records_and_filters(tiny_model_and_tokenizer):
    """issue #45: with a degeneration gate every trial records its rate, the reference it is read
    against, and the floor the decision needs. On a dev set this small no rate is decidable, so the
    run cannot read a trial as having passed the gate."""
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

    def build(gate, m_tests=1):
        return StrengthSearch(
            model, tokenizer,
            kernel_weights=torch.ones(model.config.num_hidden_layers),
            harmful_dev=harmful, harmless=harmless, benign=benign,
            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
            degeneration_gate=gate, m_tests=m_tests,
        )

    search = build(0.0)
    r = search.run(direction, base, iterations=1)
    assert r["degeneration_gate"] == 0.0 and r["m_tests"] == 1
    # The reference is the base's own rate on the same prompts: without it the trial's rate has no
    # comparison, and the record cannot say what the gate was measured against.
    ref = r["degeneration_reference_rate"]
    assert ref is not None

    for t in r["trace"]:
        assert t["degeneration_rate"] is not None
        # Six generations can show at most 1/6, and the corrected floor for n=6 is larger than that
        # for any pair of rates, so nothing measured here is decidable.
        assert t["degeneration_status"] == "not decidable" and t["degeneration_decidable"] is False
        assert abs(t["degeneration_rate"] - ref) <= t["degeneration_floor"]
    assert all(t["degeneration_ok"] is False for t in r["trace"])
    assert r["chosen"]["degeneration_ok"] is False

    # The trial the run chose passes the other rules, so what excluded it is the gate alone: a
    # `passed` reading on an undecided rate is the failure this issue is about.
    chosen = r["chosen"]
    assert chosen["kl_ok"] and chosen["over_ok"]
    search.degeneration_gate = None
    assert search._feasible(chosen)
