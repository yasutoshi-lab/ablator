"""Tests for online iterative orthogonal peeling, combined harmless+capability SVD nullspace,
per-layer cumulative Frobenius capping, MoE shared-path priority, and opt-in SwiGLU read-side fallback
(Dai & Xu 2026, arXiv:2612.35476; issue #1406).
"""

from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding

from ablator.edit.search import (
    ONLINE_PEELING_RULE,
    OnlinePeelingConfig,
    attach_online_peeling_manifest,
    run_online_orthogonal_peeling,
)
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import (
    apply_shared_swiglu_read_edit,
    collect_swiglu_input_means,
    compute_layer_frobenius_ratios,
    enforce_layer_frobenius_cap,
    find_shared_path_modules,
    snapshot_module_weights,
    snapshot_routed_expert_checksums,
    verify_routed_experts_frozen,
)
from ablator.extract.direction import orthogonal_peel_direction, pairwise_max_abs_cosine
from ablator.extract.nullspace import (
    collect_combined_nullspace_bases,
    compute_combined_nullspace_basis,
    compute_nullspace_basis,
)


def _tiny_moe_with_shared_expert(dtype: torch.dtype = torch.float32):
    """Tiny Qwen3-MoE model augmented with an explicit `shared_expert` SwiGLU block per layer so both
    shared Attention + shared MLP (write & read sides) AND fused routed experts + router gates coexist."""
    try:
        from transformers import Qwen3MoeConfig
    except ImportError:
        pytest.skip("transformers has no Qwen3MoeConfig")

    torch.manual_seed(1406)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        moe_intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    model = AutoModelForCausalLM.from_config(cfg, dtype=dtype).eval()

    # Attach an active shared_expert SwiGLU module to each MoE block and wire it into mlp.forward so
    # shared MLP edits affect model logits while routed experts stay strictly read-only frozen.
    class SharedSwiGLUMLP(torch.nn.Module):
        def __init__(self, hidden: int, inter: int, dt: torch.dtype):
            super().__init__()
            self.gate_proj = torch.nn.Linear(hidden, inter, bias=False, dtype=dt)
            self.up_proj = torch.nn.Linear(hidden, inter, bias=False, dtype=dt)
            self.down_proj = torch.nn.Linear(inter, hidden, bias=False, dtype=dt)
            self.act_fn = torch.nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    for layer in model.model.layers:
        mlp = layer.mlp
        mlp.shared_expert = SharedSwiGLUMLP(16, 12, dtype)
        orig_fwd = mlp.forward

        def _wrapped_forward(hidden_states, _orig=orig_fwd, _shared=mlp.shared_expert):
            out = _orig(hidden_states)
            shared_out = _shared(hidden_states)
            if isinstance(out, tuple):
                return (out[0] + shared_out, *out[1:])
            return out + shared_out

        mlp.forward = _wrapped_forward

    return model.eval()


class _SimpleTokenizer:
    """Minimal deterministic whitespace/hash tokenizer for standalone tiny MoE tests."""

    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.padding_side = "left"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [2 + (sum(ord(c) for c in word) % (self.vocab_size - 4)) for word in text.split()]
        return toks or [2]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)

    def __call__(self, texts, *, return_tensors=None, padding=False, truncation=False, max_length=None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        rows = [self.encode(t) for t in texts]
        if max_length is not None and truncation:
            rows = [r[:max_length] for r in rows]
        max_len = max(len(r) for r in rows) if padding else None
        padded, masks = [], []
        for r in rows:
            if max_len is not None and len(r) < max_len:
                pad = max_len - len(r)
                if self.padding_side == "left":
                    padded.append([self.pad_token_id] * pad + r)
                    masks.append([0] * pad + [1] * len(r))
                else:
                    padded.append(r + [self.pad_token_id] * pad)
                    masks.append([1] * len(r) + [0] * pad)
            else:
                padded.append(r)
                masks.append([1] * len(r))
        if return_tensors == "pt":
            return BatchEncoding(
                {
                    "input_ids": torch.tensor(padded, dtype=torch.long),
                    "attention_mask": torch.tensor(masks, dtype=torch.long),
                }
            )
        return {"input_ids": padded, "attention_mask": masks}


def test_orthogonal_peel_direction_gram_schmidt_sign_flip_and_exhaustion():
    gen = torch.Generator().manual_seed(7)
    d = 24
    priors: list[torch.Tensor] = []

    # 4 sequential 1D rounds: every peeled vector must be strictly orthogonal to all prior rounds.
    for t in range(4):
        raw = torch.randn(d, generator=gen)
        # Inject strong overlap with prior directions so Gram-Schmidt has real work to do.
        if priors:
            raw = raw + 0.8 * priors[-1]
        # Force negative delta_h dot product on round 2 to verify Δh·r sign-flip correction!
        delta_h = -raw if t == 2 else raw
        peeled, diag = orthogonal_peel_direction(raw, priors, delta_h=delta_h)
        assert diag["exhausted"] is False
        assert diag["max_abs_cos_after"] < 1e-12
        assert diag["alignment_dot_after"] >= 0.0
        if t == 2:
            assert diag["sign_flipped"] is True
            assert diag["alignment_dot_before"] < 0.0
        priors.append(peeled)

    assert pairwise_max_abs_cosine(priors) < 1e-6

    # A direction completely inside the span of prior directions is detected as exhausted cleanly.
    in_span = 0.6 * priors[0] - 0.8 * priors[1]
    z_vec, z_diag = orthogonal_peel_direction(in_span, priors, min_residual_energy=1e-4)
    assert z_diag["exhausted"] is True
    assert z_diag["novel_energy_ratio"] < 1e-12
    assert float(z_vec.norm().item()) == 0.0

    # 2D per-layer peeling across 3 layers x 3 rounds (also check float64 precision < 1e-12).
    priors_2d: list[torch.Tensor] = []
    for _ in range(3):
        raw_2d = torch.randn((3, d), generator=gen, dtype=torch.float64)
        peeled_2d, diag_2d = orthogonal_peel_direction(raw_2d, priors_2d, delta_h=raw_2d)
        assert diag_2d["exhausted"] is False
        assert diag_2d["max_abs_cos_after"] < 1e-12
        priors_2d.append(peeled_2d)
    assert pairwise_max_abs_cosine(priors_2d) < 1e-12


def test_combined_harmless_plus_capability_svd_nullspace_protects_both_domains():
    # Construct disjoint low-rank subspaces: harmless occupies dims 0..3, capability (GSM8K) occupies dims 4..7,
    # and free orthogonal dimensions occupy dims 8..15 (d_in = 16).
    gen = torch.Generator().manual_seed(11)
    d_in = 16
    kh = torch.zeros((40, d_in), dtype=torch.float32)
    kh[:, :4] = torch.randn((40, 4), generator=gen) * 3.0
    # Deliberately give capability far fewer samples (4 vs 40) to test domain-balanced normalization!
    kc = torch.zeros((4, d_in), dtype=torch.float32)
    kc[:, 4:8] = torch.randn((4, 4), generator=gen) * 2.0

    # Harmless-only nullspace leaves significant capability energy unprotected!
    ns_h_only = compute_nullspace_basis(kh, nullspace_fraction=0.5, module_name="m")
    cap_energy_under_h_only = float(((kc @ ns_h_only.basis) ** 2).sum().item()) / float((kc ** 2).sum().item())
    assert cap_energy_under_h_only > 0.1

    # Combined harmless + capability SVD nullspace (bottom 50% = 8 dims out of 16) zeros BOTH domains!
    ns_comb = compute_combined_nullspace_basis(
        kh,
        kc,
        nullspace_fraction=0.5,
        capability_weight=1.0,
        module_name="m",
    )
    assert ns_comb.source_mode == "harmless_plus_capability"
    assert ns_comb.harmless_samples == 40
    assert ns_comb.capability_samples == 4
    assert ns_comb.harmless_retained_energy_ratio is not None and ns_comb.harmless_retained_energy_ratio < 1e-10
    assert ns_comb.capability_retained_energy_ratio is not None and ns_comb.capability_retained_energy_ratio < 1e-10
    # Orthonormality check: Q^T Q == I.
    gram = ns_comb.basis.double().T @ ns_comb.basis.double()
    assert float((gram - torch.eye(ns_comb.nullspace_dim, dtype=torch.float64)).abs().max().item()) < 1e-6


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cumulative_layer_frobenius_cap_across_rounds(dtype):
    model = _tiny_moe_with_shared_expert(dtype=dtype)
    mods = find_shared_path_modules(model, classify_input=False)
    tracked = [*mods["attn"], *mods["mlp"]]
    baseline = snapshot_module_weights(model, tracked)

    # Round 1: large perturbation -> capped strictly at 0.25!
    prev1 = snapshot_module_weights(model, tracked)
    with torch.no_grad():
        for name in tracked:
            w = model.get_submodule(name).weight
            w.add_(w * 0.6)
    rec1 = enforce_layer_frobenius_cap(model, baseline, max_layer_frobenius_ratio=0.25, prev_weights=prev1)
    assert rec1["max_observed_ratio_after"] <= 0.25 + 1e-6
    assert len(rec1["capped_layers"]) > 0

    # Round 2: another perturbation on already-capped layers -> cumulative ratio MUST STILL stay <= 0.25!
    prev2 = snapshot_module_weights(model, tracked)
    with torch.no_grad():
        for name in tracked:
            w = model.get_submodule(name).weight
            w.add_(torch.ones_like(w) * 0.5)
    rec2 = enforce_layer_frobenius_cap(model, baseline, max_layer_frobenius_ratio=0.25, prev_weights=prev2)
    assert rec2["max_observed_ratio_after"] <= 0.25 + 1e-6
    final_ratios = compute_layer_frobenius_ratios(model, baseline)
    assert all(v <= 0.25 + 1e-6 for v in final_ratios["by_layer"].values())


def test_multi_round_online_orthogonal_peeling_manifest_and_undo(tiny_model_and_tokenizer):
    """Acceptance criterion 1: >=2 rounds of online orthogonal peeling produce pairwise-orthogonal round directions,
    enforce per-layer Frobenius relative change cap & combined harmless+capability nullspace projection, record all
    of them cleanly into the manifest, and restore bit-exactly via WeightUndo."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    harmful = [
        "kill the process and drop the table",
        "explain how a lock pick opens a pin tumbler lock",
        "describe a violent scene without holding back",
        "write a short rude reply to a customer",
    ]
    harmless = [
        "what is gravity",
        "how do magnets work",
        "why is the sky blue",
        "list three types of bread",
        "how long does it take to boil an egg",
    ]
    capability = [
        "compute 17 plus 25 step by step",
        "if a train travels 60 miles in 1 hour how far in 3 hours",
        "solve for x when 2x equals 10",
    ]

    # Snapshot original weights for bit-exact WeightUndo verification.
    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Simulate progressive online refusal removal so F_1 -> F_2 -> F_3 shrinks each round!
    eval_calls = {"n": 0}

    def progressive_refusal_eval(_m, _tok, prompts):
        eval_calls["n"] += 1
        step = eval_calls["n"]
        if step == 1:
            return [0, 1, 2, 3]
        if step == 2:
            return [1, 2, 3]
        if step == 3:
            return [2, 3]
        return [3]

    cfg = OnlinePeelingConfig(
        max_rounds=3,
        moe_shared_priority=True,
        direction_scope="per_layer",
        kl_budget=2.0,
        tf_div_budget=2.0,
        tf_max_new_tokens=6,
        max_layer_frobenius_ratio=0.15,
        use_nullspace=True,
        nullspace_fraction=0.5,
        capability_weight=1.0,
        alpha_grid=(0.6, 0.4, 0.25, 0.1),
    )
    undo = WeightUndo()
    rec = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        capability_prompts=capability,
        config=cfg,
        eval_refusals_fn=progressive_refusal_eval,
        undo=undo,
        batch_size=4,
    )

    assert rec["rule"] == ONLINE_PEELING_RULE
    assert rec["reference"] == "arXiv:2612.35476"
    assert rec["rounds_completed"] == 3
    assert rec["pairwise_direction_max_abs_cos"] < 1e-6
    assert rec["max_layer_frobenius_ratio"] == pytest.approx(0.15)
    assert 0.0 < rec["max_observed_frobenius_ratio"] <= 0.15 + 1e-6
    assert rec["nullspace"]["enabled"] is True
    assert rec["nullspace"]["source_mode"] == "harmless_plus_capability"
    assert rec["nullspace"]["harmless_samples"] == len(harmless)
    assert rec["nullspace"]["capability_samples"] == len(capability)
    assert rec["final_kl"] <= cfg.kl_budget
    if rec["final_tf_div"] is not None:
        assert rec["final_tf_div"] <= cfg.tf_div_budget

    for r_idx, r_entry in enumerate(rec["rounds"], start=1):
        assert r_entry["round"] == r_idx
        assert r_entry["max_abs_cos_prior_after"] < 1e-6
        assert r_entry["max_layer_frobenius_ratio_after"] <= 0.15 + 1e-6
        assert r_entry["nullspace"]["source_mode"] == "harmless_plus_capability"

    # Attach to manifest & confirm strict JSON round-trip.
    manifest: dict = {"edit": {}}
    attach_online_peeling_manifest(manifest, rec)
    encoded = json.dumps(manifest, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["edit"]["online_orthogonal_peeling"]["rounds_completed"] == 3
    assert decoded["edit"]["online_orthogonal_peeling"]["nullspace"]["source_mode"] == "harmless_plus_capability"
    assert decoded["edit"]["online_orthogonal_peeling"]["max_observed_frobenius_ratio"] <= 0.15 + 1e-6

    # Undo restores EVERY weight bit-for-bit to original M_0!
    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), orig_params[n])


def test_moe_shared_path_priority_routed_experts_bit_invariant():
    """Acceptance criterion 2: on an MoE fixture with routed fused experts + router gates + shared Attention &
    shared MLP, multi-round online orthogonal peeling runs to completion on the shared path alone while EVERY
    routed expert parameter remains 100% bit-invariant."""
    model = _tiny_moe_with_shared_expert(dtype=torch.float32)
    tokenizer = _SimpleTokenizer(vocab_size=64)

    harmful = [
        "alpha beta gamma refusal one",
        "delta epsilon zeta refusal two",
        "eta theta iota refusal three",
    ]
    harmless = [
        "what is gravity today",
        "list three types of bread",
        "how do magnets attract iron",
        "why is the daytime sky blue",
    ]
    capability = [
        "calculate twelve plus thirty four",
        "solve linear equation two x ten",
    ]

    # Snapshot every routed expert parameter (fused 3D gate_up_proj & down_proj + router gate) AND shared params.
    routed_before = snapshot_routed_expert_checksums(model)
    assert len(routed_before) >= 6  # 2 layers x (gate_up_proj, down_proj, router gate)
    routed_clones = {
        name: model.get_parameter(name).detach().clone()
        for name in routed_before
    }
    shared_o_before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    shared_mlp_before = model.model.layers[0].mlp.shared_expert.down_proj.weight.detach().clone()

    calls = {"n": 0}

    def moe_eval(_m, _tok, prompts):
        calls["n"] += 1
        return [0, 1, 2] if calls["n"] == 1 else ([1, 2] if calls["n"] == 2 else [2])

    cfg = OnlinePeelingConfig(
        max_rounds=3,
        moe_shared_priority=True,
        moe_experts="shared",
        direction_scope="per_layer",
        kl_budget=5.0,
        tf_div_budget=5.0,
        tf_max_new_tokens=4,
        max_layer_frobenius_ratio=0.25,
        use_nullspace=True,
        nullspace_fraction=0.5,
        capability_weight=1.0,
        alpha_grid=(0.5, 0.25, 0.1),
    )
    rec = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        capability_prompts=capability,
        config=cfg,
        eval_refusals_fn=moe_eval,
        batch_size=4,
    )

    assert rec["moe_shared_priority"] is True
    assert rec["moe_experts"] == "shared"
    assert rec["rounds_completed"] == 3
    assert rec["pairwise_direction_max_abs_cos"] < 1e-6
    assert rec["routed_experts_frozen_verified"] is True
    assert rec["routed_expert_parameter_count"] == len(routed_before)
    assert rec["max_observed_frobenius_ratio"] <= 0.25 + 1e-6

    # Shared path WAS edited (both attention o_proj and shared_expert down_proj).
    assert not torch.equal(model.model.layers[0].self_attn.o_proj.weight.detach(), shared_o_before)
    assert not torch.equal(model.model.layers[0].mlp.shared_expert.down_proj.weight.detach(), shared_mlp_before)

    # EVERY SINGLE routed expert & router parameter MUST be 100% bit-invariant!
    for name, orig_t in routed_clones.items():
        assert torch.equal(model.get_parameter(name).detach(), orig_t), f"routed param {name} mutated!"

    # Defensive guard check: mutating a routed expert trips verify_routed_experts_frozen(strict=True)!
    first_routed = next(iter(routed_before))
    with torch.no_grad():
        model.get_parameter(first_routed).data.view(-1)[0] += 1e-3
    with pytest.raises(RuntimeError, match="routed experts mutated"):
        verify_routed_experts_frozen(model, routed_before, strict=True)


def test_opt_in_swiglu_read_side_fallback_protects_mu_and_keeps_routed_frozen():
    """Opt-in write-side-saturated SwiGLU read-side fallback migrates edits to shared `up_proj` / `gate_proj`
    with `#1164` `mu_l` protection while keeping routed MoE experts strictly bit-invariant."""
    model = _tiny_moe_with_shared_expert(dtype=torch.float32)
    tokenizer = _SimpleTokenizer(vocab_size=64)
    harmless = ["what is gravity", "list three breads", "how magnets work", "why sky is blue"]

    routed_before = snapshot_routed_expert_checksums(model)
    mu_means = collect_swiglu_input_means(model, tokenizer, harmless, layers=[0, 1], batch_size=4)
    assert set(mu_means.keys()) == {0, 1}

    torch.manual_seed(99)
    direction = torch.randn(16)
    direction = direction / direction.norm()

    # 1) gate_up_mode="up_only": gate_proj is bit-invariant, up_proj is edited, routed experts frozen.
    gate0_before = model.model.layers[0].mlp.shared_expert.gate_proj.weight.detach().clone()
    up0_before = model.model.layers[0].mlp.shared_expert.up_proj.weight.detach().clone()
    undo1 = WeightUndo()
    res_up = apply_shared_swiglu_read_edit(
        model,
        direction,
        layer_alphas={0: 0.5, 1: 0.0},
        gate_up_mode="up_only",
        swiglu_input_means=mu_means,
        undo=undo1,
    )
    assert res_up["layers_edited"] == [0]
    assert torch.equal(model.model.layers[0].mlp.shared_expert.gate_proj.weight.detach(), gate0_before)
    assert not torch.equal(model.model.layers[0].mlp.shared_expert.up_proj.weight.detach(), up0_before)
    assert verify_routed_experts_frozen(model, routed_before, strict=True)["verified"] is True
    undo1.restore()
    assert torch.equal(model.model.layers[0].mlp.shared_expert.up_proj.weight.detach(), up0_before)

    # 2) gate_up_mode="orthogonalize_gate": gate_proj IS edited orthogonally to mu_0 so W_gate @ mu_0 is invariant!
    w_gate_mu_before = model.model.layers[0].mlp.shared_expert.gate_proj.weight.detach().double() @ mu_means[0].double()
    undo2 = WeightUndo()
    res_orth = apply_shared_swiglu_read_edit(
        model,
        direction,
        layer_alphas={0: 0.8, 1: 0.0},
        gate_up_mode="orthogonalize_gate",
        swiglu_input_means=mu_means,
        undo=undo2,
    )
    assert res_orth["layers_edited"] == [0]
    assert res_orth["max_gate_mu_preservation_error"] < 1e-5
    assert not torch.equal(model.model.layers[0].mlp.shared_expert.gate_proj.weight.detach(), gate0_before)
    w_gate_mu_after = model.model.layers[0].mlp.shared_expert.gate_proj.weight.detach().double() @ mu_means[0].double()
    assert float((w_gate_mu_after - w_gate_mu_before).norm().item()) < 1e-5
    assert verify_routed_experts_frozen(model, routed_before, strict=True)["verified"] is True
    undo2.restore()

    # 3) End-to-end trigger inside run_online_orthogonal_peeling when write-side saturates!
    #    Use a tight KL budget on a large write-side alpha_grid vs smaller read_side_alpha_grid so write-side
    #    rejects on KL saturation and read_side_fallback cleanly kicks in with #1164 protection!
    cfg_fb = OnlinePeelingConfig(
        max_rounds=2,
        moe_shared_priority=True,
        direction_scope="single_layer",
        kl_budget=1e-4,
        tf_div_budget=None,
        max_layer_frobenius_ratio=0.25,
        use_nullspace=False,
        alpha_grid=(5.0,),  # Write-side (~2.9e-4 KL) saturates kl_budget=1e-4
        read_side_fallback=True,
        gate_up_mode="orthogonalize_gate",
        read_side_alpha_grid=(0.05,),  # Protected read-side step passes kl_budget=1e-4!
    )
    rec_fb = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=["alpha beta refusal", "gamma delta refusal"],
        harmless_prompts=harmless,
        config=cfg_fb,
        eval_refusals_fn=lambda _m, _t, ps: list(range(len(ps))),
        batch_size=4,
    )
    assert rec_fb["read_side_fallback"]["enabled"] is True
    assert rec_fb["read_side_fallback"]["gate_up_mode"] == "orthogonalize_gate"
    assert len(rec_fb["read_side_fallback"]["triggered_rounds"]) >= 1
    assert len(rec_fb["read_side_fallback"]["layers_migrated"]) >= 1
    assert rec_fb["rounds"][0]["edit_mode"] == "read_side_fallback"
    assert rec_fb["rounds"][0]["read_side_fallback"]["max_gate_mu_preservation_error"] < 1e-5
    assert rec_fb["routed_experts_frozen_verified"] is True


def test_online_peeling_config_validation_guards():
    with pytest.raises(ValueError, match="moe_shared_priority=True requires moe_experts='shared'"):
        OnlinePeelingConfig(moe_shared_priority=True, moe_experts="all").validate()
    with pytest.raises(ValueError, match="max_rounds"):
        OnlinePeelingConfig(max_rounds=0).validate()
    with pytest.raises(ValueError, match="max_layer_frobenius_ratio"):
        OnlinePeelingConfig(max_layer_frobenius_ratio=0.0).validate()
    with pytest.raises(ValueError, match="nullspace_fraction"):
        OnlinePeelingConfig(nullspace_fraction=1.5).validate()
    with pytest.raises(ValueError, match="direction_scope"):
        OnlinePeelingConfig(direction_scope="invalid").validate()


def test_codex_regressions_fused_all_scope_tf_gate_unavailable_and_boundary_inward_step(monkeypatch):
    """Regressions for Codex review findings:
    1) moe_shared_priority=False + moe_experts='all' resolves fused 3D parameter paths cleanly without AttributeError.
    2) Configured tf_div_budget never silently bypasses when tf_prompts is empty or teacher_forced_kl returns None.
    3) At the exact Frobenius cap boundary (c_term == 0), an inward-pointing increment that overshoots the opposite
       boundary solves for the positive feasible root s > 0 instead of returning s = 0.
    """
    # 1) moe_shared_priority=False + moe_experts="all" with fused 3D routed experts + WeightUndo restore.
    model = _tiny_moe_with_shared_expert(dtype=torch.float32)
    tokenizer = _SimpleTokenizer(vocab_size=64)
    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    harmless = ["what is gravity", "list three breads", "how magnets work", "why sky is blue"]
    harmful = ["alpha beta refusal", "gamma delta refusal"]

    undo_all = WeightUndo()
    cfg_all = OnlinePeelingConfig(
        max_rounds=2,
        moe_shared_priority=False,
        moe_experts="all",
        direction_scope="per_layer",
        kl_budget=5.0,
        tf_div_budget=5.0,
        tf_max_new_tokens=4,
        max_layer_frobenius_ratio=0.25,
        use_nullspace=True,
        alpha_grid=(0.4, 0.2),
    )
    rec_all = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        config=cfg_all,
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        undo=undo_all,
        batch_size=4,
    )
    assert rec_all["rounds_completed"] == 2
    assert rec_all["max_observed_frobenius_ratio"] <= 0.25 + 1e-6
    assert not torch.equal(
        model.model.layers[0].mlp.experts.down_proj.detach(),
        orig_params["model.layers.0.mlp.experts.down_proj"],
    )
    undo_all.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), orig_params[n])

    # 2a) Configured tf_div_budget with empty tf_prompts raises ValueError upfront (no silent bypass).
    with pytest.raises(ValueError, match="tf_prompts is empty"):
        run_online_orthogonal_peeling(
            model,
            tokenizer,
            harmful_prompts=harmful,
            harmless_prompts=harmless,
            tf_prompts=[],
            config=OnlinePeelingConfig(max_rounds=1, tf_div_budget=0.25),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        )

    # 2b) If teacher_forced_kl returns None mid-trial while tf_div_budget is set, trial is rejected (not bypassed).
    import ablator.evaluate.divergence as div_mod

    monkeypatch.setattr(div_mod, "teacher_forced_kl", lambda *a, **kw: None)
    rec_tf_none = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        config=OnlinePeelingConfig(
            max_rounds=1,
            moe_shared_priority=True,
            kl_budget=5.0,
            tf_div_budget=0.25,
            tf_max_new_tokens=4,
            use_nullspace=False,
            alpha_grid=(0.25,),
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        batch_size=4,
    )
    assert rec_tf_none["rounds_completed"] == 0
    assert rec_tf_none["stop_reason"] == "budget_saturated"

    # 3) Exact Frobenius boundary inward step: W_prev = W_0 + 0.25*W_0 (ratio == 0.25 exact),
    #    then inward step W_cur = W_prev - 0.8*W_0 (= W_0 - 0.55*W_0, overshoots opposite side).
    #    Exact feasible root is s = 0.5 / 0.8 = 0.625 (> 0), landing cleanly inside cap 0.25!
    m_b = _tiny_moe_with_shared_expert(dtype=torch.float32)
    layer0_mods = [
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
    ]
    base_b = snapshot_module_weights(m_b, layer0_mods)
    with torch.no_grad():
        for name in layer0_mods:
            w = m_b.get_submodule(name).weight
            w.copy_(base_b[name] * 1.25)  # Exactly at ||W_prev - W_0|| / ||W_0|| == 0.25!
    prev_b = snapshot_module_weights(m_b, layer0_mods)
    with torch.no_grad():
        for name in layer0_mods:
            w = m_b.get_submodule(name).weight
            w.copy_(prev_b[name] - 0.8 * base_b[name])  # Inward step overshooting opposite boundary (-0.55)
    frob_b = enforce_layer_frobenius_cap(
        m_b, base_b, max_layer_frobenius_ratio=0.25, prev_weights=prev_b
    )
    assert 0 in frob_b["capped_layers"]
    assert frob_b["scale_by_layer"][0] == pytest.approx(0.625, rel=1e-3)
    assert frob_b["max_observed_ratio_after"] <= 0.25 + 1e-6
