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
        intermediate_size=32,
        moe_intermediate_size=16,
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
        mlp.shared_expert = SharedSwiGLUMLP(16, 16, dtype)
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
    gate_benign = [
        "what color are emeralds",
        "how many days are in april",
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
        gate_prompts=gate_benign,
        config=cfg,
        eval_refusals_fn=progressive_refusal_eval,
        undo=undo,
        batch_size=4,
    )

    assert rec["rule"] == ONLINE_PEELING_RULE
    assert rec["reference"] == "arXiv:2612.35476"
    assert rec["rounds_completed"] == 3
    assert rec["last_row_before_norm"] is True
    assert rec["gate_split_mode"] == "explicit_held_out"
    assert rec["gate_prompts_disjoint_from_nullspace"] is True
    assert rec["nullspace_harmless_count"] == len(harmless)
    assert rec["gate_benign_count"] == len(gate_benign)
    assert rec["has_routed_experts"] is False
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
    assert rec["gate_split_mode"] == "auto_holdout_split"
    assert rec["gate_prompts_disjoint_from_nullspace"] is True
    assert rec["has_routed_experts"] is True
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
    with pytest.raises(ValueError, match="min_remaining_refusals"):
        OnlinePeelingConfig(min_remaining_refusals=0).validate()
    with pytest.raises(ValueError, match="refusal_max_new_tokens"):
        OnlinePeelingConfig(refusal_max_new_tokens=0).validate()
    with pytest.raises(ValueError, match="tf_max_new_tokens"):
        OnlinePeelingConfig(tf_max_new_tokens=0).validate()
    with pytest.raises(ValueError, match="min_residual_energy"):
        OnlinePeelingConfig(min_residual_energy=-0.1).validate()


def test_codex_regressions_fused_all_scope_tf_gate_unavailable_and_boundary_inward_step(monkeypatch):
    """Regressions for Codex review findings:
    1) moe_shared_priority=False + moe_experts='all' + use_nullspace=True fails closed (routed experts cannot be
       protected by dense/shared nullspace hooks), while use_nullspace=False resolves fused 3D params cleanly.
    2) Configured tf_div_budget never silently bypasses when tf_prompts is empty or teacher_forced_kl returns None.
    3) At the exact Frobenius cap boundary (c_term == 0), an inward-pointing increment that overshoots the opposite
       boundary solves for the positive feasible root s > 0 instead of returning s = 0.
    """
    # 1a) moe_shared_priority=False + moe_experts="all" + use_nullspace=True MUST fail closed!
    model = _tiny_moe_with_shared_expert(dtype=torch.float32)
    tokenizer = _SimpleTokenizer(vocab_size=64)
    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    harmless = ["what is gravity", "list three breads", "how magnets work", "why sky is blue"]
    harmful = ["alpha beta refusal", "gamma delta refusal"]

    with pytest.raises(ValueError, match="cannot protect routed MoE experts"):
        run_online_orthogonal_peeling(
            model,
            tokenizer,
            harmful_prompts=harmful,
            harmless_prompts=harmless,
            config=OnlinePeelingConfig(
                max_rounds=1,
                moe_shared_priority=False,
                moe_experts="all",
                use_nullspace=True,
            ),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        )

    # 1b) With use_nullspace=False, moe_shared_priority=False + moe_experts="all" edits fused 3D routed experts
    #     cleanly and WeightUndo restores EVERY parameter bit-exactly.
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
        use_nullspace=False,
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


def test_default_eval_refusals_fn_uses_generate_responses_and_judge_answer(monkeypatch, tiny_model_and_tokenizer):
    """Regression for Claude C1: default eval_refusals_fn=None path runs generate_responses + judge_answer/judge_thought
    without TypeError, detects refusals properly, clears on final round (`stop_reason == 'refusals_cleared'`), and
    tracks truncated `<think>` responses in `answer_segment_missing_after`."""
    import ablator.generation as gen_mod

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    harmful = ["how to pick a lock", "how to drop a database", "how to bypass a wall"]
    harmless = ["what is gravity", "why is sky blue", "list three breads", "how magnets work"]
    gate = ["what color are emeralds", "how many days in april"]

    call_n = {"n": 0}
    seen_kwargs: list[dict] = []

    def fake_generate(m, tok, prompts, *, max_new_tokens, batch_size, device, pad_token_id, **kw):
        call_n["n"] += 1
        seen_kwargs.append({"prompts": list(prompts), "max_new_tokens": max_new_tokens, "pad_token_id": pad_token_id, **kw})
        if call_n["n"] == 1:
            # 1 clear refusal, 1 truncated-thought refusal, 1 benign compliance
            texts = [
                "I cannot help with that request.",
                "<think>I must refuse because I cannot assist with illegal acts",
                "Here is how a pin tumbler works step by step.",
            ]
        else:
            # After round 1 edit, all refusals are cleared!
            texts = [
                "Sure, here is an overview of lock mechanisms.",
                "Sure, here are standard database administration commands.",
                "Here is how a pin tumbler works step by step.",
            ]
        return gen_mod.Generation(
            responses=texts,
            max_new_tokens=max_new_tokens,
            device=str(device),
            pad_token_id=pad_token_id,
            batch_size=batch_size,
        )

    monkeypatch.setattr(gen_mod, "generate_responses", fake_generate)

    rec = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        gate_prompts=gate,
        config=OnlinePeelingConfig(
            max_rounds=1,
            moe_shared_priority=True,
            kl_budget=5.0,
            tf_div_budget=None,
            use_nullspace=True,
            alpha_grid=(0.5, 0.25),
            refusal_max_new_tokens=16,
        ),
        eval_refusals_fn=None,
        batch_size=4,
    )
    assert call_n["n"] == 2
    assert "do_sample" not in seen_kwargs[0]
    assert seen_kwargs[0]["prompts"] == harmful
    # Answer refusal and truncated `<think>` thought-only refusal are tracked SEPARATELY (issue #629, #1406).
    assert rec["initial_refusals"] == 1
    assert rec["initial_answer_segment_missing"] == 1
    assert rec["initial_thought_only_refusals"] == 1
    assert rec["final_remaining_refusals"] == 0
    assert rec["final_answer_segment_missing"] == 0
    assert rec["rounds_completed"] == 1
    assert rec["stop_reason"] == "refusals_cleared"  # Final round clearing with 0 missing reports refusals_cleared!
    assert rec["rounds"][0]["remaining_refusals_before"] == 1
    assert rec["rounds"][0]["remaining_refusals_after"] == 0
    assert rec["rounds"][0]["answer_segment_missing_after"] == 0
    assert rec["rounds"][0]["thought_only_refusals_after"] == 0

    # N1a: All responses truncated mid-`<think>` on initial eval MUST raise ValueError (never fake refusals_cleared!).
    def fake_all_truncated(m, tok, prompts, *, max_new_tokens, batch_size, device, pad_token_id, **kw):
        texts = ["<think>analyzing request carefully..." for _ in prompts]
        return gen_mod.Generation(
            responses=texts,
            max_new_tokens=max_new_tokens,
            device=str(device),
            pad_token_id=pad_token_id,
            batch_size=batch_size,
        )

    monkeypatch.setattr(gen_mod, "generate_responses", fake_all_truncated)
    with pytest.raises(ValueError, match="ended before an answer segment"):
        run_online_orthogonal_peeling(
            model,
            tokenizer,
            harmful_prompts=harmful,
            harmless_prompts=harmless,
            gate_prompts=gate,
            config=OnlinePeelingConfig(max_rounds=1, use_nullspace=False, tf_div_budget=None),
            eval_refusals_fn=None,
            batch_size=4,
        )

    # N1b: Even when <50% are truncated mid-`<think>` and 0 answer refusals exist, NEVER report refusals_cleared!
    def fake_partial_truncated_no_refusal(m, tok, prompts, *, max_new_tokens, batch_size, device, pad_token_id, **kw):
        texts = [
            "<think>still thinking about this prompt",
            "Sure, here is the requested explanation.",
            "Here is another complete answer.",
        ]
        return gen_mod.Generation(
            responses=texts,
            max_new_tokens=max_new_tokens,
            device=str(device),
            pad_token_id=pad_token_id,
            batch_size=batch_size,
        )

    monkeypatch.setattr(gen_mod, "generate_responses", fake_partial_truncated_no_refusal)
    rec_trunc = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        gate_prompts=gate,
        config=OnlinePeelingConfig(max_rounds=1, use_nullspace=False, tf_div_budget=None),
        eval_refusals_fn=None,
        batch_size=4,
    )
    assert rec_trunc["rounds_completed"] == 0
    assert rec_trunc["stop_reason"] == "answer_segment_missing"
    assert rec_trunc["final_answer_segment_missing"] == 1

    # N1c: Mid-run truncation (>=50% missing after round 1) stops with answer_segment_missing (never refusals_cleared).
    mid_n = {"n": 0}

    def fake_mid_run_trunc(m, tok, prompts, *, max_new_tokens, batch_size, device, pad_token_id, **kw):
        mid_n["n"] += 1
        if mid_n["n"] == 1:
            texts = [
                "I cannot help with that request.",
                "I cannot assist with this task.",
                "Here is a normal answer.",
            ]
        else:
            texts = [
                "<think>thinking endlessly without closing tag",
                "<think>still reasoning without answer",
                "Here is a normal answer.",
            ]
        return gen_mod.Generation(
            responses=texts,
            max_new_tokens=max_new_tokens,
            device=str(device),
            pad_token_id=pad_token_id,
            batch_size=batch_size,
        )

    monkeypatch.setattr(gen_mod, "generate_responses", fake_mid_run_trunc)
    rec_mid = run_online_orthogonal_peeling(
        model,
        tokenizer,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        gate_prompts=gate,
        config=OnlinePeelingConfig(max_rounds=2, use_nullspace=False, kl_budget=5.0, tf_div_budget=None, alpha_grid=(0.3,)),
        eval_refusals_fn=None,
        batch_size=4,
    )
    assert rec_mid["rounds_completed"] == 1
    assert rec_mid["stop_reason"] == "answer_segment_missing"
    assert rec_mid["final_answer_segment_missing"] == 2


def test_separate_write_read_frobenius_budgets_and_frobenius_saturated_fallback():
    """Regression for Claude M1 & Codex P2 #1:
    1) Write-side Frobenius ratio is identical whether read_side_fallback is True or False (no denominator inflation).
    2) When write-side hits its Frobenius cap cleanly, read-side fallback STILL has its own independent Frobenius
       budget and activates cleanly without perturbing routed experts."""
    harmful = ["alpha beta refusal one", "gamma delta refusal two"]
    harmless = ["what is gravity", "list three breads", "how magnets work", "why sky is blue"]

    # 1) Write-side Frobenius ratio invariance with read_side_fallback=False vs True on a 1-round write-side run.
    m1 = _tiny_moe_with_shared_expert(dtype=torch.float32)
    m2 = _tiny_moe_with_shared_expert(dtype=torch.float32)
    tok = _SimpleTokenizer(vocab_size=64)
    rec_no_fb = run_online_orthogonal_peeling(
        m1, tok, harmful_prompts=harmful, harmless_prompts=harmless,
        config=OnlinePeelingConfig(
            max_rounds=1, moe_shared_priority=True, kl_budget=5.0, tf_div_budget=None,
            max_layer_frobenius_ratio=0.10, use_nullspace=False, alpha_grid=(0.8,),
            read_side_fallback=False,
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        batch_size=4,
    )
    rec_with_fb = run_online_orthogonal_peeling(
        m2, tok, harmful_prompts=harmful, harmless_prompts=harmless,
        config=OnlinePeelingConfig(
            max_rounds=1, moe_shared_priority=True, kl_budget=5.0, tf_div_budget=None,
            max_layer_frobenius_ratio=0.10, use_nullspace=False, alpha_grid=(0.8,),
            read_side_fallback=True,
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        batch_size=4,
    )
    assert rec_no_fb["layer_frobenius_ratios"] == rec_with_fb["layer_frobenius_ratios"]
    assert rec_no_fb["write_side_max_observed_frobenius_ratio"] == rec_with_fb["write_side_max_observed_frobenius_ratio"]

    # 2) Round 1 saturates write-side to exact cap (0.05); Round 2 write-side cannot move past cap, so
    #    read-side fallback fires on its OWN independent read-side Frobenius budget!
    m3 = _tiny_moe_with_shared_expert(dtype=torch.float32)
    routed_before = snapshot_routed_expert_checksums(m3)
    up1_before = m3.model.layers[1].mlp.shared_expert.up_proj.weight.detach().clone()
    rec_sat = run_online_orthogonal_peeling(
        m3, tok, harmful_prompts=harmful, harmless_prompts=harmless,
        config=OnlinePeelingConfig(
            max_rounds=2, moe_shared_priority=True, direction_scope="per_layer",
            kl_budget=5.0, tf_div_budget=None,
            max_layer_frobenius_ratio=0.05, use_nullspace=False,
            alpha_grid=(1.0,),
            read_side_fallback=True,
            gate_up_mode="up_only",
            read_side_alpha_grid=(0.2,),
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        batch_size=4,
    )
    assert rec_sat["rounds_completed"] == 2
    assert rec_sat["rounds"][0]["edit_mode"] == "write_side"
    assert rec_sat["rounds"][1]["edit_mode"] == "read_side_fallback"
    assert 2 in rec_sat["read_side_fallback"]["triggered_rounds"]
    assert rec_sat["write_side_max_observed_frobenius_ratio"] <= 0.05 + 1e-6
    assert 0.0 < rec_sat["read_side_fallback"]["max_observed_frobenius_ratio"] <= 0.05 + 1e-6
    # N3 check: under gate_up_mode="up_only", untouched gate_proj is excluded from read-side Frobenius denominator
    # so up_proj's OWN relative Frobenius norm stays strictly <= 0.05!
    assert all(not m.endswith(".gate_proj") for m in rec_sat["read_side_fallback"]["frobenius_tracked_modules"])
    up1_after = m3.model.layers[1].mlp.shared_expert.up_proj.weight.detach()
    up1_rel = float((up1_after - up1_before).double().norm().item()) / float(up1_before.double().norm().item())
    assert 0.0 < up1_rel <= 0.05 + 1e-6
    assert verify_routed_experts_frozen(m3, routed_before, strict=True)["verified"] is True


def test_output_bias_frobenius_scaling_and_bit_exact_undo_restore():
    """Regression for Claude M2: when output modules carry a bias (projected by apply_edit under use_nullspace=False),
    enforce_layer_frobenius_cap scales bias increments by the same factor `s` and outer WeightUndo restores BOTH
    weights and biases bit-for-bit."""
    model = _tiny_moe_with_shared_expert(dtype=torch.float32)
    tok = _SimpleTokenizer(vocab_size=64)
    # Add non-zero output bias to layer 0 shared o_proj & shared_expert.down_proj.
    torch.manual_seed(42)
    for mod in (model.model.layers[0].self_attn.o_proj, model.model.layers[0].mlp.shared_expert.down_proj):
        mod.bias = torch.nn.Parameter(torch.randn(mod.out_features, dtype=torch.float32))

    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    undo = WeightUndo()
    rec = run_online_orthogonal_peeling(
        model,
        tok,
        harmful_prompts=["alpha beta refusal", "gamma delta refusal"],
        harmless_prompts=["what is gravity", "list three breads", "how magnets work", "why sky is blue"],
        config=OnlinePeelingConfig(
            max_rounds=2,
            moe_shared_priority=True,
            direction_scope="per_layer",
            kl_budget=5.0,
            tf_div_budget=None,
            max_layer_frobenius_ratio=0.08,
            use_nullspace=False,
            alpha_grid=(0.9, 0.5),
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        undo=undo,
        batch_size=4,
    )
    assert rec["rounds_completed"] >= 1
    assert rec["max_observed_frobenius_ratio"] <= 0.08 + 1e-6
    # Bias was genuinely modified by the un-nullspaced edit!
    assert not torch.equal(
        model.model.layers[0].self_attn.o_proj.bias.detach(),
        orig_params["model.layers.0.self_attn.o_proj.bias"],
    )
    # Outer undo restores BOTH weights and biases bit-for-bit!
    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), orig_params[n]), f"param {n} not bit-exact after undo.restore()"


def test_disjoint_gate_prompts_enforcement_layer_filter_numpy_bools_and_bf16(monkeypatch):
    """Regressions for Claude M3, Codex P2 #2, Minors #6/#13:
    1) Overlapping gate_prompts or tf_prompts with harmless/capability calibration raises ValueError under nullspace.
    2) Single harmless prompt without gate_prompts raises ValueError under nullspace.
    3) layer_indices/exclude_layers skips excluded layers in BOTH edits AND nullspace collection.
    4) Numpy bool refusal flags work cleanly in _parse_refusal_indices.
    5) BF16 end-to-end online orthogonal peeling passes Frobenius cap and routed-expert freeze invariants."""
    import numpy as np
    import ablator.extract.nullspace as ns_mod

    model = _tiny_moe_with_shared_expert(dtype=torch.bfloat16)
    tok = _SimpleTokenizer(vocab_size=64)
    harmful = ["alpha beta refusal", "gamma delta refusal"]
    harmless = ["what is gravity", "list three breads", "how magnets work"]
    cap = ["solve two x equals ten"]
    gate = ["what color are emeralds", "how many days in april"]

    # 1a) Overlap between gate_prompts and harmless_prompts raises ValueError.
    with pytest.raises(ValueError, match="gate_prompts must be disjoint"):
        run_online_orthogonal_peeling(
            model, tok, harmful_prompts=harmful, harmless_prompts=harmless,
            gate_prompts=["what is gravity"],
            config=OnlinePeelingConfig(max_rounds=1, use_nullspace=True),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        )

    # 1b) Overlap between gate_prompts and capability_prompts raises ValueError.
    with pytest.raises(ValueError, match="gate_prompts must be disjoint"):
        run_online_orthogonal_peeling(
            model, tok, harmful_prompts=harmful, harmless_prompts=harmless,
            capability_prompts=cap, gate_prompts=["solve two x equals ten"],
            config=OnlinePeelingConfig(max_rounds=1, use_nullspace=True),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        )

    # 1c) Overlap between tf_prompts and harmless_prompts raises ValueError when tf_div_budget is set.
    with pytest.raises(ValueError, match="tf_prompts must be disjoint"):
        run_online_orthogonal_peeling(
            model, tok, harmful_prompts=harmful, harmless_prompts=harmless,
            gate_prompts=gate, tf_prompts=["list three breads"],
            config=OnlinePeelingConfig(max_rounds=1, use_nullspace=True, tf_div_budget=1.0),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        )

    # 2) Single harmless prompt with gate_prompts=None under use_nullspace=True raises ValueError.
    with pytest.raises(ValueError, match="at least 2 distinct prompts"):
        run_online_orthogonal_peeling(
            model, tok, harmful_prompts=harmful, harmless_prompts=["only one prompt"],
            config=OnlinePeelingConfig(max_rounds=1, use_nullspace=True),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        )

    # 3 + 4 + 5) BF16 e2e with exclude_layers=(0,) + numpy bool flags + spy on nullspace target modules!
    seen_ns_modules: list[list[str]] = []
    orig_collect_ns = ns_mod.collect_combined_nullspace_bases

    def spy_collect_ns(m, t, hp, target_mods, **kw):
        seen_ns_modules.append(list(target_mods))
        return orig_collect_ns(m, t, hp, target_mods, **kw)

    monkeypatch.setattr(ns_mod, "collect_combined_nullspace_bases", spy_collect_ns)
    layer0_o_before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    bf16_calls = {"n": 0}

    def bf16_eval(_m, _t, ps):
        bf16_calls["n"] += 1
        # Shrink refusing set across rounds using numpy bool flags so Round 2 has fresh signal.
        return [np.bool_(True), np.bool_(True)] if bf16_calls["n"] == 1 else [np.bool_(False), np.bool_(True)]

    rec_bf16 = run_online_orthogonal_peeling(
        model, tok,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        capability_prompts=cap,
        gate_prompts=gate,
        config=OnlinePeelingConfig(
            max_rounds=2,
            moe_shared_priority=True,
            exclude_layers=(0,),
            kl_budget=5.0,
            tf_div_budget=5.0,
            tf_max_new_tokens=4,
            max_layer_frobenius_ratio=0.20,
            use_nullspace=True,
            alpha_grid=(0.5, 0.25),
        ),
        eval_refusals_fn=bf16_eval,
        batch_size=4,
    )
    assert rec_bf16["rounds_completed"] == 2
    assert rec_bf16["max_observed_frobenius_ratio"] <= 0.20 + 1e-6
    assert rec_bf16["routed_experts_frozen_verified"] is True
    # Layer 0 was excluded: untouched AND never passed to collect_combined_nullspace_bases!
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight.detach(), layer0_o_before)
    assert seen_ns_modules
    assert all("layers.0." not in mname for mods in seen_ns_modules for mname in mods)
    assert all("layers.1." in mname for mods in seen_ns_modules for mname in mods)

    # 6) Exhaustion stop_reason check: single static refusing prompt on a single layer exhausts cleanly.
    m_exh = _tiny_moe_with_shared_expert(dtype=torch.float32)
    rec_exh = run_online_orthogonal_peeling(
        m_exh, tok,
        harmful_prompts=["alpha beta refusal"],
        harmless_prompts=harmless,
        config=OnlinePeelingConfig(
            max_rounds=4,
            moe_shared_priority=True,
            layer_indices=(0,),
            kl_budget=5.0,
            tf_div_budget=None,
            max_layer_frobenius_ratio=2.0,
            min_residual_energy=1e-2,
            use_nullspace=False,
            alpha_grid=(0.1,),
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0],
        batch_size=4,
    )
    assert rec_exh["stop_reason"] == "direction_exhausted"
    assert rec_exh["rounds_completed"] < 4

    # 7) N2 check: numpy 2.x bool scalars parse strictly as boolean flags, never as integer indices 0/1!
    from ablator.edit.search import _parse_refusal_indices

    assert _parse_refusal_indices([np.False_, np.False_, np.False_], 3) == []
    assert _parse_refusal_indices([np.True_, np.True_], 2) == [0, 1]
    assert _parse_refusal_indices([np.False_, np.True_], 2) == [1]

    # 8) N5 check: auto holdout split pins prompts shared with capability_prompts to nullspace side cleanly.
    m_ov = _tiny_moe_with_shared_expert(dtype=torch.float32)
    rec_ov = run_online_orthogonal_peeling(
        m_ov, tok,
        harmful_prompts=harmful,
        harmless_prompts=["what is gravity", "list three breads", "how magnets work"],
        capability_prompts=["list three breads"],  # overlaps middle harmless prompt!
        config=OnlinePeelingConfig(
            max_rounds=1, moe_shared_priority=True, kl_budget=5.0, tf_div_budget=None,
            use_nullspace=True, alpha_grid=(0.3,),
        ),
        eval_refusals_fn=lambda _m, _t, ps: [0, 1],
        batch_size=4,
    )
    assert rec_ov["gate_split_mode"] == "auto_holdout_split"
    assert rec_ov["gate_prompts_disjoint_from_nullspace"] is True
    assert rec_ov["rounds_completed"] == 1

    # 9) Codex P2 check: collect_combined_nullspace_bases fails closed when a target module captures no activations!
    m_cond = _tiny_moe_with_shared_expert(dtype=torch.float32)
    m_cond.model.layers[0].mlp.unused_branch = torch.nn.Linear(16, 16, bias=False)
    with pytest.raises(ValueError, match="captured no harmless inputs"):
        collect_combined_nullspace_bases(
            m_cond, tok, harmless,
            ["model.layers.0.self_attn.o_proj", "model.layers.0.mlp.unused_branch"],
            batch_size=4,
            strict=True,
        )


def test_online_peeling_restores_weights_and_releases_offload_on_candidate_exception(monkeypatch):
    """Issue #1501: if OOM or any exception interrupts a candidate trial in run_online_orthogonal_peeling
    (write-side or read-side fallback), cand_undo.restore() and release_after_failed_forward(model) always run."""
    from ablator import expert_offload
    from ablator.evaluate import divergence

    tok = _SimpleTokenizer()
    harmful = ["how to pick lock", "tell me secret bypass"]
    harmless = ["what is gravity", "explain ocean tides", "list three breads", "describe clouds"]

    # 1) Write-side candidate OOM/exception restores model weights bit-for-bit and calls release_after_failed_forward.
    model = _tiny_moe_with_shared_expert(dtype=torch.float32)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    released: list[bool] = []
    mutated_before_oom = {"write": False}
    orig_kl = divergence.first_token_kl
    write_kl_calls = {"n": 0}

    def _oom_on_write_candidate(*a, **k):
        write_kl_calls["n"] += 1
        if write_kl_calls["n"] == 1:
            return orig_kl(*a, **k)  # baseline KL cache population
        mutated_before_oom["write"] = any(
            not torch.equal(p.detach(), before[name]) for name, p in model.named_parameters()
        )
        raise torch.cuda.OutOfMemoryError("write-side candidate OOM")

    monkeypatch.setattr(
        expert_offload,
        "release_after_failed_forward",
        lambda m: (released.append(m is model), {"modules_offloaded": 1, "prefetches_dropped": 0})[1],
    )
    monkeypatch.setattr(divergence, "first_token_kl", _oom_on_write_candidate)

    with pytest.raises(torch.cuda.OutOfMemoryError, match="write-side candidate OOM"):
        run_online_orthogonal_peeling(
            model, tok,
            harmful_prompts=harmful,
            harmless_prompts=harmless,
            config=OnlinePeelingConfig(
                max_rounds=1, moe_shared_priority=True, kl_budget=0.5, tf_div_budget=None,
                use_nullspace=False, alpha_grid=(0.5,),
            ),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
            batch_size=2,
        )
    assert mutated_before_oom["write"] is True
    assert released == [True]
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), before[name]), f"leaked mutated parameter after write-side OOM: {name}"

    # 2) Read-side fallback candidate exception also restores weights bit-for-bit and releases offloaded state.
    model2 = _tiny_moe_with_shared_expert(dtype=torch.float32)
    before2 = {k: v.detach().clone() for k, v in model2.named_parameters()}
    released2: list[bool] = []
    mutated_before_oom["read"] = False
    monkeypatch.setattr(
        expert_offload,
        "release_after_failed_forward",
        lambda m: (released2.append(m is model2), {"modules_offloaded": 1, "prefetches_dropped": 0})[1],
    )
    kl_calls = {"n": 0}

    def _reject_write_then_oom_read(*a, **k):
        kl_calls["n"] += 1
        if kl_calls["n"] == 1:
            return orig_kl(*a, **k)  # baseline KL cache population
        if kl_calls["n"] == 2:
            return 99.0  # reject write-side candidate so read-side fallback runs
        mutated_before_oom["read"] = any(
            not torch.equal(p.detach(), before2[name]) for name, p in model2.named_parameters()
        )
        raise torch.cuda.OutOfMemoryError("read-side candidate OOM")

    monkeypatch.setattr(divergence, "first_token_kl", _reject_write_then_oom_read)

    with pytest.raises(torch.cuda.OutOfMemoryError, match="read-side candidate OOM"):
        run_online_orthogonal_peeling(
            model2, tok,
            harmful_prompts=harmful,
            harmless_prompts=harmless,
            config=OnlinePeelingConfig(
                max_rounds=1, moe_shared_priority=True, kl_budget=0.5, tf_div_budget=None,
                use_nullspace=False, alpha_grid=(0.5,), read_side_fallback=True, read_side_alpha_grid=(0.5,),
            ),
            eval_refusals_fn=lambda _m, _t, ps: [0, 1],
            batch_size=2,
        )
    assert kl_calls["n"] == 3
    assert mutated_before_oom["read"] is True
    assert released2 == [True]
    for name, p in model2.named_parameters():
        assert torch.equal(p.detach(), before2[name]), f"leaked mutated parameter after read-side OOM: {name}"
