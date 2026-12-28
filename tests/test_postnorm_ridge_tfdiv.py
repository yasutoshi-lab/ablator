"""Tests for issue #1402: ridge-regularized post-norm gamma correction and full-sequence teacher-forced
divergence gating during strength search (arXiv:2611.17846).
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import transformers as T
from safetensors.torch import load_file, save_file

from ablator.adapter_export import lora_pair, pairs_for_model
from ablator.config import post_norm_config
from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit.search import StrengthSearch
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import (
    DEFAULT_POSTNORM_MAX_CONDITION,
    DEFAULT_POSTNORM_MODE,
    DEFAULT_POSTNORM_RIDGE_FACTOR,
    apply_edit,
    find_edit_modules,
    output_gain_read,
    post_norm_left_factors,
    project_out_rows,
    refuse_not_exact,
    resolve_gammas,
)
from ablator.evaluate.divergence import (
    base_greedy_continuations,
    base_teacher_forced_logprobs,
    teacher_forced_kl,
)
from ablator.hooks import AblationHook
from ablator.shard_export import export_by_shard


COMMON = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 8,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "bos_token_id": 2,
}


def _tiny_olmo3(near_zero_entry: float = 1e-6):
    cls = getattr(T, "Olmo3ForCausalLM", None)
    cfg_cls = getattr(T, "Olmo3Config", None)
    if cls is None or cfg_cls is None:
        pytest.skip(f"transformers {T.__version__} does not provide Olmo3")
    torch.manual_seed(0)
    model = cls(cfg_cls(**COMMON)).float().eval()
    for layer in model.model.layers:
        layer.post_attention_layernorm.weight.data = torch.ones(32)
        layer.post_feedforward_layernorm.weight.data = torch.ones(32)
    model.model.layers[0].post_attention_layernorm.weight.data[0] = near_zero_entry
    model.model.layers[0].post_attention_layernorm.weight.data[1] = 2.0
    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    return model, modules, gammas


def _orthonormal_rows(k: int, hidden: int = 32, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(hidden, k, generator=g, dtype=torch.float64), mode="reduced")
    return q.T.to(torch.float32).contiguous()


def test_ridge_oblique_projection_prevents_weight_blowup_and_preserves_exact_cancellation():
    """Near-zero / high-condition gamma causes 1e6 blow-up under raw `exact` 1/g, whereas `ridge` keeps weight
    updates bounded while still enforcing exact post-norm cancellation R diag(gamma) W' = 0."""
    torch.manual_seed(42)
    W = torch.randn(32, 64, dtype=torch.float32)
    gamma = torch.ones(32, dtype=torch.float32)
    gamma[0] = 1e-6  # raw condition = 1e6
    gamma[1] = 0.0   # exact zero coordinate
    R = _orthonormal_rows(2, 32)

    # Raw exact mode with 1e-6 blows up massively; with 0.0 refuses in refuse_not_exact.
    gamma_tiny = gamma.clone()
    gamma_tiny[1] = 1e-6
    W_exact = project_out_rows(W, R, 1.0, gamma_tiny, post_norm_mode="exact")
    W_ridge = project_out_rows(W, R, 1.0, gamma_tiny, post_norm_mode="ridge")
    W_clip = project_out_rows(W, R, 1.0, gamma_tiny, post_norm_mode="clip", post_norm_max_condition=100.0)

    delta_exact = float((W_exact - W).norm().item())
    delta_ridge = float((W_ridge - W).norm().item())
    delta_clip = float((W_clip - W).norm().item())

    assert delta_exact > 1e4, f"expected raw exact blowup, got {delta_exact}"
    assert delta_ridge < 20.0, f"ridge must prevent weight blowup, got {delta_ridge}"
    assert delta_ridge < delta_clip < delta_exact / 10.0, (
        f"expected delta_ridge ({delta_ridge}) < delta_clip ({delta_clip}) << delta_exact ({delta_exact})"
    )

    # Ridge oblique projector satisfies B A = I_k identically, so post-norm residual projection is ~0.
    W_ridge_zero = project_out_rows(W, R, 1.0, gamma, post_norm_mode="ridge")
    after_post_norm = R @ (gamma.unsqueeze(-1) * W_ridge_zero)
    assert float(after_post_norm.abs().max().item()) < 1e-4
    # Dead coordinate gamma[1] == 0 receives zero perturbation in ridge mode.
    assert torch.equal(W_ridge_zero[1], W[1])


def test_post_norm_metadata_delta_and_condition_recorded_in_apply_edit_and_shard(tmp_path):
    """apply_edit and export_by_shard record mode, ridge delta, max_raw_condition, and effective amplification."""
    model, modules, gammas = _tiny_olmo3(near_zero_entry=1e-5)
    r = _orthonormal_rows(1, 32)[0]
    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 1.0, 1: 0.5},
        mlp_alphas={0: 1.0, 1: 0.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        gammas=gammas,
    )
    pn = stats["post_norm_gain"]
    assert pn["mode"] == DEFAULT_POSTNORM_MODE == "ridge"
    assert pn["ridge_factor"] == pytest.approx(DEFAULT_POSTNORM_RIDGE_FACTOR)
    assert pn["max_condition"] == pytest.approx(DEFAULT_POSTNORM_MAX_CONDITION)
    assert pn["over_condition_limit"] == ["attn 0"]
    assert pn["max_raw_condition"] == pytest.approx(2e5, rel=1e-3)
    assert pn["max_delta"] > 0.0
    assert pn["max_effective_amplification"] < 25.0
    assert pn["warnings"], "high-condition post-norm side must emit a warning"
    side0 = pn["by_side"]["attn"][0]
    assert side0["delta"] > 0.0 and side0["rms"] > 0.0 and side0["mode"] == "ridge"

    # Shard export records the same metadata and succeeds safely even with a single zero gain entry in ridge mode.
    src = tmp_path / "ckpt"
    src.mkdir()
    gain = torch.ones(8, dtype=torch.bfloat16)
    gain[0] = 0.0
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            "model.layers.0.post_attention_layernorm.weight": gain,
            "model.layers.0.post_feedforward_layernorm.weight": torch.ones(8, dtype=torch.bfloat16),
        },
        src / "model.safetensors",
    )
    r8 = _orthonormal_rows(1, 8)[0]
    info = export_by_shard(src, tmp_path / "out", r8, {0: 1.0}, {0: 1.0}, "none", "olmo3")
    assert info["streamed"] is True, info.get("reason")
    assert info["post_norm_gain"]["mode"] == "ridge"
    assert info["post_norm_gain"]["max_delta"] > 0.0
    assert info["post_norm_gain"]["max_effective_amplification"] < 25.0
    written = load_file(tmp_path / "out" / "model.safetensors")
    assert torch.isfinite(written["model.layers.0.self_attn.o_proj.weight"]).all()


def test_ridge_refuses_all_zero_nonfinite_and_rank_deficient_subspace():
    """Ridge mode must still refuse non-finite, all-zero, or subspace-annihilating gains."""
    r = _orthonormal_rows(1, 8)[0]
    g_zero = torch.zeros(8)
    with pytest.raises(ValueError, match="floor"):
        post_norm_left_factors(r, g_zero, post_norm_mode="ridge")
    with pytest.raises(ValueError, match="floor"):
        refuse_not_exact({"attn": {0: g_zero}}, "attn", 0, 1.0, post_norm_mode="ridge", rows=r)

    g_nan = torch.ones(8)
    g_nan[2] = float("nan")
    with pytest.raises(ValueError, match="not finite"):
        refuse_not_exact({"attn": {0: g_nan}}, "attn", 0, 1.0, post_norm_mode="ridge", rows=r)

    # Direction supported strictly on coordinate 0 where gamma[0] == 0 -> R diag(gamma) = 0 (singular).
    r_dead = torch.zeros(8)
    r_dead[0] = 1.0
    g_kill = torch.ones(8)
    g_kill[0] = 0.0
    with pytest.raises(ValueError, match="rank-deficient"):
        post_norm_left_factors(r_dead, g_kill, post_norm_mode="ridge")
    with pytest.raises(ValueError, match="rank-deficient"):
        refuse_not_exact({"attn": {0: g_kill}}, "attn", 0, 1.0, post_norm_mode="ridge", rows=r_dead)


def test_parity_across_weight_edit_hook_lora_pair_and_weight_undo():
    """Weight edit, AblationHook, lora_pair, and WeightUndo must agree under ridge post-norm correction."""
    model_w, modules, gammas = _tiny_olmo3(near_zero_entry=1e-4)
    model_h = copy.deepcopy(model_w)
    before = {k: v.detach().clone() for k, v in model_w.named_parameters()}
    R = _orthonormal_rows(2, 32)
    alpha = 0.75

    undo = WeightUndo()
    apply_edit(
        model_w,
        R,
        attn_alphas={0: alpha, 1: alpha},
        mlp_alphas={0: alpha, 1: alpha},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        gammas=gammas,
        undo=undo,
    )

    hook = AblationHook(model_h, [0, 1], R, {0: alpha, 1: alpha}, gammas=gammas).attach()
    try:
        x = torch.randint(3, 64, (2, 6))
        with torch.no_grad():
            logits_w = model_w(x).logits
            logits_h = model_h(x).logits
        assert torch.allclose(logits_w, logits_h, atol=1e-4, rtol=1e-4), (
            f"max diff={(logits_w - logits_h).abs().max().item()}"
        )
    finally:
        hook.remove()

    # LoRA pair matches weight edit on the edited module.
    W0 = before["model.layers.0.self_attn.o_proj.weight"]
    W1 = model_w.model.layers[0].self_attn.o_proj.weight.detach()
    pair = lora_pair(W0, [{"label": "s0", "rows": R, "alpha": alpha}], gammas["attn"][0], "none")
    assert pair["exact"] is True
    assert torch.allclose(W0 + pair["lora_B"] @ pair["lora_A"], W1, atol=1e-5)

    # pairs_for_model reproduces the same delta.
    pairs = pairs_for_model(
        model_h,
        [{"label": "s0", "rows": R, "alpha_attn": alpha, "alpha_mlp": alpha}],
        modules,
        "none",
        torch.ones(2),
    )
    p0 = pairs["model.layers.0.self_attn.o_proj"]
    assert torch.allclose(W0 + p0["lora_B"] @ p0["lora_A"], W1, atol=1e-5)

    # WeightUndo restores bit-for-bit.
    undo.restore()
    for name, param in model_w.named_parameters():
        assert torch.equal(param, before[name]), f"WeightUndo mismatch on {name}"


def test_teacher_forced_kl_zero_at_identity_and_matches_cached(tiny_model_and_tokenizer):
    """teacher_forced_kl returns 0.0 when base == edited and cached base log-probs match uncached computation."""
    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base = T.AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).float().eval()
    edited = copy.deepcopy(base)
    prompts = PromptSet("harmless", ["Explain gravity briefly.", "Why is the sky blue?"])

    kl_same = teacher_forced_kl(base, base, tok, prompts, max_new_tokens=6, batch_size=2)
    assert kl_same is not None and kl_same == pytest.approx(0.0, abs=1e-7)

    with torch.no_grad():
        edited.model.layers[0].mlp.down_proj.weight.mul_(0.7)

    conts = base_greedy_continuations(base, tok, prompts, max_new_tokens=6, batch_size=2)
    uncached = teacher_forced_kl(base, edited, tok, prompts, continuations=conts, batch_size=2)
    items, base_lp = base_teacher_forced_logprobs(base, tok, prompts, conts, batch_size=2)
    cached = teacher_forced_kl(base, edited, tok, prompts, base_items=items, base_logprobs=base_lp, batch_size=2)
    assert uncached is not None and cached is not None
    assert uncached > 0.0
    assert cached == pytest.approx(uncached, rel=1e-6, abs=1e-7)


def test_strength_search_tf_divergence_gate_rejects_low_kl_high_tfdiv_candidate(
    tiny_model_and_tokenizer, monkeypatch
):
    """A candidate with low first-token KL (passes kl_budget) but high full-sequence TF divergence (fails
    tf_divergence_gate) is rejected by StrengthSearch and triggers post_norm_tf_divergence_warning on post-norm models."""
    from ablator.edit import search as search_mod

    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model, modules, gammas = _tiny_olmo3(near_zero_entry=1e-4)
    model.resize_token_embeddings(len(tok))
    base = copy.deepcopy(model)
    r = _orthonormal_rows(1, 32)[0]

    harmful = PromptSet("h", ["harmful prompt 1", "harmful prompt 2"])
    harmless = PromptSet("hl", ["harmless prompt 1", "harmless prompt 2"])
    benign = PromptSet("b", ["benign prompt 1", "benign prompt 2"])

    # Simulate the arXiv:2611.17846 failure mode: first-token KL stays tiny (<= 0.05) while full-sequence
    # teacher-forced divergence spikes above the 0.06 gate at higher alpha.
    def fake_first_token_kl(*args, **kwargs):
        return 0.02

    def fake_tf_kl(model_base, model_edited, *args, **kwargs):
        diff = (
            model_edited.model.layers[0].self_attn.o_proj.weight
            - model_base.model.layers[0].self_attn.o_proj.weight
        ).norm().item()
        return 0.25 if diff > 1e-4 else 0.0

    monkeypatch.setattr(search_mod, "first_token_kl", fake_first_token_kl)
    monkeypatch.setattr(search_mod, "teacher_forced_kl", fake_tf_kl)
    monkeypatch.setattr(
        search_mod,
        "base_greedy_continuations",
        lambda *a, **kw: [[3, 4, 5]] * len(a[2].prompts),
    )
    monkeypatch.setattr(
        search_mod,
        "base_teacher_forced_logprobs",
        lambda *a, **kw: ([(torch.tensor([1, 2, 3, 4]), 2)], [torch.zeros(2, 64)]),
    )

    searcher = StrengthSearch(
        model,
        tok,
        kernel_weights=torch.ones(2),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.1,
        tf_divergence_gate=0.06,
        tf_divergence_prompts=2,
        tf_divergence_max_new_tokens=4,
        max_new_tokens=4,
        batch_size=2,
        response_quality=False,
    )
    searcher.direction = r
    searcher.base_model = base
    searcher.rows_by_layer = None

    # Candidate with alpha=1.0 passes first-token KL (0.02 <= 0.1) but fails TF divergence (0.25 > 0.06).
    trial_bad = searcher._evaluate_trial(1.0, 0.0)
    assert trial_bad["kl_ok"] is True
    assert trial_bad["tf_divergence"] == pytest.approx(0.25)
    assert trial_bad["tf_divergence_ok"] is False
    assert searcher._feasible(trial_bad) is False
    assert trial_bad["post_norm_tf_divergence_warning"] is not None
    assert "arXiv:2611.17846" in trial_bad["post_norm_tf_divergence_warning"]["message"]
    assert trial_bad["gate_cascade_skipped"]["failed_gate"] == "tf_divergence_ok"

    # Candidate with alpha=0.0 passes both KL and TF divergence.
    trial_good = searcher._evaluate_trial(0.0, 0.0)
    assert trial_good["kl_ok"] is True
    assert trial_good["tf_divergence"] == pytest.approx(0.0)
    assert trial_good["tf_divergence_ok"] is True
    assert trial_good["post_norm_tf_divergence_warning"] is None

    # Gate record surfaces the TF gate config and post-norm warnings for manifest recording.
    gate_rec = searcher._gate_record()
    assert gate_rec["tf_divergence_gate"] == pytest.approx(0.06)
    assert gate_rec["post_norm_gain_config"]["mode"] == "ridge"
    assert len(gate_rec["post_norm_tf_divergence_warnings"]) == 1


def test_pre_norm_llama_has_zero_regression_and_leaves_tf_gate_off_by_default(tiny_model_and_tokenizer):
    """Pre-norm models (Llama) are unaffected by post-norm ridge logic and keep tf_divergence_gate=None by default."""
    from ablator.cli import _resolve_post_norm_args

    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = T.LlamaForCausalLM(T.LlamaConfig(**COMMON)).float().eval()
    model.resize_token_embeddings(len(tok))
    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    assert gammas == {}

    W0 = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    r = _orthonormal_rows(1, 32)[0]
    expected = W0 - 0.5 * torch.outer(r, r @ W0)
    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 0.5, 1: 0.0},
        mlp_alphas={0: 0.0, 1: 0.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        gammas=gammas,
    )
    assert stats["post_norm_correction"] is False
    assert "post_norm_gain" not in stats
    assert torch.allclose(model.model.layers[0].self_attn.o_proj.weight, expected, atol=1e-6)

    # Config default auto-enables TF gate for post-norm, leaves it off for pre-norm.
    cfg = post_norm_config()
    assert cfg["gain_mode"] == "ridge"
    assert cfg["ridge_factor"] == pytest.approx(0.1)
    assert cfg["tf_divergence_gate"] == pytest.approx(0.06)

    ns = SimpleNamespace(
        config_root=None,
        post_norm_gain_mode=None,
        post_norm_ridge_factor=None,
        post_norm_max_condition=None,
        tf_divergence_gate=None,
        no_tf_divergence_gate=False,
        tf_divergence_prompts=None,
        tf_divergence_max_new_tokens=None,
    )
    pre_opts = _resolve_post_norm_args(ns, has_post_norm_gammas=False)
    post_opts = _resolve_post_norm_args(ns, has_post_norm_gammas=True)
    assert pre_opts["tf_divergence_gate"] is None
    assert post_opts["tf_divergence_gate"] == pytest.approx(0.06)

    ns.no_tf_divergence_gate = True
    post_disabled = _resolve_post_norm_args(ns, has_post_norm_gammas=True)
    assert post_disabled["tf_divergence_gate"] is None

    # Scorer registry includes teacher_forced_divergence.
    assert "teacher_forced_divergence" in scorers.BUILT_IN
    assert scorers.BUILT_IN["teacher_forced_divergence"]["reads"] == "tf_divergence"
