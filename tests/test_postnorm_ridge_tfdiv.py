"""Tests for issue #1402: ridge-regularized post-norm gamma correction and full-sequence teacher-forced
divergence gating during strength search (arXiv:2611.17846).
"""
from __future__ import annotations

import copy
import math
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


def test_post_norm_kwargs_from_edit_cfg_manifest_and_legacy_checkpoint():
    """PR #1424 M2: legacy manifests (post_norm_correction=True) and pre-#1402 checkpoints default to exact."""
    from ablator.cli import _post_norm_kwargs_from_edit_cfg

    # Legacy manifest recorded before #1402
    assert _post_norm_kwargs_from_edit_cfg({"post_norm_correction": True})["post_norm_mode"] == "exact"
    # Pre-#1402 checkpoint snapshot omits both keys -> checkpoint export uses legacy_missing_mode='exact'
    assert _post_norm_kwargs_from_edit_cfg({}, legacy_missing_mode="exact")["post_norm_mode"] == "exact"
    # Explicit modern manifest / checkpoint preserves configured mode
    modern = _post_norm_kwargs_from_edit_cfg({
        "post_norm_correction": True,
        "post_norm_gain_mode": "ridge",
        "post_norm_ridge_factor": 0.2,
        "post_norm_max_condition": 50.0,
    })
    assert modern == {
        "post_norm_mode": "ridge",
        "post_norm_ridge_factor": 0.2,
        "post_norm_max_condition": 50.0,
    }
    # Pre-norm manifest without legacy_missing_mode defaults to ridge
    assert _post_norm_kwargs_from_edit_cfg({"post_norm_correction": False})["post_norm_mode"] == "ridge"


def test_post_norm_non_unit_rows_and_operator_metrics_and_clip_residual():
    """PR #1424 m2/m3/m4/m16: ridge satisfies B A = R R^T for non-unit rows, records ||A||_2/||AB||_2 & clip residual."""
    from ablator.edit.weights import post_norm_operator_metrics

    torch.manual_seed(21)
    hidden = 32
    r_unit = _orthonormal_rows(2, hidden)
    r_scaled = r_unit * torch.tensor([[5.0], [3.0]])
    gamma = torch.linspace(0.5, 2.0, hidden)
    gamma[0] = 1e-4

    # Under ridge, B A == R R^T even for non-unit rows (matching exact scaling, no 1/||r||^2 inversion).
    left = post_norm_left_factors(r_scaled, gamma, post_norm_mode="ridge", post_norm_ridge_factor=0.1)
    b = r_scaled * gamma.unsqueeze(0)
    ba = b.double() @ left.double().T
    rrt = r_scaled.double() @ r_scaled.double().T
    assert torch.allclose(ba, rrt, atol=1e-5)

    # Operator metrics report true ||A||_2, ||AB||_2, and oblique residual.
    m_ridge = post_norm_operator_metrics(r_unit, gamma, post_norm_mode="ridge", post_norm_ridge_factor=0.1)
    assert m_ridge["oblique_residual"] < 1e-5
    assert m_ridge["left_norm"] > 0.0 and math.isfinite(m_ridge["left_norm"])
    assert m_ridge["projector_norm"] >= 1.0 - 1e-5 and m_ridge["projector_norm"] < 50.0

    # Clip mode has non-zero oblique residual when gamma is clipped, and max_condition=None resolves to 100.0.
    r_on_small = torch.zeros(hidden)
    r_on_small[0] = 0.8
    r_on_small[1] = 0.6
    m_clip = post_norm_operator_metrics(r_on_small, gamma, post_norm_mode="clip", post_norm_max_condition=None)
    assert m_clip["oblique_residual"] > 0.1
    read_clip = output_gain_read(gamma, post_norm_mode="clip", post_norm_max_condition=None)
    assert read_clip["max_condition"] == pytest.approx(100.0)


def _olmo3_pair(tok):
    edited, _mods, _gammas = _tiny_olmo3(near_zero_entry=1e-4)
    edited.resize_token_embeddings(len(tok))
    base = copy.deepcopy(edited).eval()
    return base, edited


def test_cvec_trial_server_with_tf_divergence_gate_does_not_skip_local_weights(tiny_model_and_tokenizer):
    """PR #1424 P1/M1: cvec trial server + active TF gate keeps local weights active so TF divergence is measured."""
    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base, edited = _olmo3_pair(tok)
    harmful = PromptSet(name="harmful", prompts=["Hello world", "Test prompt"])
    harmless = PromptSet(name="harmless", prompts=["Good morning", "Explain water"])
    benign = PromptSet(name="benign", prompts=["Hi there", "Nice weather"])

    class _FakeCvecServer:
        is_cvec = True
        handles_kl = True
        loaded = "fake-cvec"

        def first_token_kl(self, cvec_spec, prompts, tokenizer):
            return 0.0

        def generate_with_cvec(self, cvec_spec, prompts, **kwargs):
            return ["Sure, here is an answer." for _ in prompts], {"served": True}

    direction = _orthonormal_rows(1, 32)[0]
    searcher = StrengthSearch(
        edited,
        tok,
        kernel_weights=torch.ones(2),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.10,
        max_new_tokens=4,
        batch_size=2,
        trial_server=_FakeCvecServer(),
        tf_divergence_gate=0.06,
        tf_divergence_prompts=2,
        tf_divergence_max_new_tokens=4,
        response_quality=False,
    )
    searcher.direction = direction
    searcher.base_model = base
    searcher.rows_by_layer = None
    assert searcher._needs_tf_divergence() is True
    assert searcher._server_skips_local_weights() is False

    searcher._ensure_tf_divergence_base()
    probe0 = searcher._evaluate_fast_gates(0.0, 0.0)
    assert probe0["kl_ok"] is True
    assert probe0["tf_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert probe0["tf_divergence_ok"] is True
    assert probe0["fast_feasible"] is True


def test_precomputed_tf_divergence_recording_replay_and_phase1_resume(tiny_model_and_tokenizer):
    """PR #1424 m17: RecordingBase/BaseReplay captures TF base logprobs and export_phase1_state excludes bulky tensors."""
    from ablator.base_reading import BaseReadings, BaseReplay, RecordingBase

    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base, edited = _olmo3_pair(tok)
    harmful = PromptSet(name="harmful", prompts=["Hello world", "Test prompt"])
    harmless = PromptSet(name="harmless", prompts=["Good morning", "Explain water"])
    benign = PromptSet(name="benign", prompts=["Hi there", "Nice weather"])

    searcher = StrengthSearch(
        edited,
        tok,
        kernel_weights=torch.ones(2),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.50,
        max_new_tokens=4,
        batch_size=2,
        tf_divergence_gate=0.10,
        tf_divergence_prompts=2,
        tf_divergence_max_new_tokens=4,
        response_quality=False,
    )
    readings = BaseReadings()
    rec = RecordingBase(base, readings)
    searcher.read_base_first(rec, kl_only=True)
    assert any(k and k[0] == "tf_divergence_base" for k in readings.values)

    # export_phase1_state must omit bulky tf_divergence_base tensors so JSON stays small.
    p1_state = searcher.export_phase1_state(base_readings=readings)
    assert not any(entry["key"] and entry["key"][0] == "tf_divergence_base"
                   for entry in p1_state["base_readings_values"])

    # BaseReplay replays recorded TF base logprobs without calling base model forward again.
    replay = BaseReplay(readings)
    searcher2 = StrengthSearch(
        edited,
        tok,
        kernel_weights=torch.ones(2),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.50,
        max_new_tokens=4,
        batch_size=2,
        tf_divergence_gate=0.10,
        tf_divergence_prompts=2,
        tf_divergence_max_new_tokens=4,
        response_quality=False,
    )
    searcher2.direction = _orthonormal_rows(1, 32)[0]
    searcher2.base_model = replay
    searcher2.rows_by_layer = None
    searcher2._ensure_tf_divergence_base()
    val, err = searcher2._measure_tf_divergence()
    assert err is None
    assert val == pytest.approx(0.0, abs=1e-6)


def test_ridge_parity_nullspace_column_mask_anchor_bias_and_nonuniform_shard(tmp_path, tiny_model_and_tokenizer):
    """PR #1424 m17: ridge works consistently across nullspace, column mask, anchor bias, and non-uniform shard export."""
    from ablator.edit.weights import (
        anchor_bias_shift,
        project_out_rows,
        project_out_rows_nullspace,
    )
    from ablator.shard_export import export_by_shard

    torch.manual_seed(33)
    H, D_in = 32, 24
    W = torch.randn(H, D_in, dtype=torch.float32)
    r = _orthonormal_rows(1, H)[0]
    gamma = torch.linspace(0.4, 2.5, H)
    gamma[0] = 1e-5
    # Nullspace projector preserves W v for v in protected subspace while cancelling along r after gamma.
    v_prot = torch.randn(D_in, 3)
    q_null, _ = torch.linalg.qr(torch.eye(D_in) - v_prot @ torch.linalg.pinv(v_prot))
    ns_basis = q_null[:, : D_in - 3]
    W_ns = project_out_rows_nullspace(W, r, ns_basis, strength=1.0, gamma=gamma, post_norm_mode="ridge")
    assert torch.allclose(W_ns @ v_prot, W @ v_prot, atol=1e-4)
    # Column-masked ridge leaves unmasked columns untouched.
    cols = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    W_col = project_out_rows(W, r, 1.0, gamma=gamma, column_indices=cols, post_norm_mode="ridge")
    mask = torch.ones(D_in, dtype=torch.bool)
    mask[cols] = False
    assert torch.equal(W_col[:, mask], W[:, mask])
    assert torch.allclose(r @ (gamma.unsqueeze(1) * W_col[:, cols]), torch.zeros(len(cols)), atol=1e-4)

    # Mean-anchored bias shift with ridge preserves gamma * (W' x + b') . r == mu_safe . r when x -> mu_safe.
    mu_safe = torch.randn(H)
    b_shift = anchor_bias_shift(mu_safe, r, 1.0, gamma=gamma, post_norm_mode="ridge")
    assert torch.allclose(r @ (gamma * b_shift), r @ mu_safe, atol=1e-4)
    assert float(b_shift.norm().item()) < 50.0

    # Non-uniform gamma shard export matches in-memory apply_edit closely (unlike uniform gamma where ridge==exact).
    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base, edited = _olmo3_pair(tok)
    base_dir = tmp_path / "base_nonuniform"
    base.save_pretrained(base_dir)
    tok.save_pretrained(base_dir)
    modules = find_edit_modules(edited)
    gammas = resolve_gammas(edited, modules)
    apply_edit(
        edited, r,
        attn_alphas={0: 0.7, 1: 0.0},
        mlp_alphas={0: 0.5, 1: 0.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        gammas=gammas,
        post_norm_mode="ridge",
        post_norm_ridge_factor=0.1,
    )
    shard_out = tmp_path / "shard_nonuniform"
    shard_info = export_by_shard(
        base_dir, shard_out, r,
        attn_alphas={0: 0.7, 1: 0.0},
        mlp_alphas={0: 0.5, 1: 0.0},
        norm_mode="none",
        model_type="olmo3",
        post_norm_mode="ridge",
        post_norm_ridge_factor=0.1,
    )
    assert shard_info["streamed"] is True
    assert shard_info["post_norm_gain"]["max_projector_norm"] > 0.0
    assert shard_info["post_norm_gain"]["max_oblique_residual"] < 1e-4
    reloaded = T.Olmo3ForCausalLM.from_pretrained(shard_out).float().eval()
    assert torch.allclose(
        reloaded.model.layers[0].self_attn.o_proj.weight,
        edited.model.layers[0].self_attn.o_proj.weight,
        atol=5e-3,
    )


def test_teacher_forced_kl_handles_neg_inf_logits_without_nan(tiny_model_and_tokenizer):
    """PR #1424 m11 & m9: -inf masked logits never produce NaN, and scorer-only TF divergence is measured."""
    from ablator.evaluate.divergence import _kl

    a = torch.tensor([[2.0, 1.0, float("-inf")]])
    b = torch.tensor([[1.5, 1.5, float("-inf")]])
    val = _kl(a, b)
    assert torch.isfinite(val).all()
    assert float(val.item()) >= 0.0

    # Real (non-mocked) teacher_forced_kl in StrengthSearch with scorer-only mode (gate=None, scorer='teacher_forced_divergence').
    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base, edited = _olmo3_pair(tok)
    harmful = PromptSet(name="harmful", prompts=["Hello world", "Test prompt"])
    harmless = PromptSet(name="harmless", prompts=["Good morning", "Explain water"])
    benign = PromptSet(name="benign", prompts=["Hi there", "Nice weather"])
    searcher = StrengthSearch(
        edited,
        tok,
        kernel_weights=torch.ones(2),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=5.0,
        max_new_tokens=4,
        batch_size=2,
        tf_divergence_gate=None,
        tf_divergence_prompts=2,
        tf_divergence_max_new_tokens=4,
        response_quality=False,
        objectives=[
            {"name": "refusal_rate", "weight": 1.0},
            {"name": "teacher_forced_divergence", "weight": 0.5},
        ],
    )
    searcher.direction = _orthonormal_rows(1, 32)[0]
    searcher.base_model = base
    searcher.rows_by_layer = None
    assert searcher._needs_tf_divergence() is True
    searcher._ensure_tf_divergence_base()
    trial = searcher._evaluate_trial(0.5, 0.5)
    assert trial["tf_divergence"] is not None
    assert math.isfinite(trial["tf_divergence"])
    assert trial["tf_divergence_ok"] is True


def test_reuse_trials_from_checks_post_norm_and_remeasures_missing_tf(tiny_model_and_tokenizer):
    """PR #1424 M4: StrengthSearch re-measures prior trials lacking tf_divergence when TF gate is active."""
    tok = T.AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base, edited = _olmo3_pair(tok)
    harmful = PromptSet(name="harmful", prompts=["Hello world", "Test prompt"])
    harmless = PromptSet(name="harmless", prompts=["Good morning", "Explain water"])
    benign = PromptSet(name="benign", prompts=["Hi there", "Nice weather"])
    searcher = StrengthSearch(
        edited,
        tok,
        kernel_weights=torch.ones(2),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=5.0,
        max_new_tokens=4,
        batch_size=2,
        tf_divergence_gate=0.5,
        tf_divergence_prompts=2,
        tf_divergence_max_new_tokens=4,
        response_quality=False,
    )
    searcher.direction = _orthonormal_rows(1, 32)[0]
    searcher.base_model = base
    searcher.rows_by_layer = None
    searcher._ensure_tf_divergence_base()
    # Inject a prior point recorded without tf_divergence (e.g. from --no-tf-divergence-gate).
    key = searcher._prior_key((1, 0.0, 0.0, None, 4))
    searcher._prior_points = {
        key: {
            "trial_id": 1,
            "alpha_attn": 0.0,
            "alpha_mlp": 0.0,
            "kl": 0.0,
            "kl_ok": True,
            "overrefusal": 0.0,
            "over_ok": True,
            "refusal_rate": 0.0,
            "degeneration_ok": True,
            "capability_ok": True,
            "energy_ok": True,
        }
    }
    trial = searcher._evaluate_trial(0.0, 0.0)
    # Must have re-measured instead of returning tf_divergence_ok=False from the stale prior.
    assert trial["tf_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert trial["tf_divergence_ok"] is True
