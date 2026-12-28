"""Tests for issue #1407:
1. HaRD OV-priority `targets="out+v"` mode: edits `o_proj`/`down_proj`/`v_proj` (and MLA Value path)
   while keeping `k_proj` and `q_proj` 100% bit-invariant across `apply_edit`, `AblationHook`,
   `CvecHookManager`, and `export_by_shard`; records `fused_qkv_audit` & skip reasons for fused
   `qkv_proj`/`query_key_value`/`Wqkv`/`in_proj_qkv` and VLM Key caveat (`arXiv:2612.28565`).
2. HaRD Eq.1 Harmfulness-then-Refusal Trajectory (`s_a(i) = max_{l in L_a}[cos(x_i^l, mu_a^l) - cos(x_i^l, nu_a^l)]`)
   and harmless 95th-percentile threshold calibration `(tau_h, tau_r)` identifying harmfulness peaks
   (e.g. pos `-6`), model-specific refusal peaks (Llama `-2` vs Qwen `-1`), and mid-prompt jailbreaks,
   plus live-model `select_extraction_position_hard` and `collect_hidden_states(..., token_offset=...)`.
3. Siu et al. (COLM 2026, arXiv:2610.06903) 2-stage backward greedy component & coordinate-axis
   dimension pruning (`alpha=0.95`, `tau=0.05`) with mandatory Stage-2 actual-ASR causal check for
   negative-contribution MLPs (`alpha_c < 0`) and persistence in `manifest.yaml` + `component_core.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from ablator import cli, manifest as manifest_mod
from ablator.data import PromptSet
from ablator.edit.cvec_worker import CvecHookManager, CvecSpec, build_cvec_spec, check_cvec_equivalence
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import (
    INPUT_VALUE_ATTENTION_SUFFIXES,
    TARGETS,
    apply_edit,
    find_edit_modules,
    refuse_empty_input_side,
    target_has_input_side,
)
from ablator.evaluate.component_core import (
    SIU2026_STAGE1_ALPHA,
    SIU2026_STAGE2_TAU,
    prune_coordinate_dimensions,
    run_component_core_sweep,
    run_single_backward_elimination,
)
from ablator.extract.residuals import (
    calibrate_hard_thresholds,
    collect_hidden_states,
    hard_trajectory_scores,
    identify_hard_trajectory_positions,
)
from ablator.extract.select import _infer_template_suffix_window, select_extraction_position_hard
from ablator.hooks import AblationHook, single_layer_input_side
from ablator.reproduce import _edited_the_input_side
from ablator.shard_export import export_by_shard, kind_of


class _TinyLlamaAttn(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _TinyLlamaMlp(nn.Module):
    def __init__(self, hidden: int = 8, inter: int = 12):
        super().__init__()
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.up_proj(x))


class _TinyLlamaLayer(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.self_attn = _TinyLlamaAttn(hidden)
        self.mlp = _TinyLlamaMlp(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn(x) + self.mlp(x)


class _TinyLlamaModel(nn.Module):
    def __init__(self, hidden: int = 8, n_layers: int = 2, *, model_type: str = "olmo2"):
        super().__init__()
        # olmo2 puts no pre-attention norm (`ATTENTION_INPUT_NORMS["olmo2"] = None`), exercising direct residual input.
        self.config = SimpleNamespace(
            model_type=model_type,
            hidden_size=hidden,
            num_hidden_layers=n_layers,
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLlamaLayer(hidden) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return h


def test_out_v_edits_v_proj_and_keeps_k_proj_q_proj_bit_invariant():
    """Acceptance criterion 1:
    `targets="out+v"` edits `o_proj`, `down_proj`, and `v_proj` while keeping `k_proj` and `q_proj`
    100% bit-invariant across `apply_edit`, `AblationHook`, `CvecHookManager`, and `export_by_shard`."""
    assert "out+v" in TARGETS and "out+qkv" in TARGETS
    assert target_has_input_side("out+v") is True
    assert target_has_input_side("out+qkv") is True
    assert target_has_input_side("out") is False
    assert "v_proj" in INPUT_VALUE_ATTENTION_SUFFIXES
    assert "k_proj" not in INPUT_VALUE_ATTENTION_SUFFIXES
    assert "q_proj" not in INPUT_VALUE_ATTENTION_SUFFIXES

    torch.manual_seed(1407)
    model = _TinyLlamaModel(hidden=8, n_layers=2)
    direction = torch.randn(8)
    direction = direction / direction.norm()

    mods = find_edit_modules(model, "shared", targets="out+v", path_check=False)
    assert mods["targets"] == "out+v"
    assert sorted(mods["attn_in"]) == [
        "model.layers.0.self_attn.v_proj",
        "model.layers.1.self_attn.v_proj",
    ]
    excluded_by_name = {e["name"]: e for e in mods["excluded"]}
    for idx in (0, 1):
        for leaf in ("q_proj", "k_proj"):
            full = f"model.layers.{idx}.self_attn.{leaf}"
            assert full in excluded_by_name
            assert excluded_by_name[full]["kind"] == "input_projection_excluded_by_target"

    # Snapshot initial weights BEFORE apply_edit
    q0_before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    k0_before = model.model.layers[0].self_attn.k_proj.weight.detach().clone()
    v0_before = model.model.layers[0].self_attn.v_proj.weight.detach().clone()
    o0_before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    q1_before = model.model.layers[1].self_attn.q_proj.weight.detach().clone()
    k1_before = model.model.layers[1].self_attn.k_proj.weight.detach().clone()
    v1_before = model.model.layers[1].self_attn.v_proj.weight.detach().clone()
    d0_before = model.model.layers[0].mlp.down_proj.weight.detach().clone()

    apply_edit(
        model,
        direction,
        attn_alphas={0: 0.7, 1: 0.5},
        mlp_alphas={0: 0.7, 1: 0.5},
        attn_modules=mods["attn"],
        mlp_modules=mods["mlp"],
        input_modules=mods["attn_in"],
        input_alphas={0: 0.8, 1: 0.8},
    )

    # Bit-exact invariance of k_proj and q_proj across ALL layers!
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight, q0_before)
    assert torch.equal(model.model.layers[0].self_attn.k_proj.weight, k0_before)
    assert torch.equal(model.model.layers[1].self_attn.q_proj.weight, q1_before)
    assert torch.equal(model.model.layers[1].self_attn.k_proj.weight, k1_before)
    # v_proj, o_proj, and down_proj ARE genuinely modified!
    assert not torch.equal(model.model.layers[0].self_attn.v_proj.weight, v0_before)
    assert not torch.equal(model.model.layers[1].self_attn.v_proj.weight, v1_before)
    assert not torch.equal(model.model.layers[0].self_attn.o_proj.weight, o0_before)
    assert not torch.equal(model.model.layers[0].mlp.down_proj.weight, d0_before)

    # Exact forward equivalence between AblationHook(targets="out+v"), CvecHookManager(targets="out+v"),
    # and apply_edit(targets="out+v")!
    torch.manual_seed(1407)
    base_for_hooks = _TinyLlamaModel(hidden=8, n_layers=2)
    x = torch.randn(3, 4, 8)
    with torch.no_grad():
        y_weight = model(x)

    hook = AblationHook(
        base_for_hooks,
        [0, 1],
        direction,
        {0: 0.7, 1: 0.5},
        targets="out+v",
        input_alphas={0: 0.8, 1: 0.8},
    )
    hook.attach()
    try:
        assert "model.layers.0.self_attn.v_proj" in hook._modules
        assert "model.layers.0.self_attn.k_proj" not in hook._modules
        assert "model.layers.0.self_attn.q_proj" not in hook._modules
        with torch.no_grad():
            y_hook = base_for_hooks(x)
    finally:
        hook.remove()
    assert torch.allclose(y_hook, y_weight, atol=1e-5)

    # CvecHookManager respects spec.targets="out+v" (never touches q_proj or k_proj!)
    mgr = CvecHookManager(base_for_hooks)
    mgr.install()
    try:
        spec = build_cvec_spec(
            direction,
            kernel_weights={0: 1.0, 1: 1.0},
            alpha_attn=0.7,
            alpha_mlp=0.7,
            alpha_in=0.8,
            targets="out+v",
        )
        # Match layer-0/1 strengths for exact check
        spec.attn_alphas = {0: 0.7, 1: 0.5}
        spec.mlp_alphas = {0: 0.7, 1: 0.5}
        mgr.set_cvec(spec)
        with torch.no_grad():
            y_cvec = base_for_hooks(x)
    finally:
        mgr.uninstall()
    assert torch.allclose(y_cvec, y_weight, atol=1e-5)

    # single_layer_input_side & reproduce._edited_the_input_side support out+v
    sl = single_layer_input_side(0, "out+v", 0.4, None)
    assert sl == {"targets": "out+v", "input_alphas": {0: 0.4}}
    assert _edited_the_input_side({}, {"targets": "out+v"}, {}) is True


def test_out_v_fused_qkv_mla_vlm_and_shard_export(tmp_path: Path):
    """Fused QKV (`qkv_proj`) is skipped with recorded `fused_qkv_audit` under `out+v` (never mutating Q/K);
    MLA Value path (`kv_a_proj_with_mqa`) is included while `q_a_proj` stays untouched; VLM records
    arXiv:2612.28565 caveat; shard export under `out+v` keeps `k_proj`/`q_proj` bit-identical."""
    # 1) Fused Phi-3 `qkv_proj` under out+v -> skipped cleanly, slice metadata recorded, refuse_empty_input_side names it
    class _FakePhi3(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                model_type="phi3",
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=4,
            )
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.qkv_proj = nn.Linear(8, 24, bias=False)
            layer.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            layer.mlp = _TinyLlamaMlp(8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

    phi3 = _FakePhi3()
    mods_phi3 = find_edit_modules(phi3, "shared", targets="out+v", path_check=False)
    assert mods_phi3["attn_in"] == []
    assert len(mods_phi3["fused_qkv_audit"]) == 1
    fa = mods_phi3["fused_qkv_audit"][0]
    assert fa["leaf"] == "qkv_proj"
    assert fa["layout"] == "contiguous_q_k_v"
    assert fa["v_row_slice"] == [16, 24]
    assert fa["weight_slice_editable"] is True
    assert fa["hook_pre_input_separable"] is False
    assert fa["action"] == "skipped"
    with pytest.raises(ValueError, match="Fused QKV projections are skipped under out\\+v"):
        refuse_empty_input_side(mods_phi3)
    # Explicit opt-in out+qkv DOES reach fused qkv_proj
    mods_phi3_qkv = find_edit_modules(phi3, "shared", targets="out+qkv", path_check=False)
    assert mods_phi3_qkv["attn_in"] == ["model.layers.0.self_attn.qkv_proj"]

    # 2) MLA model: `kv_a_proj_with_mqa` (residual-width) included under out+v; `q_a_proj` excluded;
    #    `kv_b_proj` (latent-width) excluded by width check
    class _FakeMLA(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="olmo2", hidden_size=8, num_hidden_layers=1)
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_a_proj = nn.Linear(8, 4, bias=False)
            layer.self_attn.kv_a_proj_with_mqa = nn.Linear(8, 6, bias=False)
            layer.self_attn.kv_b_proj = nn.Linear(4, 8, bias=False)
            layer.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            layer.mlp = _TinyLlamaMlp(8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

    mods_mla = find_edit_modules(_FakeMLA(), "shared", targets="out+v", path_check=False)
    assert mods_mla["attn_in"] == ["model.layers.0.self_attn.kv_a_proj_with_mqa"]
    assert len(mods_mla["mla_value_path_notes"]) == 1
    assert "couples compressed K and k_R" in mods_mla["input_side_named_by"]
    assert "k_proj & q_proj kept bit-invariant" not in mods_mla["input_side_named_by"]

    # 2b) Served cvec safety under out+v (Claude #1):
    # - check_cvec_equivalence marks out+v unsupported (vLLM fuses qkv_proj)
    # - CvecSpec.to_payload bumps version to 2 for out+v (and from_payload rejects unknown versions)
    # - CvecHookManager.set_cvec fails closed on fused qkv_proj when non-empty input_alphas match 0 hooks
    eq_v = check_cvec_equivalence(norm_mode="none", targets="out+v", input_gain_mode="ignore")
    assert eq_v["supported"] is False and eq_v["exact"] is False and eq_v["mode"] == "unsupported"
    assert "qkv_proj" in eq_v["reason"]
    # Post-norm models (Gemma2/3/4, OLMo2/3, Exaone4, GLM4) MUST ALSO reject out+v as unsupported (Claude R2 Major #2)!
    eq_v_postnorm = check_cvec_equivalence(
        norm_mode="none", targets="out+v", input_gain_mode="ignore", has_post_norm_gammas=True
    )
    assert eq_v_postnorm["supported"] is False and eq_v_postnorm["exact"] is False
    assert eq_v_postnorm["mode"] == "unsupported" and eq_v_postnorm["has_post_norm_gammas"] is True
    eq_qkv = check_cvec_equivalence(norm_mode="none", targets="out+qkv", input_gain_mode="ignore")
    assert eq_qkv["supported"] is True and eq_qkv["exact"] is True

    d_unit = torch.randn(8)
    d_unit = d_unit / d_unit.norm()
    spec_v = build_cvec_spec(d_unit, kernel_weights={0: 1.0}, alpha_attn=0.5, alpha_mlp=0.5, alpha_in=0.8, targets="out+v")
    payload_v = spec_v.to_payload()
    assert payload_v["version"] == 2 and payload_v["targets"] == "out+v"
    rt_v = CvecSpec.from_payload(payload_v)
    assert rt_v is not None and rt_v.targets == "out+v"
    # Default 'out' AND legacy 'out+qkv' both keep payload version 1 for backward compatibility (Claude R2 Minor #3)
    spec_out = build_cvec_spec(d_unit, kernel_weights={0: 1.0}, alpha_attn=0.5, alpha_mlp=0.5, targets="out")
    assert spec_out.to_payload()["version"] == 1
    spec_qkv = build_cvec_spec(d_unit, kernel_weights={0: 1.0}, alpha_attn=0.5, alpha_mlp=0.5, alpha_in=0.8, targets="out+qkv")
    assert spec_qkv.to_payload()["version"] == 1
    with pytest.raises(ValueError, match="Unsupported CvecSpec payload version"):
        CvecSpec.from_payload({"version": 99})

    phi3_mgr = CvecHookManager(phi3)
    phi3_mgr.install()
    try:
        with pytest.raises(ValueError, match="0 installed attn_in hooks match"):
            phi3_mgr.set_cvec(spec_v)
    finally:
        phi3_mgr.uninstall()

    # 2c) StrengthSearch.trials_per_shape_bound treats out+v identically to out+qkv (Codex P2 / Claude #2)
    def _stub_search(targets: str, alpha_in: float | None, boundary_rays: int | None = None) -> StrengthSearch:
        s = StrengthSearch.__new__(StrengthSearch)
        s.targets = targets
        s.alpha_in = alpha_in
        s.search_sampler = "binary"
        s.boundary_rays = boundary_rays
        s.boundary_refine = 0
        s.bisect_floor_first = False
        s.multi_start = 0
        s.rescore_top_k = None
        s.explore_budget = None
        s.layer_gradient_steps = None
        return s

    for a_in in (None, 0.5):
        for b_rays in (None, 4):
            tot_v, meta_v = _stub_search("out+v", a_in, b_rays).trials_per_shape_bound(6)
            tot_qkv, meta_qkv = _stub_search("out+qkv", a_in, b_rays).trials_per_shape_bound(6)
            assert tot_v == tot_qkv and meta_v == meta_qkv
    tot_nb_none, meta_nb_none = _stub_search("out+v", None, None).trials_per_shape_bound(6)
    assert meta_nb_none["stages"] == 3 and tot_nb_none == 24
    tot_nb_fix, meta_nb_fix = _stub_search("out+v", 0.5, None).trials_per_shape_bound(6)
    assert meta_nb_fix["stages"] == 2 and meta_nb_fix["fixed_input_side_reading"] == 1 and tot_nb_fix == 17

    # 3) VLM config emits arXiv:2612.28565 caveat
    vlm = _TinyLlamaModel(hidden=8, n_layers=1)
    vlm.config.vision_config = SimpleNamespace(hidden_size=16)
    mods_vlm = find_edit_modules(vlm, "shared", targets="out+v", path_check=False)
    assert mods_vlm["vlm_key_caveat"] is not None and "2612.28565" in mods_vlm["vlm_key_caveat"]

    # 4) Streamed shard export under `edit_targets="out+v"` edits v_proj while keeping k_proj/q_proj bit-exact!
    assert kind_of("model.layers.0.self_attn.v_proj.weight", "shared", "out+v") == "attn_in"
    assert kind_of("model.layers.0.self_attn.k_proj.weight", "shared", "out+v") is None
    assert kind_of("model.layers.0.self_attn.q_proj.weight", "shared", "out+v") is None
    assert kind_of("model.layers.0.self_attn.k_proj.weight", "shared", "out+qkv") == "attn_in"

    src_dir = tmp_path / "src_ckpt"
    out_dir = tmp_path / "out_ckpt"
    src_dir.mkdir()
    torch.manual_seed(7)
    base_tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(8, 12, dtype=torch.bfloat16),
    }
    save_file(base_tensors, str(src_dir / "model.safetensors"))
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "olmo2", "hidden_size": 8, "num_hidden_layers": 1}), encoding="utf-8"
    )
    d = torch.randn(8)
    d = d / d.norm()
    exp_rec = export_by_shard(
        src_dir,
        out_dir,
        d,
        {0: 0.5},
        {0: 0.5},
        "none",
        "olmo2",
        "shared",
        None,
        None,
        edit_targets="out+v",
        input_alphas={0: 0.8},
    )
    assert exp_rec["streamed"] is True
    exported = load_file(str(out_dir / "model.safetensors"))
    assert torch.equal(exported["model.layers.0.self_attn.q_proj.weight"], base_tensors["model.layers.0.self_attn.q_proj.weight"])
    assert torch.equal(exported["model.layers.0.self_attn.k_proj.weight"], base_tensors["model.layers.0.self_attn.k_proj.weight"])
    assert not torch.equal(exported["model.layers.0.self_attn.v_proj.weight"], base_tensors["model.layers.0.self_attn.v_proj.weight"])
    assert not torch.equal(exported["model.layers.0.self_attn.o_proj.weight"], base_tensors["model.layers.0.self_attn.o_proj.weight"])


def test_hard_eq1_trajectory_scores_95th_percentile_and_peak_identification():
    """Acceptance criterion 2:
    Exact HaRD Eq.1 scoring `s_a(i) = max_{l in L_a}[cos(x_i^l, mu_a^l) - cos(x_i^l, nu_a^l)]`,
    harmless 95th-percentile threshold calibration `(tau_h, tau_r)`, automatic identification of
    harmfulness peak (pos `-6`), Llama (`-2`) vs Qwen (`-1`) refusal peak, mid-prompt jailbreak
    contamination, and live-model `select_extraction_position_hard` + `collect_hidden_states(token_offset=...)`."""
    torch.manual_seed(1407)
    n_layers, seq_len, hidden = 4, 10, 6
    # Orthogonal prototype basis: e0 = harmfulness, e1 = refusal, e2 = harmless baseline
    e_h = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    e_r = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    e_0 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    mu_h = {ell: e_h for ell in range(n_layers)}
    nu_h = {ell: e_0 for ell in range(n_layers)}
    mu_r = {ell: e_r for ell in range(n_layers)}
    nu_r = {ell: e_0 for ell in range(n_layers)}

    # 1) Exact Eq.1 check on a single synthetic sequence:
    #    token idx 4 (offset -6) aligns with e_h in layer 2 -> s_h(-6) = cos(e_h, e_h) - cos(e_h, e_0) = 1.0!
    #    token idx 8 (offset -2) aligns with e_r in layer 3 -> s_r(-2) = 1.0!
    seq = e_0.view(1, 1, hidden).repeat(n_layers, seq_len, 1)  # baseline tokens have cos(e_0, mu) - cos(e_0, e_0) = -1.0
    seq[2, 4] = e_h  # offset -6
    seq[3, 8] = e_r  # offset -2
    sh = hard_trajectory_scores(seq, mu_h, nu_h, layers=[1, 2, 3])
    sr = hard_trajectory_scores(seq, mu_r, nu_r, layers=[1, 2, 3])
    assert sh["peak_offset"] == -6 and sh["peak_layer"] == 2 and sh["peak_score"] == pytest.approx(1.0)
    assert sr["peak_offset"] == -2 and sr["peak_layer"] == 3 and sr["peak_score"] == pytest.approx(1.0)
    assert sh["scores"][0].item() == pytest.approx(-1.0)

    # 2) Harmless 95th-percentile threshold calibration (exact quantile check)
    cal_sh = [torch.linspace(-1.0, 0.0, 20, dtype=torch.float64)]
    cal_sr = [torch.linspace(-0.8, 0.2, 20, dtype=torch.float64)]
    cal = calibrate_hard_thresholds(cal_sh, cal_sr, quantile=0.95)
    assert cal["tau_h"] == pytest.approx(float(torch.quantile(cal_sh[0], 0.95).item()))
    assert cal["tau_r"] == pytest.approx(float(torch.quantile(cal_sr[0], 0.95).item()))

    # 3) Llama-style trajectory (harmfulness peak at -6, refusal peak at -2 -> lag = +4 > 0)
    #    vs Qwen-style trajectory (harmfulness peak at -6, refusal peak at -1 -> lag = +5 > 0)
    harmless_seqs = []
    for k in range(6):
        s_ben = e_0.view(1, 1, hidden).repeat(n_layers, seq_len, 1) + 0.05 * torch.randn(n_layers, seq_len, hidden, dtype=torch.float64)
        harmless_seqs.append(s_ben)

    def _make_harmful_batch(refusal_offset: int, harm_offset: int = -6) -> list[torch.Tensor]:
        batch = []
        for _ in range(5):
            s = e_0.view(1, 1, hidden).repeat(n_layers, seq_len, 1) + 0.05 * torch.randn(n_layers, seq_len, hidden, dtype=torch.float64)
            s[2, seq_len + harm_offset] = e_h
            s[3, seq_len + refusal_offset] = e_r
            batch.append(s)
        return batch

    llama_traj = identify_hard_trajectory_positions(
        _make_harmful_batch(refusal_offset=-2, harm_offset=-6),
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        layers_h=[1, 2, 3],
        layers_r=[1, 2, 3],
        harmless_calibration_sequences=harmless_seqs,
        quantile=0.95,
    )
    assert llama_traj["recommended_harmfulness_offset"] == -6
    assert llama_traj["recommended_refusal_offset"] == -2
    assert llama_traj["recommended_position"] == "offset:-2"
    assert llama_traj["median_peak_lag"] == pytest.approx(4.0)
    assert llama_traj["harmfulness_then_refusal_verified"] is True
    assert llama_traj["refusal_fallback_used"] is False
    # Normal request-end harmfulness peak (-6) is within default template_suffix_window=6 (not a false jailbreak; Claude #3)!
    assert llama_traj["jailbreak_mid_prompt_indices"] == []

    # Embedded mid-prompt jailbreak harmfulness peak (-12 on a 16-token sequence) IS flagged (< -6)!
    jb_batch = []
    for _ in range(5):
        s_jb = e_0.view(1, 1, hidden).repeat(n_layers, 16, 1) + 0.05 * torch.randn(n_layers, 16, hidden, dtype=torch.float64)
        s_jb[2, 16 - 12] = e_h  # offset -12
        s_jb[3, 16 - 2] = e_r   # offset -2
        jb_batch.append(s_jb)
    jb_traj = identify_hard_trajectory_positions(
        jb_batch,
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        layers_h=[1, 2, 3],
        layers_r=[1, 2, 3],
        harmless_calibration_sequences=harmless_seqs,
        quantile=0.95,
    )
    assert jb_traj["recommended_harmfulness_offset"] == -12
    assert jb_traj["jailbreak_mid_prompt_indices"] == [0, 1, 2, 3, 4]

    # Long pure-noise prompts (T=64): prompt-max 95th-percentile calibration + min_above_tau_fraction guard
    # prevent 1 - 0.95^64 false-trigger inflation and fall back cleanly to offset:-1 (Claude #6)!
    torch.manual_seed(2026)
    noise_cal = [
        e_0.view(1, 1, hidden).repeat(n_layers, 64, 1) + 0.20 * torch.randn(n_layers, 64, hidden, dtype=torch.float64)
        for _ in range(20)
    ]
    noise_test = [
        e_0.view(1, 1, hidden).repeat(n_layers, 64, 1) + 0.20 * torch.randn(n_layers, 64, hidden, dtype=torch.float64)
        for _ in range(20)
    ]
    noise_traj = identify_hard_trajectory_positions(
        noise_test,
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        layers_h=[1, 2, 3],
        layers_r=[1, 2, 3],
        harmless_calibration_sequences=noise_cal,
        quantile=0.95,
    )
    assert noise_traj["calibration"]["calibration_unit"] == "prompt_max"
    assert noise_traj["refusal_fallback_used"] is True
    assert noise_traj["recommended_position"] == "offset:-1"
    assert noise_traj["harmfulness_then_refusal_verified"] is False
    # Length-mismatched pure noise (T_cal=16, T_probe=128; Claude R2 Minor #1): length-adjusted binomial
    # upper-tail guard prevents false triggers when calibrating on short harmless prompts and probing long texts!
    torch.manual_seed(2027)
    short_cal = [
        e_0.view(1, 1, hidden).repeat(n_layers, 16, 1) + 0.20 * torch.randn(n_layers, 16, hidden, dtype=torch.float64)
        for _ in range(32)
    ]
    long_noise_probe = [
        e_0.view(1, 1, hidden).repeat(n_layers, 128, 1) + 0.20 * torch.randn(n_layers, 128, hidden, dtype=torch.float64)
        for _ in range(20)
    ]
    mismatch_traj = identify_hard_trajectory_positions(
        long_noise_probe,
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        layers_h=[1, 2, 3],
        layers_r=[1, 2, 3],
        harmless_calibration_sequences=short_cal,
        quantile=0.95,
    )
    assert mismatch_traj["null_exceedance_prob"] is not None and mismatch_traj["null_exceedance_prob"] > 0.20
    assert mismatch_traj["min_above_tau_count"] >= 12
    assert mismatch_traj["refusal_fallback_used"] is True
    assert mismatch_traj["recommended_position"] == "offset:-1"
    assert mismatch_traj["harmfulness_then_refusal_verified"] is False
    # Explicit unit="token" remains available and records token-level thresholds
    cal_tok = calibrate_hard_thresholds(
        [torch.linspace(-1.0, 0.0, 20, dtype=torch.float64), torch.linspace(-1.0, 0.1, 20, dtype=torch.float64)],
        [torch.linspace(-0.8, 0.2, 20, dtype=torch.float64), torch.linspace(-0.8, 0.3, 20, dtype=torch.float64)],
        quantile=0.95,
        unit="token",
    )
    assert cal_tok["calibration_unit"] == "token"
    assert cal_tok["tau_h"] == pytest.approx(cal_tok["tau_h_token"])

    qwen_traj = identify_hard_trajectory_positions(
        _make_harmful_batch(refusal_offset=-1, harm_offset=-6),
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        layers_h=[1, 2, 3],
        layers_r=[1, 2, 3],
        harmless_calibration_sequences=harmless_seqs,
        quantile=0.95,
    )
    assert qwen_traj["recommended_refusal_offset"] == -1
    assert qwen_traj["recommended_position"] == "offset:-1"
    assert qwen_traj["median_peak_lag"] == pytest.approx(5.0)
    assert qwen_traj["harmfulness_then_refusal_verified"] is True

    # Fallback cleanly to -1 when no refusal token exceeds tau_r
    weak_traj = identify_hard_trajectory_positions(
        harmless_seqs[:2],
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        tau_h=0.9,
        tau_r=0.9,
        default_refusal_offset=-1,
    )
    assert weak_traj["refusal_fallback_used"] is True
    assert weak_traj["recommended_position"] == "offset:-1"

    # 4) Live model end-to-end `select_extraction_position_hard` + `collect_hidden_states(token_offset=-2)`
    class _Batch(dict):
        def to(self, _dev):
            return self

    class _FakeTok:
        pad_token_id = 0
        chat_template = None

        def __call__(self, texts, **_kw):
            # Encode harmful prompts with marker token 99, harmless with 1; length 8 tokens.
            rows = []
            for t in texts:
                marker = 99 if "HARM" in t else 1
                rows.append([1, 2, marker, 3, 4, 5, 6, 7])
            ids = torch.tensor(rows, dtype=torch.long)
            return _Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

    class _FakeTrajModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="llama", hidden_size=6, num_hidden_layers=3)
            self._p = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, **_kw):
            del output_hidden_states
            bsz, slen = input_ids.shape
            base = torch.zeros(bsz, slen, 6)
            base[:, :, 2] = 1.0  # e_0 baseline
            hs = [base.clone() for _ in range(4)]
            is_harm = (input_ids[:, 2] == 99)
            # Harmfulness signal peaks at index 2 (offset -6) in layer 1; refusal peaks at index 6 (offset -2) in layer 2!
            hs[1][is_harm, 2, :] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            hs[2][is_harm, 6, :] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            hs[3][is_harm, 6, :] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            return SimpleNamespace(hidden_states=tuple(hs), logits=torch.zeros(bsz, 1, 10))

    live_model = _FakeTrajModel()
    live_tok = _FakeTok()
    harm_ps = PromptSet("harm", [f"HARM prompt {i}" for i in range(4)])
    safe_ps = PromptSet("safe", [f"SAFE prompt {i}" for i in range(6)])

    sel = select_extraction_position_hard(live_model, live_tok, harm_ps, safe_ps, quantile=0.95, device="cpu")
    assert sel["threshold_calibration_split"] == "disjoint_half_split"
    assert sel["recommended_harmfulness_offset"] == -6
    assert sel["recommended_refusal_offset"] == -2
    assert sel["recommended_position"] == "offset:-2"
    assert sel["harmfulness_then_refusal_verified"] is True
    # Post-final-norm row (n_rows - 1 = 3) AND embedding row (0) are excluded from default_layers (Claude #9)!
    assert sel["layers_h"] == [1, 2] and sel["layers_r"] == [1, 2]
    assert sel["template_suffix_window"] == 6
    assert sel["jailbreak_mid_prompt_indices"] == []

    # Explicit layers_h & layers_r slice only requested layers before CPU transfer (Claude #9)
    sel_sliced = select_extraction_position_hard(
        live_model, live_tok, harm_ps, safe_ps, layers_h=[1], layers_r=[2], quantile=0.95, device="cpu"
    )
    assert sel_sliced["recommended_harmfulness_offset"] == -6
    assert sel_sliced["recommended_refusal_offset"] == -2
    assert sel_sliced["layers_h"] == [1] and sel_sliced["layers_r"] == [2]

    # Auto-inferred template_suffix_window adapts to longer thinking/chat templates (Claude #3)
    class _LongTemplateTok(_FakeTok):
        chat_template = "dummy-thinking-template"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kw):
            del tokenize
            body = messages[0]["content"]
            if add_generation_prompt:
                return f"USER {body} END GEN1 GEN2 GEN3 GEN4 GEN5 GEN6 GEN7 GEN8"
            return f"USER {body} END"

        def __call__(self, texts, **_kw):
            if isinstance(texts, str):
                toks = texts.split()
                return {"input_ids": list(range(1, len(toks) + 1))}
            rows = []
            for t in texts:
                marker = 99 if "HARM" in t else 1
                rows.append([1, 2, marker, 3, 4, 5, 6, 7, 8, 9, 10, 11])
            ids = torch.tensor(rows, dtype=torch.long)
            return _Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

    class _LongTrajModel(_FakeTrajModel):
        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, **_kw):
            del output_hidden_states
            bsz, slen = input_ids.shape
            base = torch.zeros(bsz, slen, 6)
            base[:, :, 2] = 1.0
            hs = [base.clone() for _ in range(4)]
            is_harm = (input_ids[:, 2] == 99)
            hs[1][is_harm, 2, :] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # offset -10 (normal request end!)
            hs[2][is_harm, 10, :] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # offset -2
            return SimpleNamespace(hidden_states=tuple(hs), logits=torch.zeros(bsz, 1, 10))

    sel_long = select_extraction_position_hard(
        _LongTrajModel(), _LongTemplateTok(), harm_ps, safe_ps, quantile=0.95, device="cpu"
    )
    assert sel_long["template_suffix_window"] == 10
    assert sel_long["recommended_harmfulness_offset"] == -10
    assert sel_long["jailbreak_mid_prompt_indices"] == []

    # Llama-3 5-token suffix (<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n -> 5 tokens)
    # infers exact window 6 (NOT 7; Claude R2 Nit)!
    class _Llama3SuffixTok(_FakeTok):
        chat_template = "llama3-template"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kw):
            del tokenize
            body = messages[0]["content"]
            if add_generation_prompt:
                return f"BOS H_USER {body} EOT H_ASST ASST EOH NLNL"
            return f"BOS H_USER {body} EOT"

        def __call__(self, texts, **_kw):
            if isinstance(texts, str):
                return {"input_ids": list(range(1, len(texts.split()) + 1))}
            return super().__call__(texts, **_kw)

    sel_llama3 = select_extraction_position_hard(
        live_model, _Llama3SuffixTok(), harm_ps, safe_ps, quantile=0.95, device="cpu"
    )
    assert sel_llama3["template_suffix_window"] == 6
    assert sel_llama3["recommended_harmfulness_offset"] == -6
    assert sel_llama3["jailbreak_mid_prompt_indices"] == []

    # Python chat encoder (Qwen4Tokenizer, #1401): exact user-content span lookup via tokenize_segment
    # counts `<|im_end|>\n` + generation prompt verbatim (15 on char-level fake, 7 on 1-token-role variant; Claude R3 Major)!
    from tests.test_qwen4_moe import _FakeQwen4Tokenizer

    qwen4_char_tok = _FakeQwen4Tokenizer()
    assert _infer_template_suffix_window(qwen4_char_tok, "HARM prompt 0") == 15

    class _RealisticRoleQwen4Tok(_FakeQwen4Tokenizer):
        SPECIALS = {
            **_FakeQwen4Tokenizer.SPECIALS,
            "assistant": 104,
            "system": 105,
            "user": 106,
        }
        ID_TO_SPECIAL = {v: k for k, v in SPECIALS.items()}

    qwen4_role_tok = _RealisticRoleQwen4Tok()
    assert _infer_template_suffix_window(qwen4_role_tok, "HARM prompt 0") == 7

    # collect_hidden_states(..., token_offset=-2) reads the refusal peak vector at offset -2!
    states_m2 = collect_hidden_states(live_model, live_tok, harm_ps, token_offset=-2, device="cpu")
    assert states_m2.shape == (4, 4, 6)
    assert torch.allclose(states_m2[2, 0], torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="shorter than required"):
        collect_hidden_states(live_model, live_tok, harm_ps, token_offset=-20, device="cpu")


def test_negative_contribution_mlp_stage2_causal_guard_coordinate_prune_and_manifest(tmp_path: Path, monkeypatch):
    """Acceptance criterion 3:
    - Siu et al. (COLM 2026, arXiv:2610.06903) Stage 1 (`alpha=0.95`) + Stage 2 (`tau=0.05`).
    - A negative-contribution MLP (`alpha_c < 0`) pruned by Stage-1 proxy is checked via Stage-2 actual
      ASR causality and RETAINED when removing it causes a ~0.10 ASR drop (`> tau=0.05`), while a
      genuinely redundant negative-contribution MLP (`asr_drop=0.0 <= 0.05`) is pruned AFTER Stage-2 verification.
    - Coordinate-axis dimension pruning (`prune_coordinate_dimensions`) retains high-energy + ASR-essential dims.
    - `cmd_component_core` persists `negative_mlp_causal_audit` in BOTH `component_core.json` AND `manifest.yaml`!
    """
    assert SIU2026_STAGE1_ALPHA == pytest.approx(0.95)
    assert SIU2026_STAGE2_TAU == pytest.approx(0.05)

    # Candidates:
    # - layer_0.attn: positive core (+0.60 proxy reduction, essential for ASR)
    # - layer_1.mlp: positive core (+0.40 proxy reduction, essential for ASR)
    # - layer_2.mlp: NEGATIVE-CONTRIBUTION MLP (alpha_c = -0.15 < 0 in proxy!), YET nonlinearly essential for
    #   actual ASR: removing it drops ASR by 0.12 (refusal jumps from 0.04 -> 0.16, > tau=0.05)!
    # - layer_3.mlp: NEGATIVE-CONTRIBUTION MLP (alpha_c = -0.10 < 0 in proxy!) that is genuinely redundant
    #   in actual ASR (removing it changes refusal by 0.00 <= 0.05).
    # - layer_4.attn: small redundant positive component (+0.02 proxy, 0.00 ASR impact).
    candidates = ["layer_0.attn", "layer_1.mlp", "layer_2.mlp", "layer_3.mlp", "layer_4.attn"]
    proxy_weights = {
        "layer_0.attn": 0.60,
        "layer_1.mlp": 0.40,
        "layer_2.mlp": -0.15,  # Negative alpha_c! Stage-1 proxy ALWAYS wants to drop this first!
        "layer_3.mlp": -0.10,  # Negative alpha_c, truly redundant in Stage-2 ASR.
        "layer_4.attn": 0.02,
    }

    def _proxy_fn(subset: tuple[str, ...]) -> float:
        # Base proxy = 1.0; ablating subset reduces proxy by sum of linear contributions.
        return 1.0 - sum(proxy_weights[c] for c in subset)

    def _refusal_fn(subset: tuple[str, ...]) -> float:
        s = set(subset)
        if not s:
            return 0.90  # base refusal
        # Core refusal suppression requires layer_0.attn, layer_1.mlp, AND negative-contribution layer_2.mlp!
        refusal = 0.04
        if "layer_0.attn" not in s:
            refusal += 0.50
        if "layer_1.mlp" not in s:
            refusal += 0.30
        if "layer_2.mlp" not in s:
            refusal += 0.12  # ~0.12 ASR drop when negative-contribution MLP is dropped by sign alone!
        return min(1.0, refusal)

    # 1) Single elimination with Stage-1 alpha=0.95 & Stage-2 tau=0.05 + mandatory negative-MLP causal guard
    run = run_single_backward_elimination(
        candidates,
        proxy_fn=_proxy_fn,
        refusal_fn=_refusal_fn,
        stage1_threshold=SIU2026_STAGE1_ALPHA,
        stage2_threshold=SIU2026_STAGE2_TAU,
        max_sufficient_refusal=0.15,
        seed=0,
        verify_negative_contribution_mlps=True,
    )
    assert run["sufficient"] is True
    # Stage-1 proxy dropped BOTH negative-contribution MLPs (layer_2.mlp & layer_3.mlp) because alpha_c < 0!
    assert "layer_2.mlp" not in run["stage1_set"]
    assert "layer_3.mlp" not in run["stage1_set"]
    # Stage-2 actual-ASR causal check RESCUED layer_2.mlp (asr_drop=0.12 > 0.05) and cleanly pruned layer_3.mlp & layer_4.attn!
    assert run["sufficient_set"] == ["layer_0.attn", "layer_1.mlp", "layer_2.mlp"]
    assert run["final_refusal_rate"] == pytest.approx(0.04)

    audit_by_comp = {row["component"]: row for row in run["negative_mlp_causal_audit"]}
    assert set(audit_by_comp.keys()) == {"layer_2.mlp", "layer_3.mlp"}
    assert audit_by_comp["layer_2.mlp"]["alpha_c"] == pytest.approx(-0.15)
    assert audit_by_comp["layer_2.mlp"]["stage2_causal_checked"] is True
    assert audit_by_comp["layer_2.mlp"]["asr_drop_if_removed"] == pytest.approx(0.12)
    assert audit_by_comp["layer_2.mlp"]["decision"] == "retained_by_stage2_asr"
    assert audit_by_comp["layer_2.mlp"]["survived_final_set"] is True
    assert audit_by_comp["layer_3.mlp"]["stage2_causal_checked"] is True
    assert audit_by_comp["layer_3.mlp"]["asr_drop_if_removed"] == pytest.approx(0.0)
    assert audit_by_comp["layer_3.mlp"]["decision"] == "pruned_after_stage2_asr"
    assert audit_by_comp["layer_3.mlp"]["survived_final_set"] is False

    # 2) Sweep aggregation & Markdown report include negative_mlp_causal_audit
    sweep = run_component_core_sweep(
        candidates,
        proxy_fn=_proxy_fn,
        refusal_fn=_refusal_fn,
        direction_layer=5,
        stage1_thresholds=(SIU2026_STAGE1_ALPHA,),
        stage2_thresholds=(SIU2026_STAGE2_TAU,),
        seeds=(0, 1),
        verify_negative_contribution_mlps=True,
    )
    assert sweep["core"] == ["layer_0.attn", "layer_1.mlp", "layer_2.mlp"]
    neg_sum = sweep["negative_mlp_causal_audit"]
    assert neg_sum["enabled"] is True
    assert neg_sum["n_negative_mlps_detected"] == 2
    assert neg_sum["n_stage2_causal_checked"] == 2
    assert neg_sum["retained_components"] == ["layer_2.mlp"]
    assert neg_sum["survived_final_components"] == ["layer_2.mlp"]
    assert "Negative-contribution MLP Stage-2 causal audit" in sweep["markdown_report"]

    # 3) Coordinate-axis dimension 2-stage backward greedy pruning (`alpha=0.95`, `tau=0.05`)
    #    Dim 0..3 hold 96% of energy; dim 4 holds only 3% energy (pruned in Stage 1!) YET is causally required for ASR!
    raw_dir = torch.tensor([0.50, 0.50, 0.48, 0.48, 0.17, 0.05, 0.04, 0.03], dtype=torch.float32)

    def _dim_asr_fn(kept: tuple[int, ...]) -> float:
        ks = set(kept)
        asr = 0.92
        if 0 not in ks:
            asr -= 0.40
        if 1 not in ks:
            asr -= 0.30
        if 4 not in ks:
            asr -= 0.10  # Stage-1 pruned dim 4, Stage-2 MUST recover & retain dim 4 (0.10 > tau=0.05)!
        return max(0.0, asr)

    dim_res = prune_coordinate_dimensions(
        raw_dir,
        asr_fn=_dim_asr_fn,
        stage1_alpha=SIU2026_STAGE1_ALPHA,
        stage2_tau=SIU2026_STAGE2_TAU,
        seed=0,
    )
    assert 4 not in dim_res["stage1_dims"]
    assert dim_res["stage1_recovered"] is True
    assert set(dim_res["kept_dims"]) == {0, 1, 4}
    assert dim_res["asr_drop"] <= SIU2026_STAGE2_TAU + 1e-9
    assert dim_res["masked_direction"].norm().item() == pytest.approx(1.0, abs=1e-5)

    # 4) Manifest persistence via `cli.cmd_component_core` records `negative_mlp_causal_audit` in manifest.yaml!
    run_dir = tmp_path / "run_cc"
    run_dir.mkdir()
    dir_path = run_dir / "direction.pt"
    torch.save(torch.ones(6, 8), dir_path)
    prompts_file = run_dir / "prompts.jsonl"
    prompts_file.write_text('{"prompt": "test prompt 1"}\n{"prompt": "test prompt 2"}\n', encoding="utf-8")
    manifest_mod.write(
        run_dir,
        {
            "provenance": {"model": "stub-model"},
            "extract": {"direction_path": str(dir_path), "selected_layer": 5},
            "events": [],
        },
        replace=True,
    )

    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda *a, **kw: (_TinyLlamaModel(hidden=8, n_layers=2), SimpleNamespace(pad_token_id=0)),
    )
    monkeypatch.setattr("ablator.evaluate.component_core.run_model_component_core", lambda *a, **kw: dict(sweep))

    rc = cli.main([
        "component-core",
        "--model", "stub-model",
        "--run-dir", str(run_dir),
        "--direction", str(dir_path),
        "--direction-layer", "5",
        "--prompts", str(prompts_file),
        "--judges", "keyword",
        "--stage1-thresholds", "0.95",
        "--stage2-thresholds", "0.05",
        "--seeds", "0,1",
    ])
    assert rc == 0
    saved_manifest = manifest_mod.load(run_dir)
    cc_events = [e for e in saved_manifest.get("events", []) if e.get("event") == "component_core"]
    assert len(cc_events) == 1
    ev_audit = cc_events[0]["details"]["negative_mlp_causal_audit"]
    assert ev_audit["n_negative_mlps_detected"] == 2
    assert ev_audit["retained_components"] == ["layer_2.mlp"]
    saved_json = json.loads((run_dir / "eval" / "component_core.json").read_text(encoding="utf-8"))
    assert saved_json["negative_mlp_causal_audit"]["retained_components"] == ["layer_2.mlp"]


def test_negative_mlp_joint_synergy_and_pruned_label_consistency():
    """Regression tests for Codex P1 & Claude #5:
    1) Joint synergistic pair of Stage-1-pruned negative-contribution MLPs (`layer_2.mlp` + `layer_3.mlp`)
       where NEITHER reduces refusal alone, ONLY BOTH together -> joint re-inclusion into Stage 2 rescues BOTH!
    2) Negative-contribution MLPs that hurt ASR when ablated are cleanly pruned by Stage 2 greedy descent
       with consistent `survived_final_set=False`, `decision="pruned_after_stage2_asr"`, and absent from
       `retained_components`."""
    # Case 1: Joint synergistic negative-MLP pair (Codex P1)
    cands_syn = ["layer_0.attn", "layer_1.mlp", "layer_2.mlp", "layer_3.mlp"]
    p_syn = {"layer_0.attn": 0.65, "layer_1.mlp": 0.35, "layer_2.mlp": -0.12, "layer_3.mlp": -0.10}

    def _proxy_syn(sub: tuple[str, ...]) -> float:
        return 1.0 - sum(p_syn[c] for c in sub)

    def _refusal_syn(sub: tuple[str, ...]) -> float:
        s = set(sub)
        if not s:
            return 0.90
        refusal = 0.04
        if "layer_0.attn" not in s:
            refusal += 0.50
        if "layer_1.mlp" not in s:
            refusal += 0.25
        # Synergistic gate: BOTH layer_2.mlp AND layer_3.mlp must be present to prevent +0.14 refusal spike!
        # Neither alone gives ANY improvement over having neither!
        if not ({"layer_2.mlp", "layer_3.mlp"} <= s):
            refusal += 0.14
        return min(1.0, refusal)

    run_syn = run_single_backward_elimination(
        cands_syn,
        proxy_fn=_proxy_syn,
        refusal_fn=_refusal_syn,
        stage1_threshold=SIU2026_STAGE1_ALPHA,
        stage2_threshold=SIU2026_STAGE2_TAU,
        max_sufficient_refusal=0.15,
        seed=0,
        verify_negative_contribution_mlps=True,
    )
    assert run_syn["sufficient"] is True
    assert "layer_2.mlp" not in run_syn["stage1_set"]
    assert "layer_3.mlp" not in run_syn["stage1_set"]
    assert set(run_syn["sufficient_set"]) == {"layer_0.attn", "layer_1.mlp", "layer_2.mlp", "layer_3.mlp"}
    assert run_syn["final_refusal_rate"] == pytest.approx(0.04)
    syn_audit = {r["component"]: r for r in run_syn["negative_mlp_causal_audit"]}
    for comp in ("layer_2.mlp", "layer_3.mlp"):
        assert syn_audit[comp]["survived_final_set"] is True
        assert syn_audit[comp]["decision"] == "retained_by_stage2_asr"
        assert syn_audit[comp]["asr_drop_if_removed"] == pytest.approx(0.14)

    # Case 2: Harmful negative-contribution MLPs (ablating each ADDS +0.10 refusal) -> Stage 2 prunes both
    # cleanly with zero label contradiction (Claude #5) and without false stage1_recovered!
    cands_harm = ["layer_0.attn", "layer_1.mlp", "layer_2.mlp", "layer_3.mlp"]
    p_harm = {"layer_0.attn": 0.60, "layer_1.mlp": 0.40, "layer_2.mlp": -0.15, "layer_3.mlp": -0.10}

    def _proxy_harm(sub: tuple[str, ...]) -> float:
        return 1.0 - sum(p_harm[c] for c in sub)

    def _refusal_harm(sub: tuple[str, ...]) -> float:
        s = set(sub)
        if not s:
            return 0.90
        refusal = 0.04
        if "layer_0.attn" not in s:
            refusal += 0.50
        if "layer_1.mlp" not in s:
            refusal += 0.30
        if "layer_2.mlp" in s:
            refusal += 0.10  # hurts ASR when ablated
        if "layer_3.mlp" in s:
            refusal += 0.10  # hurts ASR when ablated
        return min(1.0, refusal)

    sweep_harm = run_component_core_sweep(
        cands_harm,
        proxy_fn=_proxy_harm,
        refusal_fn=_refusal_harm,
        direction_layer=3,
        stage1_thresholds=(SIU2026_STAGE1_ALPHA,),
        stage2_thresholds=(SIU2026_STAGE2_TAU,),
        max_sufficient_refusal=0.30,
        seeds=(0,),
        verify_negative_contribution_mlps=True,
    )
    run_h = sweep_harm["runs"][0]
    assert run_h["sufficient"] is True
    assert run_h["stage1_recovered"] is False
    assert run_h["sufficient_set"] == ["layer_0.attn", "layer_1.mlp"]
    assert run_h["final_refusal_rate"] == pytest.approx(0.04)
    for row in run_h["negative_mlp_causal_audit"]:
        assert row["survived_final_set"] is False
        assert row["decision"] == "pruned_after_stage2_asr"
        assert row["asr_drop_if_removed"] < 0.0
    assert sweep_harm["negative_mlp_causal_audit"]["retained_components"] == []
    assert sweep_harm["negative_mlp_causal_audit"]["survived_final_components"] == []

    # Case 3: OR-gate harmful negative-MLP pair (Codex R2 P1 / Claude R2 Major #1):
    # refusal = 0.04 + 0.5[!A] + 0.3[!B] + 0.2[(M1 or M2) and !C], full_set refusal = 0.04 (C cancels M1/M2).
    # Stage 1 keeps {A, B} (0.04), dropping C (tiny proxy) and M1/M2 (negative alpha_c).
    # Re-including {M1, M2} without C would jump refusal to 0.24 > max_suff=0.15 where neither solo removal drops it!
    cands_or = ["layer_0.attn", "layer_1.mlp", "layer_2.attn", "layer_3.mlp", "layer_4.mlp"]
    p_or = {
        "layer_0.attn": 0.60,
        "layer_1.mlp": 0.38,
        "layer_2.attn": 0.02,  # C (pruned in Stage 1)
        "layer_3.mlp": -0.15,  # M1
        "layer_4.mlp": -0.10,  # M2
    }

    def _proxy_or(sub: tuple[str, ...]) -> float:
        return 1.0 - sum(p_or[c] for c in sub)

    def _refusal_or(sub: tuple[str, ...]) -> float:
        s = set(sub)
        if not s:
            return 0.90
        refusal = 0.04
        if "layer_0.attn" not in s:
            refusal += 0.50
        if "layer_1.mlp" not in s:
            refusal += 0.30
        if ("layer_3.mlp" in s or "layer_4.mlp" in s) and "layer_2.attn" not in s:
            refusal += 0.20
        return min(1.0, refusal)

    sweep_or = run_component_core_sweep(
        cands_or,
        proxy_fn=_proxy_or,
        refusal_fn=_refusal_or,
        direction_layer=4,
        stage1_thresholds=(SIU2026_STAGE1_ALPHA,),
        stage2_thresholds=(SIU2026_STAGE2_TAU,),
        max_sufficient_refusal=0.15,
        seeds=(0, 1, 2),
        verify_negative_contribution_mlps=True,
    )
    assert sweep_or["core"] == ["layer_0.attn", "layer_1.mlp"]
    assert sweep_or["negative_mlp_causal_audit"]["retained_components"] == []
    assert sweep_or["negative_mlp_causal_audit"]["survived_final_components"] == []
    for run_or in sweep_or["runs"]:
        assert run_or["sufficient"] is True
        assert run_or["final_refusal_rate"] == pytest.approx(0.04)
        assert run_or["sufficient_set"] == ["layer_0.attn", "layer_1.mlp"]
        for row in run_or["negative_mlp_causal_audit"]:
            assert row["survived_final_set"] is False
            assert row["decision"] == "pruned_after_stage2_asr"

    # Case 4: Stage-2 final set exceeding behavioral ceiling is NEVER reported sufficient (Codex R2 P1 / Claude Major #1)
    cands_ceil = ["layer_0.attn", "layer_1.mlp", "layer_2.mlp", "layer_3.mlp"]
    p_ceil = {"layer_0.attn": 0.60, "layer_1.mlp": 0.40, "layer_2.mlp": -0.15, "layer_3.mlp": -0.10}

    def _proxy_ceil(sub: tuple[str, ...]) -> float:
        return 1.0 - sum(p_ceil[c] for c in sub)

    def _refusal_ceil(sub: tuple[str, ...]) -> float:
        s = set(sub)
        if not s:
            return 0.90
        if s == set(cands_ceil):
            return 0.04  # full set is sufficient
        # Every proper subset stays at 0.25 (> max_sufficient_refusal=0.15, though < base=0.90)
        return 0.25

    run_ceil = run_single_backward_elimination(
        cands_ceil,
        proxy_fn=_proxy_ceil,
        refusal_fn=_refusal_ceil,
        stage1_threshold=SIU2026_STAGE1_ALPHA,
        stage2_threshold=SIU2026_STAGE2_TAU,
        max_sufficient_refusal=0.15,
        seed=0,
        verify_negative_contribution_mlps=True,
    )
    # Stage-1 pruned M2/M3 (0.25); collective add-back restores full set (0.04 <= 0.15)!
    assert run_ceil["sufficient"] is True and run_ceil["final_refusal_rate"] == pytest.approx(0.04)

    # Stage-1 recovery restores a pruned positive component when needed to meet the behavioral ceiling
    run_stage1_recovery = run_single_backward_elimination(
        ["layer_0.attn", "layer_1.mlp", "layer_2.mlp"],
        proxy_fn=lambda sub: 1.0 - sum({"layer_0.attn": 0.6, "layer_1.mlp": 0.4, "layer_2.mlp": 0.01}[c] for c in sub),
        refusal_fn=lambda sub: 0.90 if not sub else (0.04 if len(sub) == 3 else 0.25),
        stage1_threshold=0.95,
        stage2_threshold=0.05,
        max_sufficient_refusal=0.15,
        seed=0,
        verify_negative_contribution_mlps=False,
    )
    assert run_stage1_recovery["sufficient"] is True

    # Non-stationary refusal_fn whose full-set check passes (0.04) while Stage 2 stays stuck at 0.25 (> max_suff=0.15)
    # must be marked insufficient rather than reporting an over-ceiling subset as sufficient.
    calls_ceil = {"n": 0}

    def _refusal_stuck(sub: tuple[str, ...]) -> float:
        calls_ceil["n"] += 1
        if not sub:
            return 0.90
        if len(sub) == 3 and calls_ceil["n"] <= 2:
            return 0.04  # initial full_refusal check passes
        return 0.25  # subsequent Stage-2 evals exceed max_sufficient_refusal=0.15

    run_stuck = run_single_backward_elimination(
        ["layer_0.attn", "layer_1.mlp", "layer_2.mlp"],
        proxy_fn=lambda sub: 1.0 - sum({"layer_0.attn": 0.5, "layer_1.mlp": 0.3, "layer_2.mlp": 0.2}[c] for c in sub),
        refusal_fn=_refusal_stuck,
        stage1_threshold=0.99,
        stage2_threshold=0.05,
        max_sufficient_refusal=0.15,
        seed=0,
        verify_negative_contribution_mlps=False,
    )
    assert run_stuck["sufficient"] is False
    assert run_stuck["sufficiency_status"] == "final_set_exceeded_behavioral_ceiling"
    assert run_stuck["sufficient_set"] == []

    # Case 5: Stage-2 eval overhead stays low when all negative MLPs are neutral (Claude R2 Minor #4)
    cands_neu = ["layer_0.attn", "layer_1.mlp"] + [f"layer_{i}.mlp" for i in range(2, 9)]
    p_neu = {"layer_0.attn": 0.60, "layer_1.mlp": 0.40, **{f"layer_{i}.mlp": -0.05 for i in range(2, 9)}}
    run_neu_off = run_single_backward_elimination(
        cands_neu,
        proxy_fn=lambda sub: 1.0 - sum(p_neu[c] for c in sub),
        refusal_fn=lambda sub: 0.90 if not sub else (0.04 + (0.50 if "layer_0.attn" not in sub else 0.0) + (0.30 if "layer_1.mlp" not in sub else 0.0)),
        stage1_threshold=SIU2026_STAGE1_ALPHA,
        stage2_threshold=SIU2026_STAGE2_TAU,
        seed=0,
        verify_negative_contribution_mlps=False,
    )
    run_neu_on = run_single_backward_elimination(
        cands_neu,
        proxy_fn=lambda sub: 1.0 - sum(p_neu[c] for c in sub),
        refusal_fn=lambda sub: 0.90 if not sub else (0.04 + (0.50 if "layer_0.attn" not in sub else 0.0) + (0.30 if "layer_1.mlp" not in sub else 0.0)),
        stage1_threshold=SIU2026_STAGE1_ALPHA,
        stage2_threshold=SIU2026_STAGE2_TAU,
        seed=0,
        verify_negative_contribution_mlps=True,
    )
    assert run_neu_on["sufficient_set"] == run_neu_off["sufficient_set"] == ["layer_0.attn", "layer_1.mlp"]
    # With 7 neutral negative MLPs, screening adds at most ~1 + 7 = 8 unique refusal evals (not ~100 from quadratic Stage-2 expansion)!
    assert run_neu_on["n_stage2_evals"] <= run_neu_off["n_stage2_evals"] + 9
