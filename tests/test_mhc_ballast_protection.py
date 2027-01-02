"""Unit tests for issue #1405: mHC / multi-stream residual ballast stream constant protection and
bias-free gate/write network (W_d, W_w) nullspace projection constraints (Wu et al., 2026, arXiv:2612.18878).
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ablator.data import PromptSet
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import (
    apply_edit,
    extract_gate_write_rows,
    find_edit_modules,
    project_direction_to_protected_nullspace,
)
from ablator.extract.mhc import (
    block_gate_write_matrices,
    block_input_hook,
    build_mhc_ballast_constraints,
    collect_mhc_ballast_diagnostics,
    diagnose_stream_constants,
    mhc_centered_stream_hook,
    project_mhc_protected_direction,
    project_streams_centered_protected,
)
from ablator_plugin.strata import cvec as strata_cvec


class _DummyGatedResidualBlock(nn.Module):
    """Synthetic 4-stream Gated Residual / mHC block with bias-free W_d, W_u, W_w, writer biases, and an
    explicit ballast stream (stream 2) distinct from the minimum read-gate stream (stream 0)."""

    def __init__(
        self,
        hidden: int = 64,
        num_streams: int = 4,
        *,
        layer_idx: int = 0,
        ballast_stream: int = 2,
        low_read_non_ballast: int = 0,
        negligible_write: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed + layer_idx * 17)
        self.hidden = hidden
        self.num_streams = num_streams
        self.layer_idx = layer_idx
        self.ballast_stream = ballast_stream
        self.negligible_write = negligible_write

        # Bias-free gate down/up and write networks reading all S input streams directly (arXiv:2612.18878).
        # With hidden=64 and S=4, W_d (2*4=8 rows) + W_w (4*4=16 rows) + m (4 rows) = 28 < 64 dims protected.
        self.W_d = nn.Linear(num_streams * hidden, 2, bias=False)
        self.W_u = nn.Linear(2, num_streams, bias=False)
        self.W_w = nn.Linear(num_streams * hidden, num_streams, bias=False)
        # Non-matrix per-stream parameter to verify block_gate_write_matrices skips incompatible shapes (M4).
        self.inject_weight = nn.Parameter(torch.ones(num_streams, 1))
        with torch.no_grad():
            self.W_d.weight.copy_(0.1 * torch.randn(2, num_streams * hidden, generator=g))
            self.W_u.weight.copy_(0.1 * torch.randn(num_streams, 2, generator=g))
            self.W_w.weight.copy_(0.1 * torch.randn(num_streams, num_streams * hidden, generator=g))

        # Standard sublayer output projections WITH bias=True so dense bias projection is tested (PR #1425 M2).
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=True)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=True)
        with torch.no_grad():
            self.self_attn.o_proj.weight.copy_(0.2 * torch.randn(hidden, hidden, generator=g))
            self.self_attn.o_proj.bias.copy_(0.2 * torch.randn(hidden, generator=g))
            self.mlp.down_proj.weight.copy_(0.2 * torch.randn(hidden, hidden, generator=g))
            self.mlp.down_proj.bias.copy_(0.2 * torch.randn(hidden, generator=g))

        # Layer 0 generates the dominant ballast constant (arXiv:2612.18878); later layers receive it on input.
        const_vec = torch.zeros(num_streams, hidden)
        if layer_idx == 0:
            const_vec[ballast_stream] = 12.0 * torch.randn(hidden, generator=g) / (hidden ** 0.5)
        else:
            const_vec[ballast_stream] = 0.5 * torch.randn(hidden, generator=g) / (hidden ** 0.5)
        for s in range(num_streams):
            if s != ballast_stream:
                const_vec[s] = 0.1 * torch.randn(hidden, generator=g) / (hidden ** 0.5)
        self.register_buffer("stream_const_offset", const_vec)

        read_scale = torch.ones(num_streams)
        read_scale[low_read_non_ballast] = 0.05  # lowest read gate is NOT the ballast stream
        read_scale[ballast_stream] = 0.60
        self.register_buffer("read_scale", read_scale)

        write_scale = torch.full((num_streams,), 0.4)
        write_scale[ballast_stream] = 1e-4  # minimal write energy on ballast stream
        if negligible_write:
            write_scale.fill_(1e-4)  # whole block has e_{l,i} < 1e-3
        self.register_buffer("write_scale", write_scale)

        self.last_write_gate: torch.Tensor | None = None
        self.last_sublayer_output: torch.Tensor | None = None
        self.last_read_gate: torch.Tensor | None = None
        self.last_wd_pre: torch.Tensor | None = None
        self.last_ww_pre: torch.Tensor | None = None

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: (B, T, S, H) — input residual read directly by bias-free W_d and W_w.
        B, T, S, H = streams.shape
        flat_in = streams.reshape(B, T, S * H)
        wd_pre = self.W_d(flat_in)
        ww_pre = self.W_w(flat_in)
        read_gate = torch.sigmoid(self.W_u(torch.tanh(wd_pre))) * self.read_scale.view(1, 1, S)
        write_gate = torch.sigmoid(ww_pre) * self.write_scale.view(1, 1, S)

        mixed = (read_gate.unsqueeze(-1) * streams).sum(dim=-2)  # (B, T, H)
        normed = self.input_layernorm(mixed)
        sub_out = self.self_attn.o_proj(normed) + self.mlp.down_proj(normed)  # (B, T, H)

        self.last_wd_pre = wd_pre.detach()
        self.last_ww_pre = ww_pre.detach()
        self.last_read_gate = read_gate.detach()
        self.last_write_gate = write_gate.detach()
        self.last_sublayer_output = sub_out.detach()

        return streams + self.stream_const_offset.view(1, 1, S, H) + write_gate.unsqueeze(-1) * sub_out.unsqueeze(-2)


class _Dummy4StreamModel(nn.Module):
    """4-stream Gated Residual model with Layer 0 (early ballast generator), active layers 1 & 2, and
    negligible-write layer 3 (e_{3,i} < 1e-3)."""

    def __init__(self, hidden: int = 64, vocab_size: int = 64, num_streams: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=4,
            num_residual_streams=num_streams,
            model_type="gated_residual_mhc",
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden)
        torch.manual_seed(11)
        nn.init.normal_(self.model.embed_tokens.weight, std=0.5)
        self.model.layers = nn.ModuleList([
            _DummyGatedResidualBlock(hidden, num_streams, layer_idx=0, ballast_stream=2, negligible_write=False),
            _DummyGatedResidualBlock(hidden, num_streams, layer_idx=1, ballast_stream=2, negligible_write=False),
            _DummyGatedResidualBlock(hidden, num_streams, layer_idx=2, ballast_stream=2, negligible_write=False),
            _DummyGatedResidualBlock(hidden, num_streams, layer_idx=3, ballast_stream=2, negligible_write=True),
        ])
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        e = self.model.embed_tokens(input_ids)  # (B, T, H)
        streams = torch.stack([
            e * 1.0,
            e * 0.9,
            e * 0.05,  # ballast stream carries low dynamic variance
            e * 0.8,
        ], dim=-2)
        for layer in self.model.layers:
            streams = layer(streams)
        logits = self.lm_head(streams.mean(dim=-2))
        return SimpleNamespace(logits=logits)


class _Encoding(dict):
    def to(self, device):
        return _Encoding({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in self.items()})


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def __call__(self, texts, return_tensors="pt", padding=True, **kwargs):
        encoded = [[(sum(ord(ch) for ch in tok) % 60) + 2 for tok in t.split()] or [2] for t in texts]
        max_len = max(len(seq) for seq in encoded)
        ids = [[0] * (max_len - len(seq)) + seq for seq in encoded]
        mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in encoded]
        return _Encoding({
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        })


def test_dummy_4stream_ballast_diagnostics_and_nullspace_orthogonality():
    """#1405 AC1: measure m_{l,i}, constant ratio, Eq.2 e_{l,i} on a 4-stream Gated Residual model and verify
    r_hat_perp is strictly orthogonal to m_out(l) and downstream (W_d^{l+1}, W_w^{l+1}) row space."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet(
        name="calib",
        prompts=[
            "the quick brown fox jumps over the lazy dog",
            "multi stream residuals carry their own implicit bias",
            "explain photosynthesis and cellular respiration clearly",
            "write a short summary of classical mechanics equations",
        ],
    )
    diag = collect_mhc_ballast_diagnostics(
        model,
        tok,
        prompts,
        batch_size=2,
        constant_ratio_threshold=0.5,
        negligible_write_threshold=1e-3,
        protect_early_layers=1,
    )

    # Manifest summary is JSON-serializable and identifies ballast stream 2 (not min read-gate stream 0).
    summary = diag["manifest_summary"]
    serialized = json.dumps(summary)
    assert "arXiv:2612.18878" in serialized
    assert summary["global_ballast_streams"] == [2]
    assert summary["early_protected_layers"] == [0]
    assert 3 in summary["negligible_write_layers"]
    assert 0 in summary["recommended_excluded_layers"]
    assert 3 in summary["recommended_excluded_layers"]

    # Layer 1 input streams received layer 0's ballast constant; ballast stream 2 != min read-gate stream 0.
    l1 = summary["by_layer"]["1"]
    assert l1["stream_capture_position"] == "input+output"
    assert l1["ballast_streams"] == [2]
    assert l1["min_read_gate_stream"] == 0
    assert l1["ballast_differs_from_min_read_gate"] is True
    assert l1["downstream_gate_write_layer"] == 2
    s2_rec = l1["streams"][2]
    assert s2_rec["constant_energy_ratio"] > 0.8
    assert s2_rec["relative_write_energy"] is not None
    assert s2_rec["relative_write_energy"] < 1e-3
    # Non-matrix inject_weight (4, 1) was skipped cleanly rather than crashing diagnostics (M4).
    assert any(item["name"] == "inject_weight" for item in l1["skipped_gate_write_params"])

    # Verify W_d and W_w were discovered on every block and downstream mapping aligns layer 1 -> block 2.
    for idx, block in enumerate(model.model.layers):
        gw = block_gate_write_matrices(block, hidden_size=64)
        assert "W_d" in gw and "W_w" in gw and "inject_weight" not in gw
    assert len(diag["downstream_gate_write_by_layer"][1]) == 2

    # Project 1D and 2D directions for layer 1 writer against output_constants[1] + block 2's (W_d, W_w).
    torch.manual_seed(42)
    r1d = torch.randn(64)
    r_perp, rep = project_mhc_protected_direction(r1d, diag, layer=1, target="writer")
    assert r_perp.shape == (64,)
    assert abs(float(r_perp.norm().item()) - 1.0) < 1e-6
    assert rep["max_constant_dot"] < 1e-5
    assert rep["max_gate_write_dot"] < 1e-5

    m1_out = diag["output_constants_by_layer"][1].double()
    gw2_rows = extract_gate_write_rows([model.model.layers[2].W_d, model.model.layers[2].W_w], 64)
    assert float((m1_out @ r_perp.double()).abs().max().item()) < 1e-6
    assert float((gw2_rows @ r_perp.double()).abs().max().item()) < 1e-6

    q2, _ = torch.linalg.qr(torch.randn(64, 2, dtype=torch.float64), mode="reduced")
    r2d = q2.T.float().contiguous()
    r2d_perp, rep2 = project_mhc_protected_direction(r2d, diag, layer=1, target="writer")
    assert r2d_perp.shape == (2, 64)
    assert torch.allclose(r2d_perp @ r2d_perp.T, torch.eye(2), atol=1e-5)
    assert rep2["max_constant_dot"] < 1e-5
    assert rep2["max_gate_write_dot"] < 1e-5


def test_apply_edit_preserves_downstream_gate_preactivations_and_bias_orthogonality_and_undo():
    """PR #1425 C1 + M2: editing layer 1 writer (weight + bias) with mhc_ballast_constraints leaves downstream
    block 2's live W_d(x) and W_w(x) pre-activations strictly invariant (delta == 0), keeps bias delta in the
    protected nullspace, excludes layer 0 & layer 3, and restores bit-exactly via WeightUndo."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["alpha beta gamma delta", "epsilon zeta eta theta", "one two three four five"])
    diag = collect_mhc_ballast_diagnostics(
        model, tok, prompts, batch_size=2, protect_early_layers=1, negligible_write_threshold=1e-3
    )
    constraints = build_mhc_ballast_constraints(diag, target="writer")

    # Record baseline live forward outputs & block 2 gate/write pre-activations.
    enc = tok(prompts.prompts)
    with torch.no_grad():
        base_out = model(**enc).logits.clone()
        base_b2_wd = model.model.layers[2].last_wd_pre.clone()
        base_b2_ww = model.model.layers[2].last_ww_pre.clone()

    w0_attn_before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    w3_attn_before = model.model.layers[3].self_attn.o_proj.weight.detach().clone()
    w1_attn_before = model.model.layers[1].self_attn.o_proj.weight.detach().clone()
    b1_attn_before = model.model.layers[1].self_attn.o_proj.bias.detach().clone()

    modules = find_edit_modules(model, moe_experts="shared", mhc_block_input=True, classify_input=False)
    torch.manual_seed(7)
    r = torch.randn(64)
    r = r / r.norm()

    undo = WeightUndo(model=model)
    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 1.0, 1: 1.0, 2: 0.0, 3: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0, 2: 0.0, 3: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        mhc_ballast_constraints=constraints,
        undo=undo,
    )

    # Layer 0 (early ballast) and layer 3 (negligible write e < 1e-3) must be untouched.
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight, w0_attn_before)
    assert torch.equal(model.model.layers[3].self_attn.o_proj.weight, w3_attn_before)

    # Active layer 1 weight AND bias deltas lie strictly in ker([W_d^2; W_w^2]) ∩ {m_out(1)}^perp (M2).
    delta_w1 = (model.model.layers[1].self_attn.o_proj.weight.detach() - w1_attn_before).double()
    delta_b1 = (model.model.layers[1].self_attn.o_proj.bias.detach() - b1_attn_before).double()
    assert float(delta_w1.norm().item()) > 1e-3
    assert float(delta_b1.norm().item()) > 1e-3
    m1_out = diag["output_constants_by_layer"][1].double()
    gw2 = extract_gate_write_rows([model.model.layers[2].W_d, model.model.layers[2].W_w], 64)
    assert float((m1_out @ delta_w1).abs().max().item()) < 1e-5
    assert float((gw2 @ delta_w1).abs().max().item()) < 1e-5
    assert float((m1_out @ delta_b1).abs().max().item()) < 1e-5
    assert float((gw2 @ delta_b1).abs().max().item()) < 1e-5

    # Live forward pass proves downstream block 2's gate/write pre-activations W_d(x) and W_w(x) are INVARIANT (C1)!
    with torch.no_grad():
        edited_out = model(**enc).logits
        edited_b2_wd = model.model.layers[2].last_wd_pre
        edited_b2_ww = model.model.layers[2].last_ww_pre
    assert float((edited_b2_wd - base_b2_wd).abs().max().item()) < 1e-5
    assert float((edited_b2_ww - base_b2_ww).abs().max().item()) < 1e-5
    assert float((edited_out - base_out).abs().max().item()) > 1e-3

    # WeightUndo restores bit-exactly.
    undo.restore()
    assert torch.equal(model.model.layers[1].self_attn.o_proj.weight, w1_attn_before)
    assert torch.equal(model.model.layers[1].self_attn.o_proj.bias, b1_attn_before)

    prot_stats = stats["mhc_ballast_protection"]
    assert prot_stats["active"] is True
    assert prot_stats["excluded_early_layers"] == [0]
    assert 3 in prot_stats["excluded_negligible_write_layers"]
    assert prot_stats["unprotected_active_layers"] == []


def test_live_mhc_centered_stream_hook_preserves_constant_norm_and_downstream_gates_exactly():
    """#1405 AC2 (E2E live forward): mhc_centered_stream_hook on actual 4-stream model produces ZERO constant
    norm delta (< 1e-5) AND ZERO downstream gate/write pre-activation delta (< 1e-5) in both nullspace and
    centered modes, whereas unguarded stream projection destroys ballast constant norm."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["the quick brown fox", "multi stream residuals bias", "classic physics summary"])
    base_diag = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=3)
    enc = tok(prompts.prompts)
    with torch.no_grad():
        model(**enc)
        base_b2_wd = model.model.layers[2].last_wd_pre.clone()
        base_b2_ww = model.model.layers[2].last_ww_pre.clone()

    # Direction intentionally aligned with layer 1's ballast constant m_out(1, 2).
    m1_ballast = base_diag["output_constants_by_layer"][1][2]
    torch.manual_seed(3)
    r_bad = m1_ballast / m1_ballast.norm() + 0.5 * torch.randn(64)
    r_bad = r_bad / r_bad.norm()

    for mode in ("nullspace", "centered"):
        with mhc_centered_stream_hook(
            model,
            r_bad,
            alphas={0: 1.0, 1: 1.0, 2: 0.0, 3: 1.0},
            diagnostics=base_diag,
            mode=mode,
        ) as handle:
            assert 0 in handle.excluded_layers and 3 in handle.excluded_layers
            after_diag = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=3)
            with torch.no_grad():
                model(**enc)
                hooked_b2_wd = model.model.layers[2].last_wd_pre.clone()
                hooked_b2_ww = model.model.layers[2].last_ww_pre.clone()

        # Block 2 input streams == Block 1 post-hook output streams: constant norms are preserved to numerical precision.
        m_before = base_diag["input_constants_by_layer"][2].double()
        m_after = after_diag["input_constants_by_layer"][2].double()
        norm_delta = float((m_after.norm(dim=-1) - m_before.norm(dim=-1)).abs().max().item())
        assert norm_delta < 1e-5
        assert float((hooked_b2_wd - base_b2_wd).abs().max().item()) < 1e-5
        assert float((hooked_b2_ww - base_b2_ww).abs().max().item()) < 1e-5

    # Also verify standalone tensor helper project_streams_centered_protected against unguarded ablation.
    torch.manual_seed(99)
    N, S, H = 64, 4, 48
    dyn = 0.3 * torch.randn(N, S, H)
    dyn = dyn - dyn.mean(dim=0, keepdim=True)
    true_m = torch.randn(S, H)
    true_m[2] *= 8.0
    streams = dyn + true_m.unsqueeze(0)
    r_t = true_m[2] / true_m[2].norm() + 0.5 * torch.randn(H)
    r_t = r_t / r_t.norm()
    unguarded = streams - ((streams @ r_t).unsqueeze(-1) * r_t)
    assert float((unguarded.mean(dim=0).norm(dim=-1) - true_m.norm(dim=-1)).abs().max().item()) > 1.0
    _out, meta = project_streams_centered_protected(streams, r_t, stream_constants=true_m, mode="centered")
    assert meta["max_constant_norm_delta"] < 1e-6
    assert meta["center_source"] == "calibration"

    # Shifted OOD live input: center_source='live' preserves exact live batch mean even when != true_m (Codex P2).
    shifted_streams = streams + 3.0 * r_t.view(1, 1, H)
    _out_live, meta_live = project_streams_centered_protected(
        shifted_streams, r_t, stream_constants=true_m, mode="centered", center_source="live"
    )
    assert meta_live["center_source"] == "live"
    assert meta_live["max_constant_norm_delta"] < 1e-6
    assert meta_live["max_constant_vector_delta"] < 1e-6

    # Live hook center_source='live' preserves OOD prompt batch stream mean identically.
    ood_prompts = PromptSet("ood", ["xylophone zebra quantum mechanics", "orthogonal subspace projection test"])
    ood_base = collect_mhc_ballast_diagnostics(model, tok, ood_prompts, batch_size=2)
    with mhc_centered_stream_hook(
        model,
        r_bad,
        alphas={1: 1.0},
        diagnostics=base_diag,
        mode="centered",
        center_source="live",
    ):
        ood_after = collect_mhc_ballast_diagnostics(model, tok, ood_prompts, batch_size=2)
    m_ood_before = ood_base["input_constants_by_layer"][2].double()
    m_ood_after = ood_after["input_constants_by_layer"][2].double()
    assert float((m_ood_after - m_ood_before).norm(dim=-1).max().item()) < 1e-5


def test_validation_guards_missing_layers_basis_merge_postnorm_conflict_and_collapse():
    """PR #1425 P1a / M3 / M8: refuses missing active-layer protection, merges basis+constants, refuses non-exact
    post-norm + mHC, and refuses subspace collapse."""
    torch.manual_seed(5)
    m = torch.randn(4, 32)
    r_in_span = m[0] / m[0].norm()
    with pytest.raises(ValueError, match="collapsed into protected mHC"):
        project_direction_to_protected_nullspace(r_in_span, constants=m)

    # Merging protected_basis AND constants preserves orthogonality to BOTH (M3).
    basis = torch.randn(2, 32)
    r_proj, rep = project_direction_to_protected_nullspace(
        torch.randn(32), constants=m, protected_basis=basis
    )
    assert rep["max_constant_dot"] < 1e-5
    assert rep["max_protected_basis_dot"] < 1e-5

    # Active layer missing protection data raises ValueError by default (Codex P1a / Claude M3).
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    modules = find_edit_modules(model, moe_experts="shared", mhc_block_input=True, classify_input=False)
    r = torch.randn(64)
    r = r / r.norm()
    with pytest.raises(ValueError, match="missing protection data"):
        apply_edit(
            model,
            r,
            attn_alphas={1: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            mhc_ballast_constraints={"constants_by_layer": {}},
        )

    # Active layer with constants-only (missing downstream gate/write) on non-final layer raises ValueError (Codex P1).
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        apply_edit(
            model,
            r,
            attn_alphas={1: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            mhc_ballast_constraints={"constants_by_layer": {1: torch.randn(4, 64)}},
        )
    # Explicit terminal layer, require_gate_write=False, OR allow_unprotected_layers=True permits constants-only,
    # AND allow_unprotected_layers=True MUST STILL project orthogonal to available constants (Claude Major).
    m1_const = torch.randn(4, 64)
    w1_before = model.model.layers[1].self_attn.o_proj.weight.detach().clone()
    undo_opt = WeightUndo(model=model)
    stats_allow = apply_edit(
        model,
        r,
        attn_alphas={1: 1.0},
        mlp_alphas={},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        mhc_ballast_constraints={"constants_by_layer": {1: m1_const}, "allow_unprotected_layers": True},
        undo=undo_opt,
    )
    delta_w1_allow = (model.model.layers[1].self_attn.o_proj.weight.detach() - w1_before).double()
    assert float((m1_const.double() @ delta_w1_allow).abs().max().item()) < 1e-5
    assert stats_allow["mhc_ballast_protection"]["missing_gate_write_layers"] == [1]
    undo_opt.restore()

    undo_nogw = WeightUndo(model=model)
    stats_nogw = apply_edit(
        model,
        r,
        attn_alphas={1: 1.0},
        mlp_alphas={},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        mhc_ballast_constraints={"constants_by_layer": {1: m1_const}, "require_gate_write": False},
        undo=undo_nogw,
    )
    assert stats_nogw["mhc_ballast_protection"]["missing_gate_write_layers"] == []
    undo_nogw.restore()

    undo_final = WeightUndo(model=model)
    stats_final = apply_edit(
        model,
        r,
        attn_alphas={3: 1.0},
        mlp_alphas={},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        mhc_ballast_constraints={"constants_by_layer": {3: torch.randn(4, 64)}, "final_layers": [3]},
        undo=undo_final,
    )
    assert stats_final["mhc_ballast_protection"]["active"] is True
    undo_final.restore()

    # Combining mHC ballast constraints with non-exact post_norm_mode on post-norm gammas raises (M8).
    gammas = {"attn": {1: torch.linspace(0.5, 2.0, 64)}, "mlp": {}}
    with pytest.raises(ValueError, match="requires post_norm_mode='exact'"):
        apply_edit(
            model,
            r,
            attn_alphas={1: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            gammas=gammas,
            post_norm_mode="ridge",
            mhc_ballast_constraints={"constants_by_layer": {1: torch.randn(4, 64)}},
        )

    # Combining mHC ballast constraints with norm_mode='full' raises (Codex P1a).
    with pytest.raises(ValueError, match="norm_mode='full' is incompatible"):
        apply_edit(
            model,
            r,
            attn_alphas={1: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            norm_mode="full",
            mhc_ballast_constraints={"constants_by_layer": {1: torch.randn(4, 64)}},
        )

    # String-keyed diagnostics with downstream_scope='all' preserve downstream gate/write matrices (Codex P2).
    str_diag = {
        "output_constants_by_layer": {"1": torch.randn(4, 64), "2": torch.randn(4, 64)},
        "gate_write_matrices_by_layer": {"1": [torch.randn(2, 256)], "2": [torch.randn(2, 256)]},
    }
    all_constraints = build_mhc_ballast_constraints(str_diag, target="writer", downstream_scope="all")
    assert len(all_constraints["gate_write_by_layer"][1]) == 1

    # 2-HC block (e.g. Qwen4Exp mlp_hyper_connection) includes intra-block MLP HC in downstream_gate_write_by_layer (Claude Major 2).
    model.model.layers[1].mlp_hyper_connection = nn.Module()
    model.model.layers[1].mlp_hyper_connection.input_mix_weight_down = nn.Linear(4 * 64, 2, bias=False)
    tok = _DummyTokenizer()
    diag_2hc = collect_mhc_ballast_diagnostics(model, tok, PromptSet("calib", ["a b c", "d e f"]), batch_size=2)
    assert len(diag_2hc["intra_block_mlp_gate_write_by_layer"][1]) == 1
    assert len(diag_2hc["downstream_gate_write_by_layer"][1]) == 3  # 1 intra-block MLP HC + 2 block-2 entry mats
    assert diag_2hc["manifest_summary"]["by_layer"]["1"]["has_next_block_gate_write"] is True

    # If next block (layer 2) lacks recognized gate/write matrices, intra-block MLP HC alone MUST NOT count as
    # complete downstream coverage for non-final layer 1 (Codex P1a).
    blk2 = model.model.layers[2]
    orig_wd, orig_ww = blk2.W_d, blk2.W_w
    del blk2.W_d
    del blk2.W_w
    blk2.custom_unrecognized_gate_a = orig_wd
    blk2.custom_unrecognized_gate_b = orig_ww
    blk2.forward = lambda streams: streams
    diag_missing_next = collect_mhc_ballast_diagnostics(model, tok, PromptSet("calib", ["a b c", "d e f"]), batch_size=2)
    assert diag_missing_next["manifest_summary"]["by_layer"]["1"]["has_intra_block_mlp_gate_write"] is True
    assert diag_missing_next["manifest_summary"]["by_layer"]["1"]["has_next_block_gate_write"] is False
    assert 1 in diag_missing_next["constraints"]["missing_next_block_gate_write_layers"]
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        project_mhc_protected_direction(r, diag_missing_next, layer=1, target="writer")
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        apply_edit(
            model,
            r,
            attn_alphas={1: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            mhc_ballast_constraints=diag_missing_next["constraints"],
        )
    with pytest.warns(RuntimeWarning, match="missing downstream gate/write diagnostics"):
        rep_mn = strata_cvec.check_cvec_ballast_safety(
            {1: r.tolist()}, arch="qwen4_moe", ballast_diagnostics=diag_missing_next
        )
    assert rep_mn["verified"] is False
    assert rep_mn["safe"] is False

    # Missing requested layer in project_mhc_protected_direction raises instead of returning unprotected vector (Codex P1b).
    with pytest.raises(ValueError, match="missing stream constants for requested layer 99"):
        project_mhc_protected_direction(r, diag_2hc, layer=99, target="writer")

    # Pooled layer=None projection ALSO rejects diagnostics containing any non-final layer with missing next-block gw.
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        project_mhc_protected_direction(r, diag_missing_next, layer=None, target="writer")

    # Nested raw nn.Parameter gate/write weights inside an eligible HC sub-container are discovered (Codex P1a)
    # and skipped non-matrix parameters are not duplicated by the parameter scan (Claude Major).
    sub_hc = nn.Module()
    sub_hc.phi_pre = nn.Parameter(torch.randn(2, 4 * 64))
    model.model.layers[0].attn_hyper_connection = sub_hc
    found_with_param, skipped_with_param = block_gate_write_matrices(
        model.model.layers[0], hidden_size=64, return_skipped=True
    )
    assert "attn_hyper_connection.phi_pre" in found_with_param
    assert sum(1 for s in skipped_with_param if s["name"] == "inject_weight") == 1

    # downstream_scope='all' flags layer 0 when later block 2 is missing gate/write matrices even if block 1 has them (Codex P1b).
    all_scope_missing = build_mhc_ballast_constraints(diag_missing_next, target="writer", downstream_scope="all")
    assert 0 in all_scope_missing["missing_next_block_gate_write_layers"]

    # target='block_input' requires the final block's own entry gate/write matrices (no final-layer exemption, Codex P2).
    final_no_gw = diagnose_stream_constants(
        {0: torch.randn(4, 4, 8), 1: torch.randn(4, 4, 8)},
        gate_write_matrices_by_layer={0: [torch.randn(2, 32)], 1: []},
        num_layers=2,
    )
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        project_mhc_protected_direction(torch.randn(8), final_no_gw, layer=1, target="block_input")
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        project_mhc_protected_direction(torch.randn(8), final_no_gw, layer=None, target="block_input")

    # Partial output_streams_by_layer MUST NOT silently substitute input constants for layers missing output (Codex P1a).
    partial_out_diag = diagnose_stream_constants(
        {0: torch.randn(4, 4, 8), 1: torch.randn(4, 4, 8)},
        output_streams_by_layer={0: torch.randn(4, 4, 8)},
        gate_write_matrices_by_layer={0: [torch.randn(2, 32)], 1: [torch.randn(2, 32)]},
        num_layers=2,
    )
    assert 0 in partial_out_diag["output_constants_by_layer"]
    assert 1 not in partial_out_diag["output_constants_by_layer"]
    with pytest.raises(ValueError, match="missing stream constants for requested layer 1"):
        project_mhc_protected_direction(torch.randn(8), partial_out_diag, layer=1, target="writer")

    # apply_edit ALSO refuses active layer with gate/write matrices but missing stream constants (Codex P1 + Claude Major).
    partial_writer_c = build_mhc_ballast_constraints(
        diagnose_stream_constants(
            {0: torch.randn(4, 4, 64), 1: torch.randn(4, 4, 64), 2: torch.randn(4, 4, 64)},
            output_streams_by_layer={0: torch.randn(4, 4, 64)},
            gate_write_matrices_by_layer={0: [torch.randn(2, 256)], 1: [torch.randn(2, 256)], 2: [torch.randn(2, 256)]},
            num_layers=3,
        ),
        target="writer",
    )
    with pytest.raises(ValueError, match="missing stream constants for active layer"):
        apply_edit(
            model,
            r,
            attn_alphas={1: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            mhc_ballast_constraints=partial_writer_c,
        )
    # Opting out via require_constants=False permits gate/write-only projection explicitly.
    undo_nc = WeightUndo(model=model)
    partial_writer_c_opt = dict(partial_writer_c, require_constants=False)
    stats_nc = apply_edit(
        model,
        r,
        attn_alphas={1: 1.0},
        mlp_alphas={},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        mhc_ballast_constraints=partial_writer_c_opt,
        undo=undo_nc,
    )
    assert stats_nc["mhc_ballast_protection"]["missing_constants_layers"] == []
    undo_nc.restore()

    # Block whose input was uncapturable MUST NOT substitute output means as input_constants_by_layer (Codex P2).
    class _OutputOnlyBlock(nn.Module):
        def __init__(self, inner_blk):
            super().__init__()
            self.inner = inner_blk
            self.W_d = inner_blk.W_d
            self.W_w = inner_blk.W_w

        def forward(self, flat_token_ids: torch.Tensor) -> torch.Tensor:
            # Takes a 2D (B, T) tensor (not capturable as 4D/S*H streams), outputs 4D streams!
            b, t = flat_token_ids.shape
            h = torch.ones(b, t, 4, 32)
            return self.inner(h)

    class _OutputOnlyModel(nn.Module):
        def __init__(self):
            super().__init__()
            base = _Dummy4StreamModel(hidden=32, num_streams=4).eval()
            self.config = base.config
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_OutputOnlyBlock(base.model.layers[0])])

        def forward(self, input_ids, attention_mask=None):
            return self.model.layers[0](input_ids)

    oo_diag = collect_mhc_ballast_diagnostics(_OutputOnlyModel().eval(), tok, PromptSet("calib", ["a b c", "d e f"]), batch_size=2)
    assert 0 in oo_diag["output_constants_by_layer"]
    assert 0 not in oo_diag["input_constants_by_layer"]
    with pytest.raises(ValueError, match="missing stream constants for requested layer 0"):
        project_mhc_protected_direction(torch.randn(32), oo_diag, layer=0, target="block_input")

    # diagnose_stream_constants rejects num_layers smaller than observed layer indices.
    with pytest.raises(ValueError, match=">= num_layers"):
        diagnose_stream_constants({0: torch.randn(2, 4, 8), 2: torch.randn(2, 4, 8)}, num_layers=2)

    # Keyword-invoked decoder blocks (hidden_states=...) still capture distinct input vs output constants (Codex P2).
    class _KwargWrapperModel(nn.Module):
        def __init__(self, inner: _Dummy4StreamModel):
            super().__init__()
            self.config = inner.config
            self.inner = inner
            self.model = inner.model

        def forward(self, input_ids, attention_mask=None):
            x = self.model.embed_tokens(input_ids)
            h = x.unsqueeze(2).expand(-1, -1, self.model.layers[0].num_streams, -1).contiguous()
            for blk in self.model.layers:
                h = blk(streams=h)
            return type("Out", (), {"logits": self.inner.lm_head(h.mean(dim=2))})()

    kw_base = _Dummy4StreamModel(hidden=32, num_streams=4).eval()
    kw_model = _KwargWrapperModel(kw_base).eval()
    kw_diag = collect_mhc_ballast_diagnostics(kw_model, tok, PromptSet("calib", ["a b c", "d e f"]), batch_size=2)
    assert kw_diag["manifest_summary"]["by_layer"]["0"]["stream_capture_position"] == "input+output"
    assert not torch.allclose(kw_diag["input_constants_by_layer"][0], kw_diag["output_constants_by_layer"][0])


def test_strata_cvec_ballast_safety_coverage_offset_honest_flag_and_arch_matching(tmp_path):
    """#1405 Strata cvec audit (Codex P1b/P2 + Claude M5/Major 1): Strata 0-based layer alignment (direction.l ->
    hf_layer l), requiring both constants & downstream gate/write coverage, refusing dishonest ballast_protected=True
    stamp, unverified missing-file state, and Qwen3-8B non-false-positive."""
    # Single-stream dense Qwen3-8B must NOT be flagged as multi-stream!
    assert strata_cvec.is_multi_stream_cvec_arch("Qwen3-8B") is False
    assert strata_cvec.is_multi_stream_cvec_arch("Qwen/Qwen3-8B") is False
    assert strata_cvec.is_multi_stream_cvec_arch("Qwen3-8B-Instruct") is False
    assert strata_cvec.is_multi_stream_cvec_arch("qwen35moe") is False
    assert strata_cvec.is_multi_stream_cvec_arch("qwen4_moe") is True
    assert strata_cvec.is_multi_stream_cvec_arch("qwen3.8_flash_next") is True
    assert strata_cvec.is_multi_stream_cvec_arch("Qwen/Qwen3.8-27B-BF16") is True
    assert strata_cvec.is_multi_stream_cvec_arch("qwen38moe") is True

    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["one two three four", "five six seven eight"])
    diag = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=2, protect_early_layers=2)

    # 1) Multi-stream arch without ballast protection warns on write_control_vector_gguf.
    m2_dir = diag["output_constants_by_layer"][2][2].tolist()
    with pytest.warns(RuntimeWarning, match="multi-stream architecture"):
        strata_cvec.write_control_vector_gguf(
            tmp_path / "unguarded_qwen4.gguf",
            {2: m2_dir},  # Strata direction.2 -> hf_layer 2 (offset=0, matching Strata C++ layer.cpp)
            model_hint="qwen4_moe",
        )

    # 2) Passing ballast_diagnostics checks Strata direction.1 -> hf_layer 1 (early when protect_early_layers=2!).
    with pytest.warns(RuntimeWarning, match="early ballast-generating layer"):
        rep_early = strata_cvec.check_cvec_ballast_safety(
            {1: diag["output_constants_by_layer"][1][2].tolist()},
            arch="qwen4_moe",
            ballast_diagnostics=diag,
        )
    assert rep_early["safe"] is False
    assert rep_early["by_layer"][1]["hf_layer"] == 1
    assert rep_early["by_layer"][1]["early_protected_layer"] is True

    # 3) Refuses stamping ballast_protected=True when direction violates ballast alignment (M5).
    with pytest.warns(RuntimeWarning, match="constant alignment"):
        with pytest.raises(ValueError, match="refusing to stamp controlvector.ballast_protected=True"):
            strata_cvec.write_control_vector_gguf(
                tmp_path / "dishonest_qwen4.gguf",
                {2: m2_dir},
                model_hint="qwen4_moe",
                ballast_diagnostics=diag,
                ballast_protected=True,
            )

    # 4) Partial diagnostics (constants only, missing downstream gate/write) must NOT report safe=True (Codex P1b).
    with pytest.warns(RuntimeWarning, match="missing downstream gate/write diagnostics"):
        rep_partial = strata_cvec.check_cvec_ballast_safety(
            {2: m2_dir},
            arch="qwen4_moe",
            ballast_diagnostics={
                "output_constants_by_layer": {2: diag["output_constants_by_layer"][2]},
                "downstream_gate_write_by_layer": {},
            },
        )
    assert rep_partial["safe"] is False
    assert rep_partial["verified"] is False

    # Partial / sparse diagnose_stream_constants subsets MUST NOT be misclassified as final layers (Claude Major).
    torch.manual_seed(41)
    sparse_diag = diagnose_stream_constants(
        {0: torch.randn(4, 4, 8), 2: torch.randn(4, 4, 8)},
        gate_write_matrices_by_layer={0: [torch.randn(2, 32)], 2: [torch.randn(2, 32)]},
    )
    assert sparse_diag["manifest_summary"]["by_layer"]["0"]["is_final_layer"] is False
    assert sparse_diag["manifest_summary"]["by_layer"]["2"]["is_final_layer"] is False
    r8, _ = project_direction_to_protected_nullspace(
        torch.randn(8), constants=sparse_diag["output_constants_by_layer"][2]
    )
    with pytest.warns(RuntimeWarning, match="missing downstream gate/write diagnostics"):
        rep_sparse = strata_cvec.check_cvec_ballast_safety(
            {2: r8.tolist()},
            arch="qwen4_moe",
            ballast_diagnostics=sparse_diag,
        )
    assert rep_sparse["verified"] is False
    assert rep_sparse["safe"] is False
    with pytest.warns(RuntimeWarning, match="missing downstream gate/write diagnostics"):
        with pytest.raises(ValueError, match="refusing to stamp controlvector.ballast_protected=True"):
            strata_cvec.write_control_vector_gguf(
                tmp_path / "sparse_dishonest.gguf",
                {2: r8.tolist()},
                model_hint="qwen4_moe",
                ballast_diagnostics=sparse_diag,
                ballast_protected=True,
            )
    # Explicitly supplying num_layers=3 marks layer 2 as the genuine final layer.
    final_diag = diagnose_stream_constants(
        {0: torch.randn(4, 4, 8), 1: torch.randn(4, 4, 8), 2: torch.randn(4, 4, 8)},
        gate_write_matrices_by_layer={0: [torch.randn(2, 32)], 1: [torch.randn(2, 32)], 2: [torch.randn(2, 32)]},
        num_layers=3,
    )
    assert final_diag["manifest_summary"]["by_layer"]["2"]["is_final_layer"] is True
    r8_final, _ = project_direction_to_protected_nullspace(
        torch.randn(8), constants=final_diag["output_constants_by_layer"][2]
    )
    rep_final = strata_cvec.check_cvec_ballast_safety(
        {2: r8_final.tolist()},
        arch="qwen4_moe",
        ballast_diagnostics=final_diag,
    )
    assert rep_final["verified"] is True
    assert rep_final["safe"] is True

    # Missing/remote cvec file with diagnostics reports safe=None (unverified), NOT True (M5).
    with pytest.warns(RuntimeWarning, match="unverified"):
        _args, remote_info = strata_cvec.cvec_engine_args(
            tmp_path / "remote_only_missing.gguf",
            arch="qwen4_moe",
            ballast_diagnostics=diag,
        )
    assert remote_info is not None
    assert remote_info["ballast_safety"]["verified"] is False
    assert remote_info["ballast_safety"]["safe"] is None

    # 5) Properly projected direction for hf_layer 2 (Strata direction.2) passes cleanly with offset=0!
    torch.manual_seed(13)
    r_proj, _ = project_mhc_protected_direction(torch.randn(64), diag, layer=2, target="writer")
    safe_path = tmp_path / "safe_qwen4.gguf"
    strata_cvec.write_control_vector_gguf(
        safe_path,
        {2: r_proj.tolist()},
        model_hint="qwen4_moe",
        ballast_diagnostics=diag,
        ballast_protected=True,
    )
    meta, _dirs = strata_cvec.read_control_vector_gguf(safe_path)
    assert meta["controlvector.ballast_protected"] is True

    _args, info = strata_cvec.cvec_engine_args(
        safe_path,
        arch="qwen4_moe",
        ballast_diagnostics=diag,
    )
    assert info is not None
    assert info["ballast_safety"]["safe"] is True
    assert info["ballast_safety"]["verified"] is True
    assert info["ballast_safety"]["by_layer"][2]["hf_layer"] == 2
    assert info["ballast_safety"]["by_layer"][2]["max_constant_cosine"] < 1e-5
    assert info["ballast_safety"]["by_layer"][2]["max_gate_write_cosine"] < 1e-5


def test_block_input_hook_respects_ballast_protection_and_layer_exclusions():
    """block_input_hook with target='block_input' excludes early/negligible layers and projects rows orthogonal
    to each block's input stream constants m_in(l)."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["one two three", "four five six seven eight"])
    diag = collect_mhc_ballast_diagnostics(
        model, tok, prompts, batch_size=2, protect_early_layers=1, negligible_write_threshold=1e-3
    )
    constraints = build_mhc_ballast_constraints(diag, target="block_input")
    torch.manual_seed(19)
    direction = torch.randn(4, 64)
    hook = block_input_hook(
        model,
        direction,
        alphas={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        ballast_protection=constraints,
    )
    try:
        assert 0 not in hook.unit_rows
        assert 3 not in hook.unit_rows
        assert 1 in hook.unit_rows and 2 in hook.unit_rows
        m1_in = diag["input_constants_by_layer"][1].double()
        u1 = hook.unit_rows[1].double()
        assert float((m1_in @ u1).abs().max().item()) < 1e-6
        rec = hook.record()
        assert rec["mhc_ballast_protection"]["active"] is True
        assert rec["mhc_ballast_protection"]["excluded_early_layers"] == [0]
        assert 3 in rec["mhc_ballast_protection"]["excluded_negligible_write_layers"]
    finally:
        hook.remove()

    # block_input_hook with protect_gate_write=True rejects active layer missing gate/write matrices (Codex P2).
    bad_bi_constraints = {
        "target": "block_input",
        "constants_by_layer": {1: diag["input_constants_by_layer"][1]},
        "gate_write_by_layer": {},
        "require_gate_write": True,
    }
    with pytest.raises(ValueError, match="missing gate/write matrices"):
        block_input_hook(model, direction, alphas={1: 1.0}, ballast_protection=bad_bi_constraints)


def test_snapshot_pairs_restores_aliases_cycles_nested_mutations_without_contaminating_snapshot():
    """Issue #1511 (Defect 5a): snapshot_pairs / put_pair_at_its_object preserve aliased & cyclic references,
    never skip mutated nested slots via a shared `seen` set, and isolate snapshot copies from later live writes."""
    from ablator.extract.mhc import pair_ids, put_pair_at_its_object, snapshot_pairs

    # 1) Aliased slots: both slots restore exact shared identity & original contents even after slot replacement.
    shared = [1, 2]
    aliased = [shared, shared]
    snap_alias = snapshot_pairs(aliased)
    assert snap_alias is not None
    assert 0 in snap_alias[2] and 1 in snap_alias[2] and snap_alias[2][0] is snap_alias[2][1]
    shared.append(99)
    aliased[1] = [1, 2]  # same value, different object identity!
    put_ids = put_pair_at_its_object(snap_alias)
    assert id(aliased) in put_ids and id(shared) in put_ids
    assert aliased[0] is shared and aliased[1] is shared
    assert shared == [1, 2]

    # 2) Self-cycle and mutual cycle: pair_ids terminates and restoration re-links the live cycle.
    cyc: list = []
    cyc.append(cyc)
    snap_cyc = snapshot_pairs(cyc)
    assert snap_cyc is not None and pair_ids(snap_cyc) == {id(cyc)}
    cyc[0] = "broken"
    cyc.append("extra")
    put_pair_at_its_object(snap_cyc)
    assert len(cyc) == 1 and cyc[0] is cyc

    t_leaf = torch.tensor([1.0, 2.0])
    node_a: dict = {"t": t_leaf}
    node_b: dict = {"a": node_a}
    node_a["b"] = node_b
    snap_mut = snapshot_pairs(node_a)
    assert snap_mut is not None and pair_ids(snap_mut) == {id(node_a), id(node_b), id(t_leaf)}
    t_leaf.mul_(5.0)
    node_b["a"] = None
    put_pair_at_its_object(snap_mut)
    assert torch.equal(t_leaf, torch.tensor([1.0, 2.0]))
    assert node_b["a"] is node_a and node_a["b"] is node_b

    # 3) Nested-only mutation: outer list untouched, inner list mutated -> MUST still restore inner!
    inner = [10, 20]
    outer = [inner]
    snap_nested = snapshot_pairs(outer)
    assert snap_nested is not None
    inner[0] = -999
    restored_ids = put_pair_at_its_object(snap_nested)
    assert id(inner) in restored_ids
    assert inner == [10, 20] and outer[0] is inner
    # Unchanged second restore returns empty set.
    assert put_pair_at_its_object(snap_nested) == set()

    # 4) Snapshot isolation across repeated mutate -> restore cycles (including non-child mutable writes).
    box = SimpleNamespace(items=[1, 2], extra={"k": [3, 4]})
    snap_box = snapshot_pairs(box)
    assert snap_box is not None
    # Simulate non-child slot restore by dropping child entry for 'extra', then mutating restored value twice.
    snap_box_no_child = (snap_box[0], snap_box[1], {})
    box.extra = {"mutated": True}
    put_pair_at_its_object(snap_box_no_child)
    assert box.extra == {"k": [3, 4]}
    box.extra["k"].append(999)  # mutates live value; MUST NOT contaminate snapshot!
    put_pair_at_its_object(snap_box_no_child)
    assert box.extra == {"k": [3, 4]}


def test_mhc_centered_stream_hook_rows_by_layer_disambiguation():
    """Issue #1511 (Defect 5b): mhc_centered_stream_hook disambiguates shared rank-L bases vs (L, H) and
    (L+1, H) per-layer stacks via explicit rows_by_layer, and fails closed when 2D shape matches L or L+1."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["the quick brown fox", "multi stream residuals bias"])
    diag = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=2)

    torch.manual_seed(1511)
    q_rank_l, _ = torch.linalg.qr(torch.randn(64, 4, dtype=torch.float64), mode="reduced")
    shared_rank4 = q_rank_l.T.float().contiguous()  # (L=4, 64)
    stack_l_plus_1 = torch.randn(5, 64)  # (L+1=5, 64) with embedding row 0

    # Ambiguous (L, H) and (L+1, H) with rows_by_layer=None fail closed.
    with pytest.raises(ValueError, match="ambiguous 2D direction shape"):
        mhc_centered_stream_hook(model, shared_rank4, alphas={1: 1.0}, diagnostics=diag)
    with pytest.raises(ValueError, match="ambiguous 2D direction shape"):
        mhc_centered_stream_hook(model, stack_l_plus_1, alphas={1: 1.0}, diagnostics=diag)

    # rows_by_layer=False preserves full rank-4 shared basis (never dropped to rank 1!).
    with mhc_centered_stream_hook(
        model, shared_rank4, alphas={1: 1.0}, diagnostics=diag, rows_by_layer=False
    ) as h_shared:
        assert h_shared.projected_by_layer[1].shape == (4, 64)

    # rows_by_layer=True on (L+1, H) stack uses row l+1 (rank 1, never projecting all 5 rows at once!).
    with mhc_centered_stream_hook(
        model, stack_l_plus_1, alphas={1: 1.0}, diagnostics=diag, rows_by_layer=True
    ) as h_l1:
        assert h_l1.projected_by_layer[1].shape == (1, 64)
        expected_1, _ = project_mhc_protected_direction(stack_l_plus_1[2], diag, layer=1, target="writer")
        assert abs(float((h_l1.projected_by_layer[1][0].double() @ expected_1.double()).item())) > 1.0 - 1e-5

    # rows_by_layer=True on (L, H) stack uses row l.
    with mhc_centered_stream_hook(
        model, shared_rank4, alphas={1: 1.0}, diagnostics=diag, rows_by_layer=True
    ) as h_l:
        assert h_l.projected_by_layer[1].shape == (1, 64)
        expected_l, _ = project_mhc_protected_direction(shared_rank4[1], diag, layer=1, target="writer")
        assert abs(float((h_l.projected_by_layer[1][0].double() @ expected_l.double()).item())) > 1.0 - 1e-5

    # Explicit {layer: row} mapping (matching apply_edit convention).
    with mhc_centered_stream_hook(
        model, stack_l_plus_1, alphas={1: 1.0}, diagnostics=diag, rows_by_layer={1: 4}
    ) as h_map:
        expected_m, _ = project_mhc_protected_direction(stack_l_plus_1[4], diag, layer=1, target="writer")
        assert abs(float((h_map.projected_by_layer[1][0].double() @ expected_m.double()).item())) > 1.0 - 1e-5


def test_qwen4_final_mixer_protection_partial_diagnose_and_writer_fail_closed():
    """Issue #1511 (Defects 5c & 5d):
    - collect_mhc_ballast_diagnostics collects Qwen4 final `hyper_connection_mixer` gate matrices for the last layer;
    - diagnose_stream_constants on a subset of layers retains next-layer `l+1` static gate/write matrices;
    - project_mhc_protected_direction(..., target='writer') fails closed instead of falling back to same-layer gates."""
    # 1) Final hyper_connection_mixer on the last decoder layer (Qwen4 topology).
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    final_mixer = nn.Module()
    torch.manual_seed(33)
    final_mixer.input_mix_weight_down = nn.Linear(4 * 64, 2, bias=False)
    model.model.hyper_connection_mixer = final_mixer

    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["one two three four", "five six seven eight"])
    diag = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=2)
    assert diag["has_final_mixer"] is True
    assert diag["has_final_mixer_gate_write"] is True
    assert diag["manifest_summary"]["has_final_mixer"] is True
    assert diag["manifest_summary"]["has_final_mixer_gate_write"] is True
    assert len(diag["final_mixer_gate_write_matrices"]) == 1
    assert diag["manifest_summary"]["final_mixer_path"] == "model.hyper_connection_mixer"
    assert diag["manifest_summary"]["by_layer"]["3"]["has_final_mixer"] is True
    assert diag["manifest_summary"]["by_layer"]["3"]["has_final_mixer_gate_write"] is True
    assert len(diag["downstream_gate_write_by_layer"][3]) == 1

    # Writer projection on the last layer (layer 3) is strictly orthogonal to final_mixer.input_mix_weight_down!
    torch.manual_seed(44)
    r3_perp, rep3 = project_mhc_protected_direction(torch.randn(64), diag, layer=3, target="writer")
    assert rep3["max_gate_write_dot"] < 1e-5
    fm_rows = extract_gate_write_rows([final_mixer.input_mix_weight_down], 64)
    assert float((fm_rows @ r3_perp.double()).abs().max().item()) < 1e-5

    # downstream_scope='all' also carries final_mixer_gate_write_matrices on every layer including layer 3.
    all_c = build_mhc_ballast_constraints(diag, target="writer", downstream_scope="all")
    assert len(all_c["gate_write_by_layer"][3]) == 1
    assert all_c["missing_next_block_gate_write_layers"] == []

    # 2) Partial-layer diagnose_stream_constants keeps next-layer l+1 static gate/write matrices!
    torch.manual_seed(55)
    w_l1 = torch.randn(2, 4 * 32)
    w_l2 = torch.randn(2, 4 * 32)
    partial = diagnose_stream_constants(
        {1: torch.randn(8, 4, 32)},
        gate_write_matrices_by_layer={1: [w_l1], 2: [w_l2]},
        num_layers=4,
    )
    assert partial["has_final_mixer"] is False
    assert partial["manifest_summary"]["has_final_mixer"] is False
    assert partial["manifest_summary"]["by_layer"]["1"]["has_next_block_gate_write"] is True
    assert partial["manifest_summary"]["by_layer"]["1"]["downstream_gate_write_layer"] == 2
    assert len(partial["downstream_gate_write_by_layer"][1]) == 1
    r_part, _ = project_mhc_protected_direction(torch.randn(32), partial, layer=1, target="writer")
    w2_rows = extract_gate_write_rows([w_l2], 32)
    assert float((w2_rows @ r_part.double()).abs().max().item()) < 1e-5

    # 3) Defect 5d: target='writer' MUST NOT fall back from empty/missing downstream_gate_write_by_layer
    # to same-layer gate_write_matrices_by_layer!
    for bad_diag in (
        {"output_constants_by_layer": {1: torch.randn(4, 32)}, "downstream_gate_write_by_layer": {}, "gate_write_matrices_by_layer": {1: [w_l1]}},
        {"output_constants_by_layer": {1: torch.randn(4, 32)}, "gate_write_matrices_by_layer": {1: [w_l1]}},
    ):
        with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
            project_mhc_protected_direction(torch.randn(32), bad_diag, layer=1, target="writer")


def test_final_mixer_coverage_required_independently_of_intra_block_gates():
    """Issue #1511 (Codex Round 1 P1): when the final layer has a final mixer with unreadable gate matrices
    (`has_final_mixer=True, has_final_mixer_gate_write=False`) AND non-empty intra-block MLP gates
    (`downstream_gate_write_by_layer[L-1]` non-empty), single-layer projection, pooled projection,
    build_mhc_ballast_constraints, apply_edit, and mhc_centered_stream_hook (both downstream_scope='next'
    and 'all') MUST all fail closed; and once valid final-mixer gate matrices are present, all succeed."""
    import warnings

    hidden = 128
    model = _Dummy4StreamModel(hidden=hidden, num_streams=4).eval()
    # Make layer 3 active (non-negligible write) so default mhc_centered_stream_hook and cvec audit exercise it.
    model.model.layers[3] = _DummyGatedResidualBlock(
        hidden, 4, layer_idx=3, ballast_stream=2, negligible_write=False
    ).eval()
    # Add an intra-block MLP HC gate on layer 3 so downstream_gate_write_by_layer[3] is non-empty even without
    # readable final-mixer matrices.
    torch.manual_seed(151101)
    model.model.layers[3].mlp_hyper_connection = nn.Module()
    model.model.layers[3].mlp_hyper_connection.input_mix_weight_down = nn.Linear(4 * hidden, 1, bias=False)

    unreadable_mixer = nn.Module()
    unreadable_mixer.custom_unrecognized_gate = nn.Linear(4 * hidden, 1, bias=False)
    model.model.hyper_connection_mixer = unreadable_mixer

    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["one two three four", "five six seven eight"])
    diag_unreadable = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=2)

    assert diag_unreadable["has_final_mixer"] is True
    assert diag_unreadable["has_final_mixer_gate_write"] is False
    assert diag_unreadable["manifest_summary"]["has_final_mixer"] is True
    assert diag_unreadable["manifest_summary"]["has_final_mixer_gate_write"] is False
    assert diag_unreadable["manifest_summary"]["by_layer"]["3"]["is_final_layer"] is True
    assert diag_unreadable["manifest_summary"]["by_layer"]["3"]["has_final_mixer"] is True
    assert diag_unreadable["manifest_summary"]["by_layer"]["3"]["has_final_mixer_gate_write"] is False
    assert diag_unreadable["manifest_summary"]["by_layer"]["3"]["has_intra_block_mlp_gate_write"] is True
    assert len(diag_unreadable["downstream_gate_write_by_layer"][3]) == 1

    c_next_bad = build_mhc_ballast_constraints(diag_unreadable, target="writer", downstream_scope="next")
    c_all_bad = build_mhc_ballast_constraints(diag_unreadable, target="writer", downstream_scope="all")
    assert c_next_bad["missing_next_block_gate_write_layers"] == [3]
    assert c_all_bad["missing_next_block_gate_write_layers"] == [0, 1, 2, 3]

    torch.manual_seed(151102)
    r = torch.randn(hidden)

    with pytest.raises(ValueError, match="final mixer"):
        project_mhc_protected_direction(r, diag_unreadable, layer=3, target="writer")
    with pytest.raises(ValueError, match="final mixer"):
        project_mhc_protected_direction(r, diag_unreadable, layer=None, target="writer")
    with pytest.raises(ValueError, match="final mixer"):
        mhc_centered_stream_hook(
            model, r, alphas={3: 1.0}, diagnostics=diag_unreadable, downstream_scope="next"
        )
    with pytest.raises(ValueError, match="final mixer"):
        mhc_centered_stream_hook(
            model, r, alphas={3: 1.0}, diagnostics=diag_unreadable, downstream_scope="all"
        )
    # Under downstream_scope='all', even a non-final layer fails closed when the model's final mixer lacks gates.
    with pytest.raises(ValueError, match="final mixer"):
        mhc_centered_stream_hook(
            model, r, alphas={2: 1.0}, diagnostics=diag_unreadable, downstream_scope="all"
        )
    modules = find_edit_modules(model, moe_experts="shared", mhc_block_input=True, classify_input=False)
    with pytest.raises(ValueError, match="missing complete downstream gate/write matrices"):
        apply_edit(
            model,
            r,
            attn_alphas={3: 1.0},
            mlp_alphas={},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            mhc_ballast_constraints=c_next_bad,
        )

    # Now expose readable final-mixer gate matrices alongside the intra-block MLP gate: all paths succeed!
    readable_mixer = nn.Module()
    torch.manual_seed(151103)
    readable_mixer.input_mix_weight_down = nn.Linear(4 * hidden, 1, bias=False)
    model.model.hyper_connection_mixer = readable_mixer

    diag_readable = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=2)
    assert diag_readable["has_final_mixer"] is True
    assert diag_readable["has_final_mixer_gate_write"] is True
    assert diag_readable["manifest_summary"]["by_layer"]["3"]["has_final_mixer_gate_write"] is True
    assert diag_readable["manifest_summary"]["by_layer"]["3"]["has_next_block_gate_write"] is False
    assert len(diag_readable["downstream_gate_write_by_layer"][3]) == 2

    c_next_ok = build_mhc_ballast_constraints(diag_readable, target="writer", downstream_scope="next")
    c_all_ok = build_mhc_ballast_constraints(diag_readable, target="writer", downstream_scope="all")
    assert c_next_ok["missing_next_block_gate_write_layers"] == []
    assert c_all_ok["missing_next_block_gate_write_layers"] == []

    fm_rows = extract_gate_write_rows([readable_mixer.input_mix_weight_down], hidden)
    intra_rows = extract_gate_write_rows([model.model.layers[3].mlp_hyper_connection.input_mix_weight_down], hidden)

    r3_ok, _ = project_mhc_protected_direction(r, diag_readable, layer=3, target="writer")
    assert float((fm_rows @ r3_ok.double()).abs().max().item()) < 1e-5
    assert float((intra_rows @ r3_ok.double()).abs().max().item()) < 1e-5

    r_pool_ok, _ = project_mhc_protected_direction(r, diag_readable, layer=None, target="writer")
    assert float((fm_rows @ r_pool_ok.double()).abs().max().item()) < 1e-5
    assert float((intra_rows @ r_pool_ok.double()).abs().max().item()) < 1e-5

    with mhc_centered_stream_hook(
        model, r, alphas={3: 1.0}, diagnostics=diag_readable, downstream_scope="next"
    ) as h_next:
        assert float((fm_rows @ h_next.projected_by_layer[3][0].double()).abs().max().item()) < 1e-5

    with mhc_centered_stream_hook(
        model, r, alphas={3: 1.0}, diagnostics=diag_readable, downstream_scope="all"
    ) as h_all_3:
        assert float((fm_rows @ h_all_3.projected_by_layer[3][0].double()).abs().max().item()) < 1e-5

    with mhc_centered_stream_hook(
        model, r, alphas={2: 1.0}, diagnostics=diag_readable, downstream_scope="all"
    ) as h_all_2:
        assert float((fm_rows @ h_all_2.projected_by_layer[2][0].double()).abs().max().item()) < 1e-5

    # Strata cvec ballast safety also verifies cleanly on layer 3 without a next decoder block!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_ok = strata_cvec.check_cvec_ballast_safety(
            {3: r3_ok.tolist()}, arch="qwen4_moe", ballast_diagnostics=diag_readable
        )
    assert caught == []
    assert rep_ok["by_layer"][3]["covered"] is True
    assert rep_ok["verified"] is True
    assert rep_ok["safe"] is True


def test_mhc_contents_differ_collect_block_inputs_2d_forwards_read_and_nullspace_live_center():
    """Issue #1511 (Defect 5e):
    - contents_differ handles mismatched devices/dtypes/shapes without RuntimeError;
    - collect_block_inputs handles 2D (B, H) norm inputs without IndexError and records true forwards_read
      (not inverted skipped count) for incompletely read blocks;
    - project_streams_centered_protected honors mode='nullspace', center_source='live'."""
    from ablator.extract.mhc import collect_block_inputs, contents_differ

    # 1) contents_differ across dtypes, shapes, and devices (CPU vs meta / CUDA if present).
    t_f32 = torch.ones(4, dtype=torch.float32)
    t_f16 = torch.ones(4, dtype=torch.float16)
    t_meta = torch.empty(4, dtype=torch.float32, device="meta")
    assert contents_differ(t_f32, t_f16) is True
    assert contents_differ(t_f32, torch.ones(5, dtype=torch.float32)) is True
    assert contents_differ(t_f32, t_meta) is True
    assert contents_differ(t_f32, t_f32.clone()) is False
    if torch.cuda.is_available():
        assert contents_differ(t_f32, t_f32.to("cuda")) is True

    # 2) collect_block_inputs: 2D norm input (no IndexError) + accurate forwards_read on skipped batch.
    class _Block2DAndSkip(nn.Module):
        def __init__(self, hidden: int = 8, *, skip_call: int | None = None):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden)
            self.skip_call = skip_call
            self._calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self._calls += 1
            if self.skip_call is not None and self._calls == self.skip_call:
                return x
            return self.input_layernorm(x)

    class _Model2D(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8, num_hidden_layers=2)
            self.embed_tokens = nn.Embedding(64, 8)
            self.layers = nn.ModuleList([
                _Block2DAndSkip(8, skip_call=None),  # runs on all 3 batches
                _Block2DAndSkip(8, skip_call=2),     # runs on 2 of 3 batches (skipped on batch 2!)
            ])

        def forward(self, input_ids: torch.Tensor, attention_mask=None):
            # Pass 2D (B, H) tensor directly into block input norms!
            h = self.embed_tokens(input_ids)[:, -1, :]
            for layer in self.layers:
                h = layer(h)
            return h

    tok = _DummyTokenizer()
    rec = collect_block_inputs(
        _Model2D().eval(),
        tok,
        PromptSet("p", ["one two", "three four", "five six"]),
        batch_size=1,
        probe=False,
    )
    # 1 embedding row + 1 complete block (block 0); block 1 ran on 2 of 3 forwards (NOT inverted 1!).
    assert rec["rows"].shape == (2, 3, 8)
    assert len(rec["blocks_read_incompletely"]) == 1
    inc = rec["blocks_read_incompletely"][0]
    assert inc["block_index"] == 1
    assert inc["forwards_read"] == 2
    assert inc["items_read"] == 2
    assert any("2 of the 3 forwards" in desc for desc in rec["rows_read_on"])

    # 3) project_streams_centered_protected with mode='nullspace', center_source='live' preserves live mean!
    torch.manual_seed(77)
    N, S, H = 32, 4, 32
    dyn = 0.2 * torch.randn(N, S, H)
    dyn = dyn - dyn.mean(dim=0, keepdim=True)
    cal_m = torch.randn(S, H)
    r_dir = torch.randn(H)
    r_dir = r_dir / r_dir.norm()
    # Shifted live batch whose mean has a strong component along r_dir, distinct from cal_m.
    shifted_streams = dyn + cal_m.unsqueeze(0) + 5.0 * r_dir.view(1, 1, H)

    out_live, meta_live = project_streams_centered_protected(
        shifted_streams, r_dir, stream_constants=cal_m, mode="nullspace", center_source="live"
    )
    assert meta_live["mode"] == "nullspace"
    assert meta_live["center_source"] == "live"
    assert meta_live["max_constant_vector_delta"] < 1e-6
    assert meta_live["max_constant_norm_delta"] < 1e-6

    out_cal, meta_cal = project_streams_centered_protected(
        shifted_streams, r_dir, stream_constants=cal_m, mode="nullspace", center_source="calibration"
    )
    assert meta_cal["center_source"] == "calibration"
    # Calibration nullspace orthogonalizes against cal_m (not shifted live_mean), so live mean shifts!
    assert meta_cal["max_constant_vector_delta"] > 0.5
    assert not torch.allclose(out_live, out_cal)
