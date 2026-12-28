"""Unit tests for issue #1405: mHC / multi-stream residual ballast stream constant protection and
bias-free gate/write network (W_d, W_w) nullspace projection constraints (Wu et al., 2026, arXiv:2612.18878).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from ablator.data import PromptSet
from ablator.edit.weights import (
    apply_edit,
    build_protected_subspace_basis,
    extract_gate_write_rows,
    find_edit_modules,
    project_direction_to_protected_nullspace,
)
from ablator.extract.mhc import (
    apply_block_input_edit,
    block_gate_write_matrices,
    block_input_hook,
    build_mhc_ballast_constraints,
    collect_mhc_ballast_diagnostics,
    diagnose_stream_constants,
    project_mhc_protected_direction,
    project_streams_centered_protected,
)
from ablator_plugin.strata import cvec as strata_cvec


class _DummyGatedResidualBlock(nn.Module):
    """Synthetic 4-stream Gated Residual / mHC block with bias-free W_d, W_u, W_w and explicit ballast stream."""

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

        # Bias-free gate down/up and write networks reading all S streams directly (arXiv:2612.18878).
        # With hidden=64 and S=4, W_d (2*4=8 rows) + W_w (4*4=16 rows) + m (4 rows) = 28 < 64 dims protected,
        # mirroring real mHC models (<= 324 / 2,560 dims).
        self.W_d = nn.Linear(num_streams * hidden, 2, bias=False)
        self.W_u = nn.Linear(2, num_streams, bias=False)
        self.W_w = nn.Linear(num_streams * hidden, num_streams, bias=False)
        with torch.no_grad():
            self.W_d.weight.copy_(0.1 * torch.randn(2, num_streams * hidden, generator=g))
            self.W_u.weight.copy_(0.1 * torch.randn(num_streams, 2, generator=g))
            self.W_w.weight.copy_(0.1 * torch.randn(num_streams, num_streams * hidden, generator=g))

        # Standard sublayer output projections matching find_edit_modules conventions.
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            self.self_attn.o_proj.weight.copy_(0.2 * torch.randn(hidden, hidden, generator=g))
            self.mlp.down_proj.weight.copy_(0.2 * torch.randn(hidden, hidden, generator=g))

        # Explicit constant injection on ballast stream (strongest at layer 0) and distinct read-gate profile so
        # min read gate != ballast stream (verifying ballast is NOT selected by min read gate alone).
        const_vec = torch.zeros(num_streams, hidden)
        const_vec[ballast_stream] = 4.0 * torch.randn(hidden, generator=g) / (hidden ** 0.5) * 3.0
        for s in range(num_streams):
            if s != ballast_stream:
                const_vec[s] = 0.2 * torch.randn(hidden, generator=g) / (hidden ** 0.5)
        self.register_buffer("stream_const_offset", const_vec)

        read_scale = torch.ones(num_streams)
        read_scale[low_read_non_ballast] = 0.05  # lowest read gate is NOT the ballast stream
        read_scale[ballast_stream] = 0.60
        self.register_buffer("read_scale", read_scale)

        write_scale = torch.full((num_streams,), 0.4)
        write_scale[ballast_stream] = 1e-4  # minimal write energy on ballast stream
        if negligible_write:
            write_scale.fill_(1e-4)  # whole sublayer has e_{l,i} < 1e-3
        self.register_buffer("write_scale", write_scale)

        self.last_write_gate: torch.Tensor | None = None
        self.last_sublayer_output: torch.Tensor | None = None
        self.last_read_gate: torch.Tensor | None = None

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: (B, T, S, H)
        B, T, S, H = streams.shape
        x = streams + self.stream_const_offset.view(1, 1, S, H)
        flat = x.reshape(B, T, S * H)
        read_gate = torch.sigmoid(self.W_u(torch.tanh(self.W_d(flat)))) * self.read_scale.view(1, 1, S)
        write_gate = torch.sigmoid(self.W_w(flat)) * self.write_scale.view(1, 1, S)

        mixed = (read_gate.unsqueeze(-1) * x).sum(dim=-2)  # (B, T, H)
        normed = self.input_layernorm(mixed)
        sub_out = self.self_attn.o_proj(normed) + self.mlp.down_proj(normed)  # (B, T, H)

        self.last_read_gate = read_gate.detach()
        self.last_write_gate = write_gate.detach()
        self.last_sublayer_output = sub_out.detach()

        return x + write_gate.unsqueeze(-1) * sub_out.unsqueeze(-2)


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
        B, T, H = e.shape
        S = self.config.num_residual_streams
        # Initialize 4 streams with small dynamic variation around embeddings; ballast stream carries low variance.
        streams = torch.stack([
            e * 1.0,
            e * 0.9,
            e * 0.05,  # ballast stream has low dynamic energy relative to its constant offset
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
    r_hat_perp is strictly orthogonal to every m_i and (W_d, W_w) row space."""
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

    # Manifest summary must be cleanly JSON-serializable and identify ballast stream 2 (not min read-gate stream 0).
    summary = diag["manifest_summary"]
    serialized = json.dumps(summary)
    assert "arXiv:2612.18878" in serialized
    assert summary["global_ballast_streams"] == [2]
    assert summary["early_protected_layers"] == [0]
    assert 3 in summary["negligible_write_layers"]
    assert 0 in summary["recommended_excluded_layers"]
    assert 3 in summary["recommended_excluded_layers"]

    # Check layer 1 metrics: ballast stream 2 has high constant ratio, low relative write energy, and differs from
    # minimum read-gate stream 0.
    l1 = summary["by_layer"]["1"]
    assert l1["ballast_streams"] == [2]
    assert l1["min_read_gate_stream"] == 0
    assert l1["ballast_differs_from_min_read_gate"] is True
    s2_rec = l1["streams"][2]
    assert s2_rec["constant_energy_ratio"] > 0.8
    assert s2_rec["relative_write_energy"] is not None
    assert s2_rec["relative_write_energy"] < 1e-3

    # Verify W_d and W_w were discovered on every block.
    for idx, block in enumerate(model.model.layers):
        gw = block_gate_write_matrices(block)
        assert "W_d" in gw and "W_w" in gw
        assert len(diag["gate_write_matrices_by_layer"][idx]) >= 2

    # Project a random refusal direction onto ker([W_d; W_w]) ∩ {m_i}^perp on layer 1 (and 2D rank-2 basis).
    torch.manual_seed(42)
    r1d = torch.randn(64)
    r_perp, rep = project_mhc_protected_direction(r1d, diag, layer=1)
    assert r_perp.shape == (64,)
    assert abs(float(r_perp.norm().item()) - 1.0) < 1e-6
    assert rep["max_constant_dot"] < 1e-6
    assert rep["max_gate_write_dot"] < 1e-6

    # Verify explicitly against m_{1, i} and every stream slice of W_d, W_w.
    m1 = diag["constants_by_layer"][1].double()
    gw_rows = extract_gate_write_rows([model.model.layers[1].W_d, model.model.layers[1].W_w], 64)
    assert float((m1 @ r_perp.double()).abs().max().item()) < 1e-6
    assert float((gw_rows @ r_perp.double()).abs().max().item()) < 1e-6

    # Also test 2D rank-2 orthonormal basis projection.
    q2, _ = torch.linalg.qr(torch.randn(64, 2, dtype=torch.float64), mode="reduced")
    r2d = q2.T.float().contiguous()
    r2d_perp, rep2 = project_mhc_protected_direction(r2d, diag, layer=1)
    assert r2d_perp.shape == (2, 64)
    assert torch.allclose(r2d_perp @ r2d_perp.T, torch.eye(2), atol=1e-5)
    assert rep2["max_constant_dot"] < 1e-6
    assert rep2["max_gate_write_dot"] < 1e-6


def test_constant_norm_delta_is_zero_under_nullspace_and_centered_protection():
    """#1405 AC2: when protection is active, constant component m_i norm delta and gate/write delta are zero
    within numerical tolerance, whereas unguarded ablation destroys m_i."""
    torch.manual_seed(99)
    N, S, H = 64, 4, 48
    # Construct 4 streams with strong constant components m_i (especially ballast stream 2).
    dyn = 0.3 * torch.randn(N, S, H)
    dyn = dyn - dyn.mean(dim=0, keepdim=True)  # zero-mean dynamic part
    true_m = torch.randn(S, H)
    true_m[2] *= 8.0  # strong ballast constant
    streams = dyn + true_m.unsqueeze(0)

    W_d = torch.randn(3, S * H) * 0.2
    W_w = torch.randn(S, S * H) * 0.2
    # Choose a direction intentionally aligned with ballast constant m_2 to prove unguarded projection destroys it.
    r_bad = true_m[2] / true_m[2].norm() + 0.5 * torch.randn(H)
    r_bad = r_bad / r_bad.norm()

    # Unguarded projection collapses ballast constant norm heavily.
    unguarded = streams - ((streams @ r_bad).unsqueeze(-1) * r_bad)
    unguarded_m_delta = float((unguarded.mean(dim=0).norm(dim=-1) - true_m.norm(dim=-1)).abs().max().item())
    assert unguarded_m_delta > 2.0

    # Protected mode 1: nullspace projection ker([W_d; W_w]) ∩ {m_i}^perp.
    out_ns, meta_ns = project_streams_centered_protected(
        streams,
        r_bad,
        alpha=1.0,
        stream_constants=true_m,
        gate_write_matrices=[W_d, W_w],
        mode="nullspace",
    )
    assert meta_ns["max_constant_norm_delta"] < 1e-6
    assert meta_ns["max_constant_vector_delta"] < 1e-6
    assert meta_ns["max_gate_write_output_delta"] < 1e-6
    # Dynamic component along r_perp was actually removed.
    assert float((out_ns - streams).norm().item()) > 1e-2

    # Protected mode 2: per-stream centered reference protection + ker([W_d; W_w]).
    out_cen, meta_cen = project_streams_centered_protected(
        streams,
        r_bad,
        alpha=1.0,
        stream_constants=true_m,
        gate_write_matrices=[W_d, W_w],
        mode="centered",
    )
    assert meta_cen["max_constant_norm_delta"] < 1e-6
    assert meta_cen["max_constant_vector_delta"] < 1e-6
    assert meta_cen["max_gate_write_output_delta"] < 1e-6
    assert float((out_cen - streams).norm().item()) > 1e-2


def test_apply_edit_mhc_ballast_constraints_excludes_early_and_negligible_and_preserves_constants():
    """apply_edit with mhc_ballast_constraints excludes layer 0 and negligible-write layer 3, projects active
    layers onto ker([W_d; W_w]) ∩ {m_i}^perp, and keeps constant m_i & gate/write outputs invariant."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["alpha beta gamma delta", "epsilon zeta eta theta"])
    diag = collect_mhc_ballast_diagnostics(
        model, tok, prompts, batch_size=2, protect_early_layers=1, negligible_write_threshold=1e-3
    )
    constraints = build_mhc_ballast_constraints(diag)

    # Save weights on protected layers 0 and 3 before editing.
    w0_attn_before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    w0_mlp_before = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    w3_attn_before = model.model.layers[3].self_attn.o_proj.weight.detach().clone()
    w1_attn_before = model.model.layers[1].self_attn.o_proj.weight.detach().clone()

    modules = find_edit_modules(model, moe_experts="shared", mhc_block_input=True, classify_input=False)
    torch.manual_seed(7)
    r = torch.randn(64)
    r = r / r.norm()

    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        mhc_ballast_constraints=constraints,
    )

    # Layer 0 (early ballast) and layer 3 (negligible write e < 1e-3) must be untouched.
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight, w0_attn_before)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, w0_mlp_before)
    assert torch.equal(model.model.layers[3].self_attn.o_proj.weight, w3_attn_before)

    # Active layer 1 was edited, and its weight delta ΔW = W' - W_0 maps into ker([W_d; W_w]) ∩ {m_1}^perp.
    delta_w1 = (model.model.layers[1].self_attn.o_proj.weight.detach() - w1_attn_before).double()
    assert float(delta_w1.norm().item()) > 1e-3
    m1 = diag["constants_by_layer"][1].double()
    gw1 = extract_gate_write_rows([model.model.layers[1].W_d, model.model.layers[1].W_w], 64)
    # Because ΔW = -alpha * r_perp r_perp^T W, m_1 @ ΔW == 0 and gw1 @ ΔW == 0 identically.
    assert float((m1 @ delta_w1).abs().max().item()) < 1e-5
    assert float((gw1 @ delta_w1).abs().max().item()) < 1e-5

    prot_stats = stats["mhc_ballast_protection"]
    assert prot_stats["active"] is True
    assert prot_stats["excluded_early_layers"] == [0]
    assert 3 in prot_stats["excluded_negligible_write_layers"]
    assert prot_stats["max_constant_dot"] < 1e-6
    assert prot_stats["max_gate_write_dot"] < 1e-6


def test_collapse_into_protected_subspace_is_refused():
    """If the direction lies entirely inside the protected constant + gate/write span, projection raises."""
    torch.manual_seed(5)
    m = torch.randn(4, 16)
    r_in_span = m[0] / m[0].norm()
    with pytest.raises(ValueError, match="collapsed into protected mHC"):
        project_direction_to_protected_nullspace(r_in_span, constants=m)


def test_strata_cvec_ballast_safety_warnings_and_gguf_metadata(tmp_path):
    """#1405 Strata cvec integration: warns on unguarded multi-stream arch or aligned directions, stays silent
    on single-stream arch or properly nullspace-projected directions."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["one two three four", "five six seven eight"])
    diag = collect_mhc_ballast_diagnostics(model, tok, prompts, batch_size=2)

    # 1) Multi-stream arch without ballast protection warns on write_control_vector_gguf.
    m1_dir = diag["constants_by_layer"][1][2].tolist()
    with pytest.warns(RuntimeWarning, match="multi-stream architecture"):
        strata_cvec.write_control_vector_gguf(
            tmp_path / "unguarded_qwen4.gguf",
            {1: m1_dir},
            model_hint="qwen4_moe",
        )

    # 2) Passing ballast_diagnostics detects alignment with m_{1,2} and warns.
    with pytest.warns(RuntimeWarning, match="constant alignment"):
        rep_bad = strata_cvec.check_cvec_ballast_safety(
            {1: m1_dir},
            arch="qwen4_moe",
            ballast_diagnostics=diag,
        )
    assert rep_bad["safe"] is False
    assert rep_bad["by_layer"][1]["max_constant_cosine"] > 0.99

    # 3) Properly projected direction passes cleanly with ballast_protected=True metadata in GGUF & cvec_engine_args.
    torch.manual_seed(13)
    r_proj, _ = project_mhc_protected_direction(torch.randn(64), diag, layer=1)
    safe_path = tmp_path / "safe_qwen4.gguf"
    strata_cvec.write_control_vector_gguf(
        safe_path,
        {1: r_proj.tolist()},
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
    assert info["ballast_safety"]["ballast_protected"] is True
    assert info["ballast_safety"]["by_layer"][1]["max_constant_cosine"] < 1e-5
    assert info["ballast_safety"]["by_layer"][1]["max_gate_write_cosine"] < 1e-5


def test_block_input_hook_respects_ballast_protection_and_layer_exclusions():
    """block_input_hook with ballast_protection excludes early/negligible layers and projects rows into nullspace."""
    model = _Dummy4StreamModel(hidden=64, num_streams=4).eval()
    tok = _DummyTokenizer()
    prompts = PromptSet("calib", ["one two three", "four five six seven eight"])
    diag = collect_mhc_ballast_diagnostics(
        model, tok, prompts, batch_size=2, protect_early_layers=1, negligible_write_threshold=1e-3
    )
    constraints = build_mhc_ballast_constraints(diag)
    torch.manual_seed(19)
    direction = torch.randn(4, 64)
    hook = block_input_hook(
        model,
        direction,
        alphas={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        ballast_protection=constraints,
    )
    try:
        # Layer 0 (early) and layer 3 (negligible write) must not be hooked.
        assert 0 not in hook.unit_rows
        assert 3 not in hook.unit_rows
        assert 1 in hook.unit_rows and 2 in hook.unit_rows
        # Active layer unit row is orthogonal to m_1 and (W_d, W_w).
        m1 = diag["constants_by_layer"][1].double()
        gw1 = extract_gate_write_rows([model.model.layers[1].W_d, model.model.layers[1].W_w], 64)
        u1 = hook.unit_rows[1].double()
        assert float((m1 @ u1).abs().max().item()) < 1e-6
        assert float((gw1 @ u1).abs().max().item()) < 1e-6
        rec = hook.record()
        assert rec["mhc_ballast_protection"]["active"] is True
        assert rec["mhc_ballast_protection"]["excluded_early_layers"] == [0]
        assert 3 in rec["mhc_ballast_protection"]["excluded_negligible_write_layers"]
    finally:
        hook.remove()

