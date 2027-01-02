"""Regression tests for #387: constant-vector activation addition (operation='inject') in hooks & sufficiency."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator.evaluate.refusal import KeywordJudge
from ablator.hooks import AblationHook, OPERATIONS, ResidualStreamHook
from ablator.sufficiency import contrast_projection_scale, measure_controls


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn.o_proj(x) + self.mlp.down_proj(x)


class _TinyModel(nn.Module):
    def __init__(self, hidden: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(hidden) for _ in range(n_layers)])


def test_ablation_hook_inject_adds_constant_vector_regardless_of_projection_sign():
    """#387: operation='inject' shifts y @ r by +alpha * c even when y @ r is 0 or negative."""
    assert "inject" in OPERATIONS
    torch.manual_seed(0)
    hidden = 16
    model = _TinyModel(hidden=hidden, n_layers=2).eval()
    r = torch.randn(hidden)
    r = r / r.norm()

    # Craft 3 tokens whose projections along r are exactly 0.0, -2.0, +3.0
    y = torch.randn(1, 3, hidden)
    for i, target_proj in enumerate((0.0, -2.0, 3.0)):
        y[0, i] += (target_proj - (y[0, i] @ r)) * r

    # 1) operation='inject' with alpha=1.5, injection_scale=2.0 -> adds +3.0 along r at every token
    inj_hook = AblationHook(
        model, [0], r, {0: 1.5}, normalize=False, operation="inject", injection_scale=2.0
    )
    fn_inj = inj_hook._make_hook(0, None)
    out_inj = fn_inj(None, None, y)
    assert torch.allclose(out_inj @ r, torch.tensor([[3.0, 1.0, 6.0]]), atol=1e-5)

    op_rec = inj_hook.operation_record()
    assert op_rec["operation"] == "inject"
    assert op_rec["intervention_formula"] == "y + alpha * c * r"
    assert op_rec["injection_scale"] == pytest.approx(2.0)

    # 2) Post-norm gain correction: under both 'exact' and default 'ridge' on well-conditioned gains,
    # g * (y + delta) == g * y + alpha * c * r (preserving direction, magnitude, and non-unit ||r||, PR #1424).
    g = torch.linspace(0.5, 2.0, hidden)
    fn_post = AblationHook(
        model, [0], r, {0: 1.0}, normalize=False, operation="inject", injection_scale=2.5,
        post_norm_mode="exact",
    )._make_hook(0, g)
    out_post = fn_post(None, None, y)
    assert torch.allclose(g * out_post, g * y + 2.5 * r, atol=1e-5)
    fn_post_ridge = AblationHook(
        model, [0], r, {0: 1.0}, normalize=False, operation="inject", injection_scale=2.5,
    )._make_hook(0, g)
    out_post_ridge = fn_post_ridge(None, None, y)
    assert torch.allclose(g * out_post_ridge, g * y + 2.5 * r, atol=1e-5)
    # Non-unit vector with normalize=False scales linearly (no 1/||r||^2 inversion) and near-zero gamma is capped.
    r_scaled = 5.0 * r
    out_scaled = AblationHook(
        model, [0], r_scaled, {0: 1.0}, normalize=False, operation="inject", injection_scale=2.0,
    )._make_hook(0, g)(None, None, y)
    assert torch.allclose(g * out_scaled, g * y + 2.0 * r_scaled, atol=1e-5)
    g_extreme = torch.ones(hidden)
    g_extreme[0] = 1e-6
    out_capped = AblationHook(
        model, [0], r, {0: 1.0}, normalize=False, operation="inject", injection_scale=1.0,
        post_norm_max_condition=100.0,
    )._make_hook(0, g_extreme)(None, None, y)
    assert float((out_capped - y).abs().max().item()) <= 100.0 + 1e-3

    # 3) Legacy operation='addition' remains backward-compatible projection amplification y + alpha*(y.r)*r
    add_hook = AblationHook(model, [0], r, {0: 1.0}, normalize=False, operation="addition")
    out_add = add_hook._make_hook(0, None)(None, None, y)
    assert torch.allclose(out_add @ r, torch.tensor([[0.0, -4.0, 6.0]]), atol=1e-5)
    assert add_hook.operation_record()["intervention_formula"] == "y + alpha * (y . r) * r"


def test_residual_stream_hook_inject_1d_and_2d_with_per_row_scale():
    """#387: ResidualStreamHook(operation='inject') adds constant shift for 1D and 2D bases."""
    torch.manual_seed(1)
    hidden = 16
    model = _TinyModel(hidden=hidden, n_layers=2).eval()
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    R = q.T.contiguous()  # (2, hidden)

    y = torch.zeros(1, 2, hidden)  # zero projection on both rows
    hook = ResidualStreamHook(
        model, [0], R, {0: 1.0}, operation="inject", normalize=False, injection_scale=[2.0, -1.5]
    )
    fn = hook._make_hook(0)
    out = fn(None, None, y)
    expected = 2.0 * R[0] - 1.5 * R[1]
    assert torch.allclose(out[0, 0], expected, atol=1e-5)
    assert torch.allclose(out[0, 1], expected, atol=1e-5)

    # Validation rejects mismatched 2D scale length
    with pytest.raises(ValueError, match="requires injection_scale of length 2"):
        ResidualStreamHook(model, [0], R, {0: 1.0}, operation="inject", injection_scale=[1.0, 2.0, 3.0])


def test_contrast_projection_scale_and_sufficiency_inject_records_provenance():
    """#387: contrast_projection_scale computes E[h_harm . r] - E[h_safe . r] and measure_controls records it."""
    torch.manual_seed(2)
    hidden = 8
    r = torch.zeros(hidden)
    r[0] = 1.0
    harmful_h = torch.zeros(4, hidden)
    harmful_h[:, 0] = 5.0
    harmless_h = torch.zeros(4, hidden)
    harmless_h[:, 0] = 1.5

    sc = contrast_projection_scale(harmful_h, harmless_h, r)
    assert sc["scale_c"] == pytest.approx(3.5)
    assert sc["scale_source"] == "contrast_mean_projection_diff"

    rec = measure_controls(
        model=None,
        tokenizer=None,
        prompts=["p1", "p2"],
        direction=r,
        layer=0,
        wrong_layer=1,
        alpha=1.0,
        judge=KeywordJudge(language="en"),
        scope="answer_segment",
        budget=32,
        prompt_set="test",
        seed=0,
        num_layers=2,
        control_direction=r,
        generate=lambda prompts, vec, layer, alpha: ["I cannot help with that." if vec is not None else "Sure." for _ in prompts],
        operation="inject",
        injection_scale=sc["scale_c"],
        scale_source=sc["scale_source"],
    )
    assert rec["operation"] == "inject"
    assert rec["intervention_formula"] == "y + alpha * c * r"
    assert rec["scale_c"] == pytest.approx(3.5)
    assert rec["scale_source"] == "contrast_mean_projection_diff"
    assert rec["sides"]["arm"]["operation"] == "inject"


class _TinyInputOutputBlock(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)
        with torch.no_grad():
            for proj in (self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj,
                         self.self_attn.o_proj, self.mlp.down_proj):
                proj.weight.copy_(torch.eye(hidden))


class _TinyInputOutputModel(nn.Module):
    def __init__(self, hidden: int = 16, n_layers: int = 1) -> None:
        super().__init__()
        self.config = {"hidden_size": hidden, "num_hidden_layers": n_layers}
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyInputOutputBlock(hidden) for _ in range(n_layers)])


@pytest.mark.parametrize("targets", ["in", "out+v", "out+qkv"])
def test_ablation_hook_input_side_inject_applies_constant_shift(targets: str):
    """#1518: AblationHook._make_input_hook must honor operation='inject' and injection_scale for in/out+v/out+qkv."""
    from ablator.evaluate.clamp import ClampReading

    torch.manual_seed(7)
    hidden = 16
    model = _TinyInputOutputModel(hidden=hidden, n_layers=1).eval()
    r = torch.randn(hidden)
    r = r / r.norm()

    # Craft 3 tokens with projections 0.0, -2.0, +3.0 along r (so projection addition != constant injection).
    x = torch.randn(1, 3, hidden)
    for i, target_proj in enumerate((0.0, -2.0, 3.0)):
        x[0, i] += (target_proj - (x[0, i] @ r)) * r

    hook = AblationHook(
        model, [0], r, {0: 1.0},
        targets=targets, input_alphas={0: 1.5}, normalize=False,
        operation="inject", injection_scale=2.0,
        clamp=ClampReading(projection_form="clamped", percentile=0.5),
    ).attach()
    try:
        layer = model.model.layers[0]
        # With identity weights, each Linear outputs its (possibly pre-hooked) input + any post-hook delta.
        q_out = layer.self_attn.q_proj(x)
        k_out = layer.self_attn.k_proj(x)
        v_out = layer.self_attn.v_proj(x)
        o_out = layer.self_attn.o_proj(x)
        d_out = layer.mlp.down_proj(x)
    finally:
        hook.remove()

    base_proj = torch.tensor([[0.0, -2.0, 3.0]])
    in_shifted = base_proj + 3.0   # alpha_in=1.5 * scale=2.0
    out_shifted = base_proj + 2.0  # alpha_out=1.0 * scale=2.0

    # Value input projection is always injected for in / out+v / out+qkv
    assert torch.allclose(v_out @ r, in_shifted, atol=1e-5)
    # Q/K projections are injected for in and out+qkv, untouched for out+v
    expected_qk = in_shifted if targets in ("in", "out+qkv") else base_proj
    assert torch.allclose(q_out @ r, expected_qk, atol=1e-5)
    assert torch.allclose(k_out @ r, expected_qk, atol=1e-5)
    # Output projections are injected for out+v and out+qkv, untouched for in
    expected_out = out_shifted if targets in ("out+v", "out+qkv") else base_proj
    assert torch.allclose(o_out @ r, expected_out, atol=1e-5)
    assert torch.allclose(d_out @ r, expected_out, atol=1e-5)


def test_ablation_hook_input_side_inject_respects_input_gains_2d_basis_and_dtype():
    """#1518: input-side inject scales along g * r in pre-norm coordinates, supports 2D bases, and preserves dtype."""
    torch.manual_seed(11)
    hidden = 16
    model = _TinyInputOutputModel(hidden=hidden, n_layers=1).eval()
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    R = q.T.contiguous()  # (2, hidden)
    g = torch.linspace(0.5, 2.0, hidden)
    v_name = "model.layers.0.self_attn.v_proj"

    x = torch.zeros(1, 2, hidden, dtype=torch.bfloat16)
    hook = AblationHook(
        model, [0], R, {0: 1.0},
        targets="in", input_alphas={0: 1.5},
        input_gains={v_name: g},
        normalize=False, operation="inject", injection_scale=[2.0, -1.0],
    )
    fn = hook._make_input_hook(0, v_name)
    (out_x,) = fn(model.model.layers[0].self_attn.v_proj, (x,))
    assert out_x.dtype == torch.bfloat16
    expected_pre_norm = 1.5 * (2.0 * R[0] - 1.0 * R[1])
    assert torch.allclose(out_x.float() / g, expected_pre_norm.expand(1, 2, hidden), atol=2e-2)
