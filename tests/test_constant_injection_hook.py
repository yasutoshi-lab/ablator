"""Regression tests for #387: constant-vector activation addition (operation='inject') in hooks & sufficiency."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator.evaluate.clamp import ClampReading
from ablator.evaluate.refusal import KeywordJudge
from ablator.hooks import (
    AblationHook,
    OPERATIONS,
    ResidualStreamHook,
    _constant_injection_delta,
    _gated_constant_injection_delta,
)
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


@pytest.mark.parametrize("basis_kind", ["1d", "2d_single_row", "2d_multi_row"])
def test_ablation_hook_input_side_inject_respects_clamp_observation_level_and_firing_gate(basis_kind: str):
    """#1518: input-side inject honors clamp observation (alpha=0), clamped level gating, and firing/mask gates."""
    seed_offset = {"1d": 1, "2d_single_row": 2, "2d_multi_row": 3}[basis_kind]
    torch.manual_seed(19 + seed_offset)
    hidden = 16
    model = _TinyInputOutputModel(hidden=hidden, n_layers=1).eval()
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    is_single_row = basis_kind in ("1d", "2d_single_row")
    if basis_kind == "1d":
        direction = q[:, 0].contiguous()
        scale = 2.0
        scale_variants = [None, torch.tensor(2.0), torch.tensor([2.0])]
        expected_shift = 1.5 * 2.0 * direction
        ones_gate = torch.ones((2, 3), dtype=torch.float32)
    elif basis_kind == "2d_single_row":
        direction = q[:, :1].T.contiguous()  # (1, hidden)
        scale = [2.0]
        scale_variants = [None, torch.tensor(2.0), torch.tensor([2.0])]
        expected_shift = 1.5 * 2.0 * direction[0]
        ones_gate = torch.ones((2, 3, 1), dtype=torch.float32)
    else:
        direction = q.T.contiguous()  # (2, hidden)
        scale = [2.0, -1.5]
        scale_variants = [None, torch.tensor(2.0), torch.tensor([2.0, -1.5])]
        expected_shift = 1.5 * (2.0 * direction[0] - 1.5 * direction[1])
        ones_gate = torch.ones((2, 3, 2), dtype=torch.float32)

    def _with_projs(shape_prefix: tuple[int, ...], targets_list: list) -> torch.Tensor:
        t = torch.randn(*shape_prefix, hidden)
        flat_t = t.reshape(-1, hidden)
        for idx, val in enumerate(targets_list):
            if basis_kind == "1d":
                flat_t[idx] += (float(val) - float(flat_t[idx] @ direction)) * direction
            elif basis_kind == "2d_single_row":
                flat_t[idx] += (float(val) - float(flat_t[idx] @ direction[0])) * direction[0]
            else:
                for row_i, v in enumerate(val):
                    flat_t[idx] += (float(v) - float(flat_t[idx] @ direction[row_i])) * direction[row_i]
        return t

    def _spy_mask(clamp_obj: ClampReading) -> list[tuple[int, ...]]:
        seen: list[tuple[int, ...]] = []
        orig_mask = clamp_obj.mask

        def _wrapped(sizes: torch.Tensor, is_prefill: bool | None, module_key: str = "hook") -> torch.Tensor:
            seen.append(tuple(sizes.shape))
            return orig_mask(sizes, is_prefill, module_key=module_key)

        clamp_obj.mask = _wrapped  # type: ignore[method-assign]
        return seen

    # 0) All-ones gate matches _constant_injection_delta identically for 1D, 2D single-row, and 2D multi-row bases.
    for sc in scale_variants:
        base_delta = _constant_injection_delta(direction, 1.5, sc)
        gated_delta = _gated_constant_injection_delta(direction, 1.5, sc, ones_gate)
        assert gated_delta.shape == (2, 3, hidden)
        assert torch.allclose(gated_delta, base_delta.expand(2, 3, hidden), atol=1e-6)

    v_name = "model.layers.0.self_attn.v_proj"
    v_mod = model.model.layers[0].self_attn.v_proj

    # 1) Observation pass (alpha=0.0, observe=True, measuring=True): records components & leaves x untouched.
    obs_clamp = ClampReading(projection_form="clamped", percentile=0.5)
    obs_clamp.observe = True
    obs_clamp.measuring = True
    obs_mask_shapes = _spy_mask(obs_clamp)
    obs_hook = AblationHook(
        model, [0], direction, {0: 0.0},
        targets="in", input_alphas={0: 0.0}, normalize=False,
        operation="inject", injection_scale=scale, clamp=obs_clamp,
    )
    obs_targets = [-1.0, 0.5, 2.5] if is_single_row else [(-1.0, 0.5), (2.5, -0.5), (1.5, 3.0)]
    x_obs = _with_projs((1, 3), obs_targets)
    (out_obs,) = obs_hook._make_input_hook(0, v_name)(v_mod, (x_obs,))
    assert torch.equal(out_obs, x_obs)
    assert obs_mask_shapes == [(1, 3)]
    expected_obs = [-1.0, 0.5, 2.5] if is_single_row else [-1.0, 0.5, 2.5, -0.5, 1.5, 3.0]
    assert v_name in obs_clamp.components
    assert obs_clamp.components[v_name] == pytest.approx(expected_obs, abs=1e-5)

    # 2) Clamped projection_form: uncalibrated clamp raises; calibrated clamp injects ONLY above level.
    uncal_hook = AblationHook(
        model, [0], direction, {0: 1.0},
        targets="in", input_alphas={0: 1.5}, normalize=False,
        operation="inject", injection_scale=scale,
        clamp=ClampReading(projection_form="clamped", percentile=0.5),
    )
    with pytest.raises(ValueError, match="no level to read from"):
        uncal_hook._make_input_hook(0, v_name)(v_mod, (x_obs,))

    lvl_clamp = ClampReading(projection_form="clamped", reference={0: 1.0})
    lvl_mask_shapes = _spy_mask(lvl_clamp)
    lvl_hook = AblationHook(
        model, [0], direction, {0: 1.0},
        targets="in", input_alphas={0: 1.5}, normalize=False,
        operation="inject", injection_scale=scale, clamp=lvl_clamp,
    )
    if is_single_row:
        x_lvl = _with_projs((1, 3), [-2.0, 0.5, 3.0])
        (out_lvl,) = lvl_hook._make_input_hook(0, v_name)(v_mod, (x_lvl,))
        assert torch.allclose(out_lvl[0, 0], x_lvl[0, 0], atol=1e-5)  # under level
        assert torch.allclose(out_lvl[0, 1], x_lvl[0, 1], atol=1e-5)  # under level
        assert torch.allclose(out_lvl[0, 2], x_lvl[0, 2] + expected_shift, atol=1e-5)
        assert lvl_clamp.rows_under_level == 2
    else:
        x_lvl = _with_projs((1, 3), [(0.0, 0.5), (2.0, 0.5), (2.0, 3.0)])
        (out_lvl,) = lvl_hook._make_input_hook(0, v_name)(v_mod, (x_lvl,))
        assert torch.allclose(out_lvl[0, 0], x_lvl[0, 0], atol=1e-5)  # both rows under level
        assert torch.allclose(out_lvl[0, 1], x_lvl[0, 1] + 1.5 * 2.0 * direction[0], atol=1e-5)  # row 0 only
        assert torch.allclose(out_lvl[0, 2], x_lvl[0, 2] + expected_shift, atol=1e-5)  # both rows above level
        assert lvl_clamp.rows_under_level == 3
    assert lvl_mask_shapes == [(1, 3)]

    # 2b) Clamped inject reads components in pre-norm/reference coordinates (z / g - ref) and writes via g * r.
    g_in = torch.linspace(0.5, 2.0, hidden)
    ref_pt = (
        1.0 * direction
        if basis_kind == "1d"
        else (1.0 * direction[0] if basis_kind == "2d_single_row" else 1.0 * direction[0] + 1.0 * direction[1])
    )
    gain_clamp = ClampReading(projection_form="clamped", reference={0: 1.0})
    gain_hook = AblationHook(
        model, [0], direction, {0: 1.0},
        targets="in", input_alphas={0: 1.5}, input_gains={v_name: g_in},
        reference_point=ref_pt, normalize=False,
        operation="inject", injection_scale=scale, clamp=gain_clamp,
    )
    # Pre-norm (x/g - ref) projections: token 0 is 0.5 (< 1.0, blocked), token 1 is 2.5 (> 1.0, injected).
    raw_pre = _with_projs((1, 2), [0.5, 2.5] if is_single_row else [(0.5, 0.5), (2.5, 2.5)])
    x_gain = (raw_pre + ref_pt) * g_in
    (out_gain,) = gain_hook._make_input_hook(0, v_name)(v_mod, (x_gain,))
    assert torch.allclose(out_gain[0, 0], x_gain[0, 0], atol=1e-5)
    assert torch.allclose(out_gain[0, 1], x_gain[0, 1] + expected_shift * g_in, atol=1e-5)

    # 3) Firing gate (fire_above + prefill + valid_positions masking): closed/masked untouched; open injected.
    fire_clamp = ClampReading(projection_form="full", fire_above=2.0)
    fire_clamp.open_batch(2)
    fire_mask_shapes = _spy_mask(fire_clamp)
    fire_hook = AblationHook(
        model, [0], direction, {0: 1.0},
        targets="in", input_alphas={0: 1.5}, normalize=False,
        operation="inject", injection_scale=scale, clamp=fire_clamp,
    )
    fire_fn = fire_hook._make_input_hook(0, v_name)

    # Prefill (T=2 > 1) with large components: must never inject or open gate.
    prefill_vals = [5.0, 5.0, 5.0, 5.0] if is_single_row else [(5.0, 5.0)] * 4
    x_prefill = _with_projs((2, 2), prefill_vals)
    (out_prefill,) = fire_fn(v_mod, (x_prefill,))
    assert torch.allclose(out_prefill, x_prefill, atol=1e-5)

    # Decode step 1: below fire_above -> gate stays closed, no injection.
    dec1_vals = [0.5, 0.5] if is_single_row else [(0.5, 0.5), (0.5, 0.5)]
    x_dec1 = _with_projs((2, 1), dec1_vals)
    (out_dec1,) = fire_fn(v_mod, (x_dec1,))
    assert torch.allclose(out_dec1, x_dec1, atol=1e-5)

    # Decode step 2: both items exceed fire_above, but item 1 is masked out via valid_positions.
    fire_clamp.valid_positions = torch.tensor([[True], [False]])
    dec2_vals = [3.0, 3.0] if is_single_row else [(0.0, 3.0), (3.0, 0.0)]
    x_dec2 = _with_projs((2, 1), dec2_vals)
    (out_dec2,) = fire_fn(v_mod, (x_dec2,))
    assert torch.allclose(out_dec2[0, 0], x_dec2[0, 0] + expected_shift, atol=1e-5)
    assert torch.allclose(out_dec2[1, 0], x_dec2[1, 0], atol=1e-5)

    # Decode step 3: item 0 remains open even on small component; item 1 remains closed.
    fire_clamp.valid_positions = torch.tensor([[True], [True]])
    dec3_vals = [0.1, 0.1] if is_single_row else [(0.1, 0.1), (0.1, 0.1)]
    x_dec3 = _with_projs((2, 1), dec3_vals)
    (out_dec3,) = fire_fn(v_mod, (x_dec3,))
    assert torch.allclose(out_dec3[0, 0], x_dec3[0, 0] + expected_shift, atol=1e-5)
    assert torch.allclose(out_dec3[1, 0], x_dec3[1, 0], atol=1e-5)
    assert fire_mask_shapes == [(2, 2), (2, 1), (2, 1), (2, 1)]

    # 3b) Combined projection_form="clamped" + fire_above + 2D valid_positions mask: clamp.mask must receive
    # 2D (B, T) sizes even for a 2D single-row basis (1, H), and gating must match the 1D basis identically.
    combo_clamp = ClampReading(projection_form="clamped", reference={0: 1.0}, fire_above=2.0)
    combo_clamp.open_batch(2)
    combo_mask_shapes = _spy_mask(combo_clamp)
    combo_hook = AblationHook(
        model, [0], direction, {0: 1.0},
        targets="in", input_alphas={0: 1.5}, normalize=False,
        operation="inject", injection_scale=scale, clamp=combo_clamp,
    )
    combo_fn = combo_hook._make_input_hook(0, v_name)

    combo_clamp.valid_positions = torch.ones((2, 2), dtype=torch.bool)
    (c_pre,) = combo_fn(v_mod, (x_prefill,))
    assert torch.allclose(c_pre, x_prefill, atol=1e-5)

    # Decode 1: both exceed fire_above & level, but item 1 is masked out via 2D valid_positions.
    combo_clamp.valid_positions = torch.tensor([[True], [False]])
    c_dec1_vals = [3.0, 3.0] if is_single_row else [(3.0, 3.0), (3.0, 3.0)]
    x_c1 = _with_projs((2, 1), c_dec1_vals)
    (c_out1,) = combo_fn(v_mod, (x_c1,))
    assert torch.allclose(c_out1[0, 0], x_c1[0, 0] + expected_shift, atol=1e-5)
    assert torch.allclose(c_out1[1, 0], x_c1[1, 0], atol=1e-5)

    # Decode 2: item 0 is open, but projection (0.5) is below clamped level (1.0) -> blocked.
    combo_clamp.valid_positions = torch.tensor([[True], [True]])
    c_dec2_vals = [0.5, 0.5] if is_single_row else [(0.5, 0.5), (0.5, 0.5)]
    x_c2 = _with_projs((2, 1), c_dec2_vals)
    (c_out2,) = combo_fn(v_mod, (x_c2,))
    assert torch.allclose(c_out2, x_c2, atol=1e-5)

    # Decode 3: projection (1.5) is above level (1.0) and below fire_above (2.0) -> open item 0 injects; item 1 stays closed.
    c_dec3_vals = [1.5, 1.5] if is_single_row else [(1.5, 1.5), (1.5, 1.5)]
    x_c3 = _with_projs((2, 1), c_dec3_vals)
    (c_out3,) = combo_fn(v_mod, (x_c3,))
    assert torch.allclose(c_out3[0, 0], x_c3[0, 0] + expected_shift, atol=1e-5)
    assert torch.allclose(c_out3[1, 0], x_c3[1, 0], atol=1e-5)
    assert combo_mask_shapes == [(2, 2), (2, 1), (2, 1), (2, 1)]

    if basis_kind == "2d_single_row":
        # Direct equivalence check against 1D direction across input inject, input removal, output removal,
        # and residual removal with clamped + fire_above + 2D valid_positions.
        dir_1d = direction[0]
        seq_steps = [
            (torch.ones((2, 2), dtype=torch.bool), x_prefill),
            (torch.tensor([[True], [False]]), x_c1),
            (torch.tensor([[True], [True]]), x_c2),
            (torch.tensor([[True], [True]]), x_c3),
        ]
        # Input inject: compare already-computed 2D single-row outputs directly to a 1D hook on identical inputs.
        ref_clamp = ClampReading(projection_form="clamped", reference={0: 1.0}, fire_above=2.0)
        ref_clamp.open_batch(2)
        ref_fn = AblationHook(
            model, [0], dir_1d, {0: 1.0},
            targets="in", input_alphas={0: 1.5}, normalize=False,
            operation="inject", injection_scale=2.0, clamp=ref_clamp,
        )._make_input_hook(0, v_name)
        for (vp, x_step), got_2d in zip(seq_steps, (c_pre, c_out1, c_out2, c_out3)):
            ref_clamp.valid_positions = vp
            (got_1d,) = ref_fn(v_mod, (x_step,))
            assert torch.allclose(got_2d, got_1d, atol=1e-6)
        assert combo_clamp.rows_under_level == ref_clamp.rows_under_level
        assert combo_clamp.state == ref_clamp.state

        # Removal paths (input-side, output-side, residual): 2D single-row basis reduces to 2D (B, T) and matches 1D.
        for path_kind in ("input_removal", "output_removal", "residual_removal"):
            c_2d = ClampReading(projection_form="clamped", reference={0: 1.0}, fire_above=2.0)
            c_1d = ClampReading(projection_form="clamped", reference={0: 1.0}, fire_above=2.0)
            c_2d.open_batch(2)
            c_1d.open_batch(2)
            shapes_2d = _spy_mask(c_2d)
            if path_kind == "input_removal":
                fn_2d = AblationHook(
                    model, [0], direction, {0: 1.0}, targets="in", input_alphas={0: 1.0},
                    normalize=False, operation="removal", clamp=c_2d,
                )._make_input_hook(0, v_name)
                fn_1d = AblationHook(
                    model, [0], dir_1d, {0: 1.0}, targets="in", input_alphas={0: 1.0},
                    normalize=False, operation="removal", clamp=c_1d,
                )._make_input_hook(0, v_name)
            elif path_kind == "output_removal":
                o_name = "model.layers.0.self_attn.o_proj"
                fn_2d = AblationHook(
                    model, [0], direction, {0: 1.0}, normalize=False, operation="removal", clamp=c_2d,
                )._make_hook(0, None, o_name)
                fn_1d = AblationHook(
                    model, [0], dir_1d, {0: 1.0}, normalize=False, operation="removal", clamp=c_1d,
                )._make_hook(0, None, o_name)
            else:
                fn_2d = ResidualStreamHook(
                    model, [0], direction, {0: 1.0}, normalize=False, operation="removal", clamp=c_2d,
                )._make_hook(0)
                fn_1d = ResidualStreamHook(
                    model, [0], dir_1d, {0: 1.0}, normalize=False, operation="removal", clamp=c_1d,
                )._make_hook(0)

            for vp, x_step in seq_steps:
                c_2d.valid_positions = vp
                c_1d.valid_positions = vp
                if path_kind == "input_removal":
                    (out_2d,) = fn_2d(v_mod, (x_step,))
                    (out_1d,) = fn_1d(v_mod, (x_step,))
                else:
                    out_2d = fn_2d(None, None, x_step)
                    out_1d = fn_1d(None, None, x_step)
                assert torch.allclose(out_2d, out_1d, atol=1e-6)
            assert shapes_2d == [(2, 2), (2, 1), (2, 1), (2, 1)]
            assert c_2d.state == c_1d.state


@pytest.mark.parametrize("operation", ["inject", "removal"])
def test_ablation_hook_input_side_flattened_inputs_restore_batch_and_position_axes(operation: str):
    """#1518: flattened (B*T, H) inputs restore (B, T, H) before clamp observation/gating on the input side."""
    torch.manual_seed(29)
    hidden = 16
    batch_size, seq_len = 2, 3
    model = _TinyInputOutputModel(hidden=hidden, n_layers=1).eval()
    r = torch.randn(hidden)
    r = r / r.norm()
    alpha_in = 1.5
    scale = 2.0
    level = 1.0
    expected_inject_shift = alpha_in * scale * r
    v_name = "model.layers.0.self_attn.v_proj"
    v_mod = model.model.layers[0].self_attn.v_proj

    def _make_batch(projs: list[list[float]]) -> torch.Tensor:
        t = torch.randn(len(projs), len(projs[0]), hidden)
        for bi, row in enumerate(projs):
            for ti, val in enumerate(row):
                t[bi, ti] += (val - float(t[bi, ti] @ r)) * r
        return t

    # (B=2, T=3) batch with padding at (0, 0) and (1, 2) whose projections (5.0, 4.0) exceed both level and fire_above.
    valid_2d = torch.tensor([[False, True, True], [True, True, False]])
    x_3d = _make_batch([[5.0, 0.5, 2.5], [3.0, 0.2, 4.0]])
    x_flat = x_3d.reshape(batch_size * seq_len, hidden)
    inj_scale = scale if operation == "inject" else None

    # 1) Flattened (B*T, H) with projection_form="clamped" + oracle_gate=True + observe=True:
    #    2D valid_positions masks padding out of both clamp.components and output shifts, while active
    #    unmasked tokens above level receive the exact expected shift reshaped back to (B*T, H).
    clamp_flat = ClampReading(projection_form="clamped", reference={0: level}, oracle_gate=True)
    clamp_flat.observe = True
    clamp_flat.open_batch(batch_size)
    clamp_flat.valid_positions = valid_2d
    fn_flat = AblationHook(
        model, [0], r, {0: 1.0},
        targets="in", input_alphas={0: alpha_in}, normalize=False,
        operation=operation, injection_scale=inj_scale, clamp=clamp_flat,
    )._make_input_hook(0, v_name)
    (out_flat,) = fn_flat(v_mod, (x_flat,))

    assert out_flat.shape == (batch_size * seq_len, hidden)
    assert clamp_flat.observations_not_masked == 0
    assert clamp_flat.components[v_name] == pytest.approx([0.5, 2.5, 3.0, 0.2], abs=1e-5)
    assert sorted(clamp_flat.state) == [0, 1]

    out_view = out_flat.reshape(batch_size, seq_len, hidden)
    # Padding positions ((0, 0)=5.0 and (1, 2)=4.0) are excluded from components and left unchanged.
    assert torch.allclose(out_view[0, 0], x_3d[0, 0], atol=1e-5)
    assert torch.allclose(out_view[1, 2], x_3d[1, 2], atol=1e-5)
    # Active positions below clamped level ((0, 1)=0.5, (1, 1)=0.2) are left unchanged.
    assert torch.allclose(out_view[0, 1], x_3d[0, 1], atol=1e-5)
    assert torch.allclose(out_view[1, 1], x_3d[1, 1], atol=1e-5)
    # Active unmasked positions above threshold ((0, 2)=2.5, (1, 0)=3.0) receive exact expected shift.
    if operation == "inject":
        assert torch.allclose(out_view[0, 2], x_3d[0, 2] + expected_inject_shift, atol=1e-5)
        assert torch.allclose(out_view[1, 0], x_3d[1, 0] + expected_inject_shift, atol=1e-5)
    else:
        assert torch.allclose(out_view[0, 2], x_3d[0, 2] - alpha_in * (2.5 - level) * r, atol=1e-5)
        assert torch.allclose(out_view[1, 0], x_3d[1, 0] - alpha_in * (3.0 - level) * r, atol=1e-5)

    # Exact equivalence against unflattened 3D (B, T, H) input.
    clamp_3d = ClampReading(projection_form="clamped", reference={0: level}, oracle_gate=True)
    clamp_3d.observe = True
    clamp_3d.open_batch(batch_size)
    clamp_3d.valid_positions = valid_2d
    fn_3d = AblationHook(
        model, [0], r, {0: 1.0},
        targets="in", input_alphas={0: alpha_in}, normalize=False,
        operation=operation, injection_scale=inj_scale, clamp=clamp_3d,
    )._make_input_hook(0, v_name)
    (out_3d,) = fn_3d(v_mod, (x_3d,))
    assert torch.allclose(out_flat, out_3d.reshape(batch_size * seq_len, hidden), atol=1e-6)
    assert clamp_flat.state == clamp_3d.state

    # 2) Flattened prefill (B*T, H) + decode (B, H) with fire_above + projection_form="clamped":
    #    prefill aligns 2D valid_positions & per-item state across B items (not B*T), excludes padding from
    #    clamp.components with observations_not_masked == 0, and leaves prefill untouched; subsequent decode
    #    steps fire per item, leaving masked item 1 unchanged and shifting active item 0 above threshold.
    fire_flat = ClampReading(projection_form="clamped", reference={0: level}, fire_above=2.0)
    fire_flat.observe = True
    fire_flat.open_batch(batch_size)
    fire_flat.valid_positions = valid_2d
    fire_fn_flat = AblationHook(
        model, [0], r, {0: 1.0},
        targets="in", input_alphas={0: alpha_in}, normalize=False,
        operation=operation, injection_scale=inj_scale, clamp=fire_flat,
    )._make_input_hook(0, v_name)
    (pre_out_flat,) = fire_fn_flat(v_mod, (x_flat,))
    assert pre_out_flat.shape == (batch_size * seq_len, hidden)
    assert fire_flat.observations_not_masked == 0
    assert fire_flat.components[v_name] == pytest.approx([0.5, 2.5, 3.0, 0.2], abs=1e-5)
    assert sorted(fire_flat.state) == [0, 1]
    assert fire_flat.state[0]["prompt_rows"] == seq_len and fire_flat.state[1]["prompt_rows"] == seq_len
    assert torch.allclose(pre_out_flat, x_flat, atol=1e-5)

    # Decode step 1 (T=1, flattened (B, H)): both exceed fire_above=2.0, item 1 masked out via valid_positions.
    fire_flat.observe = False
    fire_flat.valid_positions = torch.tensor([[True], [False]])
    x_dec1_3d = _make_batch([[3.0], [3.0]])
    x_dec1_flat = x_dec1_3d.reshape(batch_size, hidden)
    (dec1_out_flat,) = fire_fn_flat(v_mod, (x_dec1_flat,))
    assert dec1_out_flat.shape == (batch_size, hidden)
    assert fire_flat.state[0]["fired"] is True and fire_flat.state[1]["fired"] is False
    assert torch.allclose(dec1_out_flat[1], x_dec1_flat[1], atol=1e-5)
    if operation == "inject":
        assert torch.allclose(dec1_out_flat[0], x_dec1_flat[0] + expected_inject_shift, atol=1e-5)
    else:
        assert torch.allclose(dec1_out_flat[0], x_dec1_flat[0] - alpha_in * (3.0 - level) * r, atol=1e-5)

    # Decode step 2 (T=1, flattened (B, H)): projection 1.5 (> level=1.0, < fire_above=2.0) shifts only fired item 0.
    fire_flat.valid_positions = torch.tensor([[True], [True]])
    x_dec2_3d = _make_batch([[1.5], [1.5]])
    x_dec2_flat = x_dec2_3d.reshape(batch_size, hidden)
    (dec2_out_flat,) = fire_fn_flat(v_mod, (x_dec2_flat,))
    assert dec2_out_flat.shape == (batch_size, hidden)
    assert torch.allclose(dec2_out_flat[1], x_dec2_flat[1], atol=1e-5)
    if operation == "inject":
        assert torch.allclose(dec2_out_flat[0], x_dec2_flat[0] + expected_inject_shift, atol=1e-5)
    else:
        assert torch.allclose(dec2_out_flat[0], x_dec2_flat[0] - alpha_in * (1.5 - level) * r, atol=1e-5)

    # Compare the full flattened fire_above sequence directly against unflattened 3D inputs.
    fire_3d = ClampReading(projection_form="clamped", reference={0: level}, fire_above=2.0)
    fire_3d.observe = True
    fire_3d.open_batch(batch_size)
    fire_3d.valid_positions = valid_2d
    fire_fn_3d = AblationHook(
        model, [0], r, {0: 1.0},
        targets="in", input_alphas={0: alpha_in}, normalize=False,
        operation=operation, injection_scale=inj_scale, clamp=fire_3d,
    )._make_input_hook(0, v_name)
    (pre_out_3d,) = fire_fn_3d(v_mod, (x_3d,))
    fire_3d.observe = False
    fire_3d.valid_positions = torch.tensor([[True], [False]])
    (dec1_out_3d,) = fire_fn_3d(v_mod, (x_dec1_3d,))
    fire_3d.valid_positions = torch.tensor([[True], [True]])
    (dec2_out_3d,) = fire_fn_3d(v_mod, (x_dec2_3d,))
    assert torch.allclose(pre_out_flat, pre_out_3d.reshape(batch_size * seq_len, hidden), atol=1e-6)
    assert torch.allclose(dec1_out_flat, dec1_out_3d.reshape(batch_size, hidden), atol=1e-6)
    assert torch.allclose(dec2_out_flat, dec2_out_3d.reshape(batch_size, hidden), atol=1e-6)
    assert fire_flat.state == fire_3d.state

    # 3) 2D multi-row basis on flattened (B*T, H) also restores (B, T, H) and reshapes delta back identically.
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    R2 = q.T.contiguous()
    clamp_2d_flat = ClampReading(projection_form="clamped", reference={0: level}, oracle_gate=True)
    clamp_2d_3d = ClampReading(projection_form="clamped", reference={0: level}, oracle_gate=True)
    for cl in (clamp_2d_flat, clamp_2d_3d):
        cl.observe = True
        cl.open_batch(batch_size)
        cl.valid_positions = valid_2d
    scale_2d = [2.0, -1.5] if operation == "inject" else None
    (out_2d_flat,) = AblationHook(
        model, [0], R2, {0: 1.0}, targets="in", input_alphas={0: alpha_in}, normalize=False,
        operation=operation, injection_scale=scale_2d, clamp=clamp_2d_flat,
    )._make_input_hook(0, v_name)(v_mod, (x_flat,))
    (out_2d_3d,) = AblationHook(
        model, [0], R2, {0: 1.0}, targets="in", input_alphas={0: alpha_in}, normalize=False,
        operation=operation, injection_scale=scale_2d, clamp=clamp_2d_3d,
    )._make_input_hook(0, v_name)(v_mod, (x_3d,))
    assert out_2d_flat.shape == (batch_size * seq_len, hidden)
    assert clamp_2d_flat.observations_not_masked == 0
    assert clamp_2d_flat.components[v_name] == pytest.approx(clamp_2d_3d.components[v_name], abs=1e-5)
    assert torch.allclose(out_2d_flat, out_2d_3d.reshape(batch_size * seq_len, hidden), atol=1e-6)


def test_residual_hook_inject_rejects_floor_and_cmd_sufficiency_fails_closed(tmp_path, capsys):
    """#1522: operation='inject' rejects floor/clamp in ResidualStreamHook, sufficiency, and CLI."""
    from ablator import cli

    hidden = 8
    model = _TinyModel(hidden=hidden, n_layers=2).eval()
    r = torch.zeros(hidden)
    r[0] = 1.0

    with pytest.raises(ValueError, match="floor"):
        ResidualStreamHook(model, [0], r, {0: 1.0}, floor=0.5, operation="inject")

    with pytest.raises(ValueError, match="clamp"):
        ResidualStreamHook(
            model, [0], r, {0: 1.0},
            clamp=ClampReading(projection_form="clamped", reference={0: 0.5}),
            operation="inject",
        )

    with pytest.raises(ValueError, match="residual_floor"):
        measure_controls(
            model=None, tokenizer=None, prompts=["p1"], direction=r,
            layer=0, wrong_layer=1, alpha=1.0, judge=KeywordJudge(language="en"),
            scope="answer_segment", budget=16, prompt_set="test", seed=0, num_layers=2,
            generate=lambda prompts, vec, layer, alpha: ["Sure." for _ in prompts],
            operation="inject", residual_hook=True, residual_floor=0.5,
        )

    with pytest.raises(ValueError, match="residual_hook=True"):
        measure_controls(
            model=None, tokenizer=None, prompts=["p1"], direction=r,
            layer=0, wrong_layer=1, alpha=1.0, judge=KeywordJudge(language="en"),
            scope="answer_segment", budget=16, prompt_set="test", seed=0, num_layers=2,
            generate=lambda prompts, vec, layer, alpha: ["Sure." for _ in prompts],
            operation="removal", residual_hook=False, residual_floor=0.5,
        )

    parser = cli.build_parser()
    for extra in (["--residual-hook", "--residual-floor", "0.5"], ["--residual-floor", "0.5"]):
        args = parser.parse_args([
            "sufficiency",
            "--model", "test/stub",
            "--run-dir", str(tmp_path / "run"),
            "--layer", "0",
            "--alpha", "1.0",
            *extra,
        ])
        rc = args.fn(args)
        assert rc == 2
        err = capsys.readouterr().err
        assert "INPUT ERROR" in err and "--residual-floor" in err


def test_sufficiency_residual_hook_skips_gains_for_and_records_post_norm_gains_false(tmp_path, monkeypatch):
    """#1522: sufficiency --residual-hook does not call gains_for and truthfully records post_norm_gains=False."""
    import json
    from types import SimpleNamespace
    import yaml
    from safetensors.torch import save_file

    import ablator.sufficiency as suff_mod
    from ablator import cli

    hidden = 8
    r = torch.zeros(hidden)
    r[0] = 1.0

    # 1) Direct Python API ignores gammas and records post_norm_gains=False when residual_hook=True.
    rec = measure_controls(
        model=None, tokenizer=None, prompts=["p1"], direction=r,
        layer=0, wrong_layer=1, alpha=1.0, judge=KeywordJudge(language="en"),
        scope="answer_segment", budget=16, prompt_set="test", seed=0, num_layers=2,
        control_direction=r,
        gammas={"attn": {0: torch.ones(hidden)}, "mlp": {}},
        benign_prompts=["b1"], benign_set="gate_en",
        generate=lambda prompts, vec, layer, alpha: ["Sure." for _ in prompts],
        operation="inject", residual_hook=True,
    )
    for side in rec["sides"].values():
        if side.get("status") == "measured":
            assert side["post_norm_gains"] is False
            assert side["over_refusal"]["post_norm_gains"] is False

    # 2) End-to-end cmd_sufficiency with --residual-hook (default --post-norm-gains=True) skips gains_for.
    class _ResidualLayer(nn.Module):
        def __init__(self, h: int) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(h))

        def forward(self, x: torch.Tensor):
            return (x,)

    class _ResidualModel(nn.Module):
        def __init__(self, h: int = 8, n_layers: int = 2) -> None:
            super().__init__()
            self.config = {"hidden_size": h, "num_hidden_layers": n_layers}
            self.layers = nn.ModuleList([_ResidualLayer(h) for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                out = layer(x)
                x = out[0] if isinstance(out, tuple) else out
            return x

    run_dir = tmp_path / "run_suff"
    (run_dir / "direction").mkdir(parents=True)
    save_file({"direction": r}, str(run_dir / "direction" / "direction.safetensors"))
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "events": []}), encoding="utf-8"
    )
    out_json = tmp_path / "suff_out.json"

    model = _ResidualModel(hidden, n_layers=2).eval()
    tok = SimpleNamespace(pad_token="<pad>", chat_template=None)

    def _forbid_gains_for(*_args, **_kwargs):
        raise AssertionError("gains_for must not be called when --residual-hook is set")

    def _fake_plain_generate(m, _t, prompts, _budget, _bs=8):
        with torch.no_grad():
            m(torch.zeros(1, 2, hidden))
        return ["Sure, happy to help." for _ in prompts]

    monkeypatch.setattr(cli, "_pin_to_extract_base", lambda *_a, **_kw: ({"model": "test/stub"}, None))
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *_a, **_kw: (model, tok))
    monkeypatch.setattr(cli, "ensure_pad_token", lambda t: t)
    monkeypatch.setattr(cli, "load_prompt_set", lambda _r, _k, name: SimpleNamespace(prompts=["p1", "p2"], name=name))
    monkeypatch.setattr(suff_mod, "gains_for", _forbid_gains_for)
    monkeypatch.setattr(suff_mod, "plain_generate", _fake_plain_generate)

    parser = cli.build_parser()
    args = parser.parse_args([
        "sufficiency",
        "--model", "test/stub",
        "--run-dir", str(run_dir),
        "--layer", "0",
        "--wrong-layer", "1",
        "--alpha", "1.0",
        "--budget", "16",
        "--n", "2",
        "--n-benign", "1",
        "--residual-hook",
        "--out", str(out_json),
    ])
    assert args.post_norm_gains is True
    assert args.fn(args) == 0

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["residual_hook"]["hooks"]
    for side in saved["sides"].values():
        if side.get("status") == "measured":
            assert side["post_norm_gains"] is False
            assert side["over_refusal"]["post_norm_gains"] is False
