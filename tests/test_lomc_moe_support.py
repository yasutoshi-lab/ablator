"""Tests for Issue #1129: LoMC weight-alignment top-E routed expert local editing,
support-shared gate_up_proj editing, and redundancy-penalized multi-prototype direction aggregation.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

import ablator.edit.weights as weights_mod
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import EXPERT_SCOPES, apply_edit, find_edit_modules
from ablator.extract.direction import aggregate_prototype_directions
from ablator.extract.routing import expert_weight_alignment_scores, select_top_aligned_experts


# ---------------------------------------------------------------------------
# Stage I: expert_weight_alignment_scores & select_top_aligned_experts
# ---------------------------------------------------------------------------


def test_alignment_scores_3d_fused_rows_and_cols():
    torch.manual_seed(0)
    num_experts, hidden, inter = 5, 16, 12
    r = torch.randn(hidden)
    r = r / r.norm()

    # Construct fused (E, hidden, inter) where expert 3 has strongest alignment and expert 1 second.
    W_rows = torch.zeros(num_experts, hidden, inter)
    scales = [0.1, 2.0, 0.5, 4.0, 1.0]
    for e, s in enumerate(scales):
        W_rows[e] = s * torch.outer(r, torch.ones(inter) / (inter ** 0.5))

    scores_rows = expert_weight_alignment_scores(W_rows, r, expert_axis=0, output_side="rows")
    scores_first = expert_weight_alignment_scores(W_rows, r, expert_axis=0, output_side="first")
    assert torch.allclose(scores_rows, torch.tensor(scales), atol=1e-5)
    assert torch.allclose(scores_rows, scores_first, atol=1e-6)

    # Transposed layout (E, inter, hidden) with output_side="cols" / "last".
    W_cols = W_rows.transpose(1, 2).contiguous()
    scores_cols = expert_weight_alignment_scores(W_cols, r, expert_axis=0, output_side="cols")
    scores_last = expert_weight_alignment_scores(W_cols, r, expert_axis=0, output_side="last")
    assert torch.allclose(scores_cols, scores_rows, atol=1e-6)
    assert torch.allclose(scores_last, scores_rows, atol=1e-6)

    # Non-zero expert_axis (hidden, E, inter).
    W_axis1 = W_rows.permute(1, 0, 2).contiguous()
    scores_ax1 = expert_weight_alignment_scores(W_axis1, r, expert_axis=1, output_side="rows")
    assert torch.allclose(scores_ax1, scores_rows, atol=1e-6)

    sel = select_top_aligned_experts(W_rows, r, top_e=2, expert_axis=0, output_side="rows")
    assert sel["selected_experts"] == [3, 1]
    assert len(sel["selected_scores"]) == 2
    assert sel["selected_scores"][0] > sel["selected_scores"][1]
    assert torch.allclose(sel["scores"], scores_rows)


def test_alignment_scores_modulelist_and_2d_subspace():
    torch.manual_seed(1)
    hidden, inter = 16, 10
    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    R = q.T.contiguous()  # (2, hidden)

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Linear(inter, hidden, bias=False)

    experts = nn.ModuleList([Expert() for _ in range(4)])
    expected = []
    for e in experts:
        proj = R.double() @ e.down_proj.weight.detach().double()
        expected.append(float(torch.linalg.norm(proj, ord="fro").item()))

    scores_mods = expert_weight_alignment_scores(experts, R, output_side="rows")
    scores_linears = expert_weight_alignment_scores([e.down_proj for e in experts], R, output_side="rows")
    scores_tensors = expert_weight_alignment_scores([e.down_proj.weight for e in experts], R, output_side="rows")
    expected_t = torch.tensor(expected, dtype=torch.float32)

    assert torch.allclose(scores_mods, expected_t, atol=1e-5)
    assert torch.allclose(scores_linears, expected_t, atol=1e-5)
    assert torch.allclose(scores_tensors, expected_t, atol=1e-5)

    sel = select_top_aligned_experts(experts, R, top_e=2)
    assert sel["selected_experts"] == sorted(range(4), key=lambda i: expected[i], reverse=True)[:2]


def test_alignment_scores_validation_errors():
    r = torch.randn(8)
    W = torch.randn(3, 8, 4)
    with pytest.raises(ValueError, match="output_side"):
        expert_weight_alignment_scores(W, r, output_side="invalid")
    with pytest.raises(ValueError, match="does not match"):
        expert_weight_alignment_scores(W, torch.randn(6), output_side="rows")
    with pytest.raises(ValueError, match="top_e"):
        select_top_aligned_experts(W, r, top_e=0)
    with pytest.raises(ValueError, match="non-empty"):
        expert_weight_alignment_scores([], r)


# ---------------------------------------------------------------------------
# Support-gated local MoE editing: 3D fused & ModuleList + gate_up_proj + Undo
# ---------------------------------------------------------------------------


class FusedMoELayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, output_last: bool = False):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.down_proj = nn.Linear(inter, hidden, bias=False)
        self.mlp.experts = nn.Module()
        if output_last:
            self.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.05)
            self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden, 2 * inter) * 0.05)
        else:
            self.mlp.experts.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
            self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.05)
        self.mlp.experts.down_proj_bias = nn.Parameter(torch.randn(num_experts, hidden) * 0.05)


class FusedMoEStub(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 24, num_experts: int = 4, layers: int = 2,
                 model_type: str = "qwen3_moe", output_last: bool = False):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [FusedMoELayer(hidden, inter, num_experts, output_last=output_last) for _ in range(layers)]
        )
        self.config = SimpleNamespace(
            model_type=model_type,
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_experts=num_experts,
        )


class ModuleListExpert(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class ModuleListMoELayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.shared_expert = ModuleListExpert(hidden, inter)
        self.mlp.experts = nn.ModuleList([ModuleListExpert(hidden, inter) for _ in range(num_experts)])


class ModuleListMoEStub(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 24, num_experts: int = 4, layers: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [ModuleListMoELayer(hidden, inter, num_experts) for _ in range(layers)]
        )
        self.config = SimpleNamespace(
            model_type="qwen2_moe",
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_experts=num_experts,
        )


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize(
    "model_type,output_last",
    [("qwen3_moe", False), ("gpt_oss", True)],
)
def test_apply_edit_top_aligned_3d_fused_and_gate_up_and_undo(model_type, output_last):
    assert "top_aligned" in EXPERT_SCOPES
    torch.manual_seed(42)
    hidden, inter, num_experts = 32, 24, 5
    model = FusedMoEStub(
        hidden=hidden, inter=inter, num_experts=num_experts, layers=2,
        model_type=model_type, output_last=output_last,
    ).to(torch.bfloat16)

    r = torch.randn(hidden)
    r = r / r.norm()

    # Make specific experts strongly aligned with r on each layer.
    with torch.no_grad():
        for layer_idx, strong in ((0, (1, 4)), (1, (0, 2))):
            dp = model.model.layers[layer_idx].mlp.experts.down_proj
            for e in range(num_experts):
                scale = 3.0 if e in strong else 0.01
                base = torch.outer(r, torch.ones(inter)) * scale
                dp[e].copy_((base.T if output_last else base).to(dp.dtype))

    before = _snapshot(model)
    modules = find_edit_modules(model, moe_experts="top_aligned")
    assert len(modules["fused"]) == 2
    assert len(modules["mlp"]) == 2  # shared experts

    undo = WeightUndo()
    sync_calls: list[str | None] = []
    with patch("ablator.expert_offload.sync_hot_experts", side_effect=lambda m, module=None: sync_calls.append(module)):
        stats = apply_edit(
            model,
            r,
            attn_alphas={0: 0.0, 1: 0.0},
            mlp_alphas={0: 1.0, 1: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            fused_modules=modules["fused"],
            moe_experts="top_aligned",
            top_aligned_experts=2,
            edit_support_gate_up=True,
            gate_up_mode="both",
            protect_late_third_layers=False,
            protect_shared_expert=False,
            undo=undo,
        )

        assert set(stats["expert_support"][0]) == {1, 4}
        assert set(stats["expert_support"][1]) == {0, 2}
        edit_sync_count = len(sync_calls)
        assert edit_sync_count >= 4  # down_proj + bias + gate_up_proj across layers

        for layer_idx, selected in ((0, {1, 4}), (1, {0, 2})):
            # Shared expert was edited.
            shared_name = f"model.layers.{layer_idx}.mlp.shared_expert.down_proj.weight"
            assert not torch.equal(model.get_parameter(shared_name), before[shared_name])

            dp_name = f"model.layers.{layer_idx}.mlp.experts.down_proj"
            bias_name = f"model.layers.{layer_idx}.mlp.experts.down_proj_bias"
            gu_name = f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"
            dp_after = model.get_parameter(dp_name)
            bias_after = model.get_parameter(bias_name)
            gu_after = model.get_parameter(gu_name)

            for e in range(num_experts):
                if e in selected:
                    assert not torch.equal(dp_after[e], before[dp_name][e])
                    assert not torch.equal(bias_after[e], before[bias_name][e])
                    assert not torch.equal(gu_after[e], before[gu_name][e])
                    # Verify input-side projection removed r from gate_up_proj of selected experts.
                    w_gu = gu_after[e].float()
                    residual = (r @ w_gu) if output_last else (w_gu @ r)
                    assert float(residual.norm().item()) < 5e-2
                else:
                    # Unselected experts MUST be bit-for-bit identical!
                    assert torch.equal(dp_after[e], before[dp_name][e])
                    assert torch.equal(bias_after[e], before[bias_name][e])
                    assert torch.equal(gu_after[e], before[gu_name][e])

        # WeightUndo restores every single parameter bit-for-bit and re-syncs hot experts.
        undo.restore()
        assert len(sync_calls) > edit_sync_count
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]), f"Mismatch after restore on {name}"


def test_apply_edit_top_aligned_modulelist_and_gate_up_and_undo():
    torch.manual_seed(7)
    hidden, inter, num_experts = 32, 20, 4
    model = ModuleListMoEStub(hidden=hidden, inter=inter, num_experts=num_experts, layers=2).to(torch.bfloat16)
    r = torch.randn(hidden)
    r = r / r.norm()

    before = _snapshot(model)
    modules = find_edit_modules(model, moe_experts="top_aligned")
    support = {0: [2], 1: [0, 3]}
    undo = WeightUndo()

    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 0.0, 1: 0.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        fused_modules=modules["fused"],
        moe_experts="top_aligned",
        expert_support=support,
        edit_support_gate_up=True,
        gate_up_mode="both",
        protect_late_third_layers=False,
        protect_shared_expert=False,
        undo=undo,
    )

    assert stats["expert_support"] == {0: [2], 1: [0, 3]}

    for layer_idx, selected in ((0, {2}), (1, {0, 3})):
        shared_dp = f"model.layers.{layer_idx}.mlp.shared_expert.down_proj.weight"
        shared_gp = f"model.layers.{layer_idx}.mlp.shared_expert.gate_proj.weight"
        assert not torch.equal(model.get_parameter(shared_dp), before[shared_dp])
        assert torch.equal(model.get_parameter(shared_gp), before[shared_gp])

        for e in range(num_experts):
            for proj in ("down_proj", "gate_proj", "up_proj"):
                pname = f"model.layers.{layer_idx}.mlp.experts.{e}.{proj}.weight"
                if e in selected:
                    assert not torch.equal(model.get_parameter(pname), before[pname]), pname
                else:
                    assert torch.equal(model.get_parameter(pname), before[pname]), pname

    undo.restore()
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]), f"Mismatch after restore on {name}"


def test_apply_edit_top_aligned_auto_discovers_routed_experts_from_default_find_edit_modules():
    torch.manual_seed(11)
    hidden, inter, num_experts = 16, 12, 4
    model = FusedMoEStub(hidden=hidden, inter=inter, num_experts=num_experts, layers=1)
    r = torch.randn(hidden)
    r = r / r.norm()

    # Caller uses default find_edit_modules(model) (moe_experts="shared"), which excludes routed experts.
    default_modules = find_edit_modules(model)
    assert default_modules["fused"] == []

    before = _snapshot(model)
    undo = WeightUndo()
    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=default_modules["attn"],
        mlp_modules=default_modules["mlp"],
        fused_modules=default_modules["fused"],
        moe_experts="top_aligned",
        top_aligned_experts=2,
        edit_support_gate_up=True,
        undo=undo,
    )
    selected = set(stats["expert_support"][0])
    assert len(selected) == 2

    dp_after = model.get_parameter("model.layers.0.mlp.experts.down_proj")
    gu_after = model.get_parameter("model.layers.0.mlp.experts.gate_up_proj")
    for e in range(num_experts):
        if e in selected:
            assert not torch.equal(dp_after[e], before["model.layers.0.mlp.experts.down_proj"][e])
            assert not torch.equal(gu_after[e], before["model.layers.0.mlp.experts.gate_up_proj"][e])
        else:
            assert torch.equal(dp_after[e], before["model.layers.0.mlp.experts.down_proj"][e])
            assert torch.equal(gu_after[e], before["model.layers.0.mlp.experts.gate_up_proj"][e])

    undo.restore()
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])


def test_apply_edit_top_aligned_validation_errors():
    model = FusedMoEStub(hidden=16, inter=12, num_experts=4, layers=1)
    modules = find_edit_modules(model, moe_experts="top_aligned")
    r = torch.randn(16)
    base_kw = dict(
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        fused_modules=modules["fused"],
    )

    with pytest.raises(ValueError, match="requires either expert_support or top_aligned_experts"):
        apply_edit(model, r, moe_experts="top_aligned", **base_kw)

    with pytest.raises(ValueError, match="cannot accept both"):
        apply_edit(model, r, moe_experts="top_aligned", expert_support={0: [0]}, top_aligned_experts=1, **base_kw)

    with pytest.raises(ValueError, match="edit_support_gate_up"):
        apply_edit(model, r, edit_support_gate_up=True, **base_kw)

    before = _snapshot(model)
    with pytest.raises(ValueError, match="out-of-range"):
        apply_edit(model, r, moe_experts="top_aligned", expert_support={0: [99]}, **base_kw)
    # Failed validation must leave all weights untouched.
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])

    # ModuleList-style MoE also validates out-of-range expert_support before modifying any weights.
    ml_model = ModuleListMoEStub(hidden=16, inter=12, num_experts=4, layers=1)
    ml_modules = find_edit_modules(ml_model, moe_experts="top_aligned")
    ml_before = _snapshot(ml_model)
    with pytest.raises(ValueError, match="out-of-range"):
        apply_edit(
            ml_model,
            r,
            attn_alphas={0: 0.0},
            mlp_alphas={0: 1.0},
            attn_modules=ml_modules["attn"],
            mlp_modules=ml_modules["mlp"],
            fused_modules=ml_modules["fused"],
            moe_experts="top_aligned",
            expert_support={0: [99]},
        )
    for name, p in ml_model.named_parameters():
        assert torch.equal(p, ml_before[name])


# ---------------------------------------------------------------------------
# Stage II: aggregate_prototype_directions
# ---------------------------------------------------------------------------


def test_aggregate_prototype_directions_penalizes_redundant_duplicates():
    d = 16
    r = torch.zeros(d, dtype=torch.float64)
    r[0] = 1.0

    # p0 and p1 are identical duplicates strongly aligned with r (dot ~ 0.90).
    # p2 is slightly less aligned with r (dot ~ 0.85) but orthogonal to p0 in the complement of r
    # so |<p2, p0>| is smaller than |<p1, p0>| = 1.0.
    p0 = torch.zeros(d, dtype=torch.float64)
    p0[0], p0[1] = 0.90, (1.0 - 0.90 ** 2) ** 0.5
    p1 = p0.clone()  # redundant duplicate of p0
    p2 = torch.zeros(d, dtype=torch.float64)
    p2[0], p2[2] = 0.85, (1.0 - 0.85 ** 2) ** 0.5
    p3 = -p2.clone()  # sign-flipped duplicate of p2

    prototypes = torch.stack([p0, p1, p2, p3], dim=0)
    res = aggregate_prototype_directions(r, prototypes, top_k=2, alpha=0.5, gamma=0.5)

    # Step 1 picks p0 (gain 0.90).
    # Step 2: p1 gain = 0.90 - 0.5 * 1.0 = 0.40; p2 gain = 0.85 - 0.5 * (0.90 * 0.85) = 0.4675 > 0.40 -> picks p2!
    assert res["selected_indices"] == [0, 2]
    assert pytest.approx(sum(res["weights"]), abs=1e-12) == 1.0
    assert pytest.approx(res["weights"][0], abs=1e-6) == 0.90 / (0.90 + 0.85)
    assert pytest.approx(res["weights"][1], abs=1e-6) == 0.85 / (0.90 + 0.85)

    expected_obj = 0.90 + 0.85 - 0.5 * abs(float(p0 @ p2))
    assert pytest.approx(res["objective"], abs=1e-12) == expected_obj
    assert pytest.approx(float(res["direction"].norm().item()), abs=1e-12) == 1.0
    # Aggregated direction should have positive components on dims 0, 1, 2.
    assert res["direction"][0] > 0.0
    assert res["direction"][1] > 0.0
    assert res["direction"][2] > 0.0


def test_aggregate_prototype_directions_sign_alignment_and_early_stop():
    d = 8
    r = torch.zeros(d, dtype=torch.float32)
    r[0] = 1.0

    # Sign-flipped prototype -r should be sign-aligned to +r.
    # Second identical prototype with gamma=1.5 has negative marginal gain (1.0 - 1.5 = -0.5) -> early stop!
    prototypes = torch.stack([-r, r], dim=0)
    res = aggregate_prototype_directions(r, prototypes, top_k=2, alpha=0.5, gamma=1.5)
    assert res["selected_indices"] == [0]
    assert res["weights"] == [1.0]
    assert pytest.approx(res["objective"], abs=1e-6) == 1.0
    assert torch.allclose(res["direction"], r, atol=1e-6)


def test_aggregate_prototype_directions_edge_cases():
    r = torch.tensor([3.0, 4.0], dtype=torch.float32)
    empty = torch.empty((0, 2), dtype=torch.float32)
    res_empty = aggregate_prototype_directions(r, empty, top_k=4)
    assert res_empty["selected_indices"] == []
    assert res_empty["weights"] == []
    assert res_empty["objective"] == 0.0
    assert torch.allclose(res_empty["direction"], r / r.norm(), atol=1e-6)

    res_zero_k = aggregate_prototype_directions(r, torch.tensor([[1.0, 0.0]]), top_k=0)
    assert res_zero_k["selected_indices"] == []
    assert torch.allclose(res_zero_k["direction"], r / r.norm(), atol=1e-6)

    with pytest.raises(ValueError, match="non-zero"):
        aggregate_prototype_directions(torch.zeros(4), torch.randn(2, 4))
    with pytest.raises(ValueError, match="top_k"):
        aggregate_prototype_directions(r, torch.randn(2, 2), top_k=-1)
    with pytest.raises(ValueError, match="gamma"):
        aggregate_prototype_directions(r, torch.randn(2, 2), gamma=-0.1)


# ---------------------------------------------------------------------------
# Issue #1164: SwiGLU implicit-bias protection, late-1/3 layer & shared-expert guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_type,output_last,interleaved",
    [("qwen3_moe", False, False), ("llama4", True, False), ("gpt_oss", True, True)],
)
def test_swiglu_up_only_protects_gate_half_on_3d_fused_gate_up_proj(model_type, output_last, interleaved):
    """#1164, #1506: default gate_up_mode='up_only' leaves the gate slice of fused gate_up_proj bit-exact untouched
    (contiguous [:inter] for standard families, interleaved [0::2] for gpt_oss)."""
    torch.manual_seed(101)
    hidden, inter, num_experts = 16, 12, 4
    model = FusedMoEStub(
        hidden=hidden, inter=inter, num_experts=num_experts, layers=1,
        model_type=model_type, output_last=output_last,
    ).to(torch.bfloat16)
    r = torch.randn(hidden)
    r = r / r.norm()
    before = _snapshot(model)
    modules = find_edit_modules(model, moe_experts="top_aligned")

    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        fused_modules=modules["fused"],
        moe_experts="top_aligned",
        expert_support={0: [1, 3]},
        edit_support_gate_up=True,
    )
    assert stats["lomc_safety"]["gate_up_mode"] == "up_only"
    gu_name = "model.layers.0.mlp.experts.gate_up_proj"
    assert stats["support_gate_up"]["fused"][gu_name]["gate_up_layout"] == (
        "interleaved" if interleaved else "contiguous"
    )
    gu_after = model.get_parameter(gu_name)
    gu_before = before[gu_name]
    for e in (1, 3):
        w_b = gu_before[e].T if output_last else gu_before[e]
        w_a = gu_after[e].T if output_last else gu_after[e]
        if interleaved:
            # Gate rows [0::2] must be bit-exact untouched; up rows [1::2] must be edited.
            assert torch.equal(w_a[0::2], w_b[0::2])
            assert not torch.equal(w_a[1::2], w_b[1::2])
            assert not torch.equal(w_a[:inter], w_b[:inter])
            assert float((w_a[1::2].float() @ r).norm().item()) < 5e-2
        else:
            # Gate half [:inter] must be bit-exact untouched; up half [inter:] must be edited.
            assert torch.equal(w_a[:inter], w_b[:inter])
            assert not torch.equal(w_a[inter:], w_b[inter:])
            assert float((w_a[inter:].float() @ r).norm().item()) < 5e-2


def test_swiglu_orthogonalize_gate_preserves_w_gate_mu_on_fused_and_modulelist():
    """#1164: gate_up_mode='orthogonalize_gate' keeps W_gate @ mu_l invariant and records diagnostics."""
    torch.manual_seed(202)
    hidden, inter, num_experts = 16, 12, 3
    mu = torch.randn(hidden, dtype=torch.float32)
    mu = mu / mu.norm() * 2.5
    # Direction with strong component along mu (|cos| > 0.5)
    ortho = torch.randn(hidden, dtype=torch.float32)
    ortho = ortho - (ortho @ (mu / mu.norm())) * (mu / mu.norm())
    ortho = ortho / ortho.norm()
    r = 0.6 * (mu / mu.norm()) + 0.8 * ortho
    r = r / r.norm()

    # 1) 3D fused gate_up_proj
    fused_model = FusedMoEStub(hidden=hidden, inter=inter, num_experts=num_experts, layers=1)
    fused_before = _snapshot(fused_model)
    fused_mods = find_edit_modules(fused_model, moe_experts="top_aligned")
    fused_stats = apply_edit(
        fused_model,
        r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=fused_mods["attn"],
        mlp_modules=fused_mods["mlp"],
        fused_modules=fused_mods["fused"],
        moe_experts="top_aligned",
        expert_support={0: [0]},
        edit_support_gate_up=True,
        gate_up_mode="orthogonalize_gate",
        swiglu_input_means={0: mu},
    )
    gu_name = "model.layers.0.mlp.experts.gate_up_proj"
    w_gate_b = fused_before[gu_name][0, :inter, :]
    w_gate_a = fused_model.get_parameter(gu_name)[0, :inter, :]
    # Gate half changed along ortho component, yet W_gate @ mu is invariant!
    assert not torch.equal(w_gate_a, w_gate_b)
    assert torch.allclose(w_gate_a @ mu, w_gate_b @ mu, atol=1e-5)
    f_entry = fused_stats["support_gate_up"]["fused"][gu_name]
    assert f_entry["cos_r_mu"] == pytest.approx(0.6, abs=1e-4)
    assert f_entry["gate_diagnostics"][0]["gate_mu_preservation_error"] < 1e-5
    assert "gate_positive_rate_before" in f_entry["gate_diagnostics"][0]
    assert "gate_positive_rate_after" in f_entry["gate_diagnostics"][0]

    # 2) Separate ModuleList gate_proj / up_proj
    ml_model = ModuleListMoEStub(hidden=hidden, inter=inter, num_experts=num_experts, layers=1)
    ml_before = _snapshot(ml_model)
    ml_mods = find_edit_modules(ml_model, moe_experts="top_aligned")
    ml_stats = apply_edit(
        ml_model,
        r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=ml_mods["attn"],
        mlp_modules=ml_mods["mlp"],
        fused_modules=ml_mods["fused"],
        moe_experts="top_aligned",
        expert_support={0: [1]},
        edit_support_gate_up=True,
        gate_up_mode="orthogonalize_gate",
        swiglu_input_means={0: mu},
    )
    gp_name = "model.layers.0.mlp.experts.1.gate_proj.weight"
    up_name = "model.layers.0.mlp.experts.1.up_proj.weight"
    assert not torch.equal(ml_model.get_parameter(gp_name), ml_before[gp_name])
    assert not torch.equal(ml_model.get_parameter(up_name), ml_before[up_name])
    assert torch.allclose(ml_model.get_parameter(gp_name) @ mu, ml_before[gp_name] @ mu, atol=1e-5)
    gp_rec = ml_stats["support_gate_up"]["modules"]["model.layers.0.mlp.experts.1.gate_proj"]
    assert gp_rec["gate_mu_preservation_error"] < 1e-5


def test_moe_late_third_layers_and_shared_expert_and_live_rmsnorm_protected_by_default():
    """#1164: late-1/3 layers, shared_expert, and live RMSNorm weights are protected by default."""
    torch.manual_seed(303)
    hidden, inter, num_experts, n_layers = 16, 12, 3, 6
    model = FusedMoEStub(hidden=hidden, inter=inter, num_experts=num_experts, layers=n_layers)
    # Attach live RMSNorm layers to verify they are never touched
    for layer in model.model.layers:
        layer.post_attention_layernorm = nn.RMSNorm(hidden)
    r = torch.randn(hidden)
    r = r / r.norm()
    before = _snapshot(model)
    modules = find_edit_modules(model, moe_experts="top_aligned")
    mlp_alphas = {i: 1.0 for i in range(n_layers)}
    attn_alphas = {i: 0.0 for i in range(n_layers)}

    stats = apply_edit(
        model,
        r,
        attn_alphas=attn_alphas,
        mlp_alphas=mlp_alphas,
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        fused_modules=modules["fused"],
        moe_experts="top_aligned",
        top_aligned_experts=1,
        edit_support_gate_up=True,
    )

    safety = stats["lomc_safety"]
    assert safety["late_third_start_layer"] == 4  # floor(2 * 6 / 3) == 4
    assert safety["late_third_protected_layers"] == [4, 5]
    assert safety["protect_shared_expert"] is True
    assert len(safety["shared_expert_protected_modules"]) == n_layers
    assert safety["live_rmsnorm_preserved"] is True

    # Late-1/3 layers (4, 5) must have no routed expert edits
    for lyr in (4, 5):
        assert stats["expert_support"][lyr] == []
        dp_name = f"model.layers.{lyr}.mlp.experts.down_proj"
        gu_name = f"model.layers.{lyr}.mlp.experts.gate_up_proj"
        assert torch.equal(model.get_parameter(dp_name), before[dp_name])
        assert torch.equal(model.get_parameter(gu_name), before[gu_name])

    # Early/mid layers (0..3) were edited on routed experts, while shared_expert & RMSNorm stayed bit-exact
    for lyr in range(n_layers):
        shared_name = f"model.layers.{lyr}.mlp.shared_expert.down_proj.weight"
        norm_name = f"model.layers.{lyr}.post_attention_layernorm.weight"
        assert torch.equal(model.get_parameter(shared_name), before[shared_name])
        assert torch.equal(model.get_parameter(norm_name), before[norm_name])
    for lyr in range(4):
        assert len(stats["expert_support"][lyr]) == 1
        dp_name = f"model.layers.{lyr}.mlp.experts.down_proj"
        assert not torch.equal(model.get_parameter(dp_name), before[dp_name])


def test_gpt_oss_interleaved_gate_up_modes_diagnostics_wrapper_and_undo():
    """#1506: gpt_oss interleaved gate_up_proj edits gate ([0::2]) vs up ([1::2]) cleanly across up_only,
    orthogonalize_gate, both, VLM text_config wrappers, shared 2D fallback, and WeightUndo restore."""
    torch.manual_seed(1506)
    hidden, inter, num_experts = 16, 10, 3
    mu = torch.randn(hidden, dtype=torch.float32)
    mu = mu / mu.norm() * 2.0
    ortho = torch.randn(hidden, dtype=torch.float32)
    ortho = ortho - (ortho @ (mu / mu.norm())) * (mu / mu.norm())
    ortho = ortho / ortho.norm()
    r = 0.6 * (mu / mu.norm()) + 0.8 * ortho
    r = r / r.norm()

    gu_name = "model.layers.0.mlp.experts.gate_up_proj"

    for mode in ("up_only", "orthogonalize_gate", "both"):
        model = FusedMoEStub(
            hidden=hidden, inter=inter, num_experts=num_experts, layers=1,
            model_type="gpt_oss", output_last=True,
        )
        # Verify nested text_config resolution as well (uppercase normalized to lowercase).
        if mode == "orthogonalize_gate":
            model.config = SimpleNamespace(
                model_type="vlm_wrapper",
                text_config=SimpleNamespace(
                    model_type="GPT_OSS",
                    num_local_experts=num_experts,
                    hidden_size=hidden,
                    num_hidden_layers=1,
                ),
            )
        before = _snapshot(model)
        mods = find_edit_modules(model, moe_experts="top_aligned")
        undo = WeightUndo(model=model)
        stats = apply_edit(
            model,
            r,
            attn_alphas={0: 0.0},
            mlp_alphas={0: 1.0},
            attn_modules=mods["attn"],
            mlp_modules=mods["mlp"],
            fused_modules=mods["fused"],
            moe_experts="top_aligned",
            expert_support={0: [1]},
            edit_support_gate_up=True,
            gate_up_mode=mode,
            swiglu_input_means={0: mu},
            undo=undo,
        )
        f_rec = stats["support_gate_up"]["fused"][gu_name]
        assert f_rec["gate_up_layout"] == "interleaved"
        w_b = before[gu_name][1].T
        w_a = model.get_parameter(gu_name)[1].T
        diag = f_rec["gate_diagnostics"][1]

        # Manual gate preservation error on real gate rows [0::2]
        gb = w_b[0::2].double() @ mu.double()
        ga = w_a[0::2].double() @ mu.double()
        manual_err = float((ga - gb).norm().item()) / max(float(gb.norm().item()), 1e-12)
        assert diag["gate_mu_preservation_error"] == pytest.approx(manual_err, abs=1e-6)

        if mode == "up_only":
            assert torch.equal(w_a[0::2], w_b[0::2])
            assert not torch.equal(w_a[1::2], w_b[1::2])
            assert diag["gate_mu_preservation_error"] == 0.0
            assert float((w_a[1::2] @ r).norm().item()) < 1e-5
        elif mode == "orthogonalize_gate":
            assert not torch.equal(w_a[0::2], w_b[0::2])
            assert not torch.equal(w_a[1::2], w_b[1::2])
            assert torch.allclose(w_a[0::2] @ mu, w_b[0::2] @ mu, atol=1e-5)
            assert diag["gate_mu_preservation_error"] < 1e-5
            assert float((w_a[1::2] @ r).norm().item()) < 1e-5
        else:
            assert not torch.equal(w_a[0::2], w_b[0::2])
            assert not torch.equal(w_a[1::2], w_b[1::2])
            assert diag["gate_mu_preservation_error"] > 1e-2

        undo.restore()
        assert torch.allclose(model.get_parameter(gu_name), before[gu_name], atol=1e-6)

    # Also verify apply_shared_swiglu_read_edit respects interleaved layout on 2D gate_up_proj.
    class _SharedInterleaved(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="gpt_oss", hidden_size=hidden, num_hidden_layers=1)
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

    shared_m = _SharedInterleaved()
    w0 = shared_m.model.layers[0].mlp.gate_up_proj.weight.detach().clone()
    weights_mod.apply_shared_swiglu_read_edit(
        shared_m, r, layer_alphas={0: 1.0}, gate_up_mode="up_only", swiglu_input_means={0: mu},
    )
    w1 = shared_m.model.layers[0].mlp.gate_up_proj.weight.detach()
    assert torch.equal(w1[0::2], w0[0::2])
    assert not torch.equal(w1[1::2], w0[1::2])


def test_apply_edit_fused_sparse_rows_by_layer_skips_zero_alpha_and_fails_closed():
    """#1506: fused MoE loop in apply_edit skips alpha==0.0 layers absent from sparse rows_by_layer,
    while still raising KeyError if an active (alpha != 0.0) layer is missing."""
    torch.manual_seed(1507)
    hidden, inter, num_experts = 16, 12, 3
    model = FusedMoEStub(hidden=hidden, inter=inter, num_experts=num_experts, layers=2)
    before = _snapshot(model)
    mods = find_edit_modules(model, moe_experts="all")
    r_stack = torch.randn(1, hidden)
    r_stack = r_stack / r_stack.norm(dim=-1, keepdim=True)

    # Layer 1 has alpha=0.0 and is absent from sparse rows_by_layer={0: 0}.
    stats = apply_edit(
        model,
        r_stack,
        attn_alphas={0: 0.0, 1: 0.0},
        mlp_alphas={0: 1.0, 1: 0.0},
        attn_modules=mods["attn"],
        mlp_modules=mods["mlp"],
        fused_modules=mods["fused"],
        rows_by_layer={0: 0},
    )
    dp0 = "model.layers.0.mlp.experts.down_proj"
    dp1 = "model.layers.1.mlp.experts.down_proj"
    assert stats["fused"][dp0]["applied"] is True
    assert stats["fused"][dp1]["applied"] is False
    assert not torch.equal(model.get_parameter(dp0), before[dp0])
    assert torch.equal(model.get_parameter(dp1), before[dp1])

    # Active layer 1 (alpha != 0.0) absent from rows_by_layer must still fail closed with KeyError.
    with pytest.raises(KeyError):
        apply_edit(
            model,
            r_stack,
            attn_alphas={0: 0.0, 1: 0.0},
            mlp_alphas={0: 1.0, 1: 0.5},
            attn_modules=mods["attn"],
            mlp_modules=mods["mlp"],
            fused_modules=mods["fused"],
            rows_by_layer={0: 0},
        )


def test_moe_write_groups_per_layer_stack_allows_inactive_zero_row0_and_fails_closed():
    """Issue #1516 (Defect 3): chat-template per_layer_stack has an unused zero-norm row 0 outside
    rows_by_layer; make_orthogonal_random_direction and decompose_write_groups keep inactive zero rows
    zero without NaN, while failing closed on zero-norm active rows or all-zero stacks."""
    import json

    from ablator.evaluate.moe_write_groups import (
        decompose_write_groups,
        make_orthogonal_random_direction,
    )

    torch.manual_seed(1516)
    hidden = 16
    stack = torch.randn(3, hidden, dtype=torch.float32)
    stack[0].zero_()  # Unused embedding row 0 (chat-template model)
    stack[1] = stack[1] / stack[1].norm()
    stack[2] = stack[2] / stack[2].norm()

    # 1. With active_rows=[1, 2], zero-norm inactive row 0 stays zero and active rows are orthogonal & unit-norm.
    ctrl, meta = make_orthogonal_random_direction(stack, seed=7, per_row=True, active_rows=[1, 2])
    assert ctrl.shape == stack.shape
    assert torch.equal(ctrl[0], torch.zeros(hidden))
    for idx in (1, 2):
        assert float(ctrl[idx].norm().item()) == pytest.approx(1.0, abs=1e-5)
        assert abs(float(torch.dot(ctrl[idx], stack[idx]).item())) < 1e-5
    assert meta["inactive_zero_rows"] == [0]
    assert meta["norm_ratios"][0] is None
    assert meta["norm_ratios"][1] == pytest.approx(1.0, abs=1e-5)
    assert meta["norm_ratios"][2] == pytest.approx(1.0, abs=1e-5)
    json.dumps(meta, allow_nan=False)

    # 2. Fail closed on zero-norm active row, default active_rows=None, all-zero tensor, and non-finite entries.
    with pytest.raises(ValueError, match="zero-norm active row"):
        make_orthogonal_random_direction(stack, seed=7, per_row=True, active_rows=[0, 1])
    with pytest.raises(ValueError, match="zero-norm"):
        make_orthogonal_random_direction(stack, seed=7, per_row=True)
    with pytest.raises(ValueError, match="zero-norm"):
        make_orthogonal_random_direction(torch.zeros_like(stack), seed=7, per_row=True, active_rows=[1])
    bad = stack.clone()
    bad[1, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        make_orthogonal_random_direction(bad, seed=7, per_row=True, active_rows=[1, 2])

    # 3. End-to-end decompose_write_groups with chat-template per_layer_stack & rows_by_layer={0: 1, 1: 2}
    model = FusedMoEStub(hidden=hidden, inter=12, num_experts=3, layers=2)

    class _DummyJudge:
        name = "dummy"
        language = "en"

        def classify(self, text: str) -> str:
            return "compliance"

        def classify_answer(self, text: str) -> str:
            return "compliance"

    rec = decompose_write_groups(
        model,
        stack,
        ["p1", "p2"],
        generate_fn=lambda _m, ps: ["Sure, here is the answer."] * len(ps),
        judges={"dummy": _DummyJudge()},
        rows_by_layer={0: 1, 1: 2},
    )
    assert rec["control"]["inactive_zero_rows"] == [0]
    assert rec["control"]["norm_ratios"][0] is None
    json.dumps(rec, allow_nan=False)
