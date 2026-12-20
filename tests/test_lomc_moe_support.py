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
