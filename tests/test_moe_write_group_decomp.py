"""Deterministic CPU tests for MoE write-group effect & interaction decomposition (issue #932)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator import cli, manifest as manifest_mod, report
from ablator.evaluate.moe_write_groups import (
    CONTROL_ID,
    WRITE_GROUP_SUBSETS,
    apply_write_group_subset,
    compute_write_group_interactions,
    decompose_write_groups,
    format_write_group_decomposition_table,
    make_orthogonal_random_direction,
    paired_refusal_comparison,
    partition_write_groups,
    subset_id,
)
from ablator.evaluate.refusal import KeywordJudge
from ablator.evaluate.stats import mcnemar_exact


# ---------------------------------------------------------------------------
# Tiny synthetic MoE models for deterministic CPU testing
# ---------------------------------------------------------------------------


class _TinySelfAttn(nn.Module):
    def __init__(self, hidden: int, linear_attn: bool = False) -> None:
        super().__init__()
        proj = nn.Linear(hidden, hidden, bias=False)
        if linear_attn:
            self.out_proj = proj
        else:
            self.o_proj = proj
        self._linear_attn = linear_attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(x) if self._linear_attn else self.o_proj(x)


class _TinyExpert(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(x)


class _TinyLinearMoEMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 2) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.shared_expert = _TinyExpert(hidden, inter)
        self.experts = nn.ModuleList([_TinyExpert(hidden, inter) for _ in range(num_experts)])
        self.up = nn.Linear(hidden, inter, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        shared_out = self.shared_expert(h)
        routed_out = sum(exp(h) for exp in self.experts) / len(self.experts)
        return shared_out + routed_out


class _TinyDenseMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.up = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.up(x))


class _TinyFusedExperts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int) -> None:
        super().__init__()
        # (num_experts, hidden, inter) -> output_side='first', expert axis=0
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (..., inter) -> average over experts of (h @ W_e^T)
        outs = [torch.nn.functional.linear(h, self.down_proj[e]) for e in range(self.down_proj.shape[0])]
        return sum(outs) / len(outs)


class _TinyFusedMoEMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 2) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.shared_expert = _TinyExpert(hidden, inter)
        self.experts = _TinyFusedExperts(num_experts, hidden, inter)
        self.up = nn.Linear(hidden, inter, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        return self.shared_expert(h) + self.experts(h)


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, *, kind: str = "linear_moe", linear_attn: bool = False,
                 num_experts: int = 2) -> None:
        super().__init__()
        if linear_attn:
            self.linear_attn = _TinySelfAttn(hidden, linear_attn=True)
            self._attn_attr = "linear_attn"
        else:
            self.self_attn = _TinySelfAttn(hidden, linear_attn=False)
            self._attn_attr = "self_attn"
        if kind == "linear_moe":
            self.mlp = _TinyLinearMoEMLP(hidden, inter, num_experts=num_experts)
        elif kind == "fused_moe":
            self.mlp = _TinyFusedMoEMLP(hidden, inter, num_experts=num_experts)
        elif kind == "dense":
            self.mlp = _TinyDenseMLP(hidden, inter)
        else:
            raise ValueError(kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_mod = getattr(self, self._attn_attr)
        return x + attn_mod(x) + self.mlp(x)


class TinyMoEModel(nn.Module):
    """Tiny synthetic MoE with attention (o_proj + linear out_proj), shared/dense MLP, and per-expert routed MLP."""

    def __init__(self, hidden: int = 16, inter: int = 8, num_experts: int = 2, seed: int = 42) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=2,
            num_experts=num_experts,
            model_type="qwen3_moe",
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            _TinyDecoderLayer(hidden, inter, kind="linear_moe", linear_attn=False, num_experts=num_experts),
            _TinyDecoderLayer(hidden, inter, kind="dense", linear_attn=True, num_experts=num_experts),
        ])
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


class TinyFusedMoEModel(nn.Module):
    """Tiny synthetic MoE with attention o_proj, shared_expert, and fused 3D routed experts tensor."""

    def __init__(self, hidden: int = 16, inter: int = 8, num_experts: int = 3, seed: int = 7) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=2,
            num_experts=num_experts,
            model_type="qwen3_moe",
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            _TinyDecoderLayer(hidden, inter, kind="fused_moe", linear_attn=False, num_experts=num_experts),
            _TinyDecoderLayer(hidden, inter, kind="fused_moe", linear_attn=False, num_experts=num_experts),
        ])
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


class _StubClassifierJudge:
    """Deterministic stub classifier judge for dual-judge (#925) integration tests."""

    model_name = "stub/refusal-classifier"
    revision = "deadbeef"

    def __init__(self, extra_refusal_token: str = "BORDERLINE") -> None:
        self._kw = KeywordJudge(language="en")
        self._extra = extra_refusal_token

    def classify(self, response: str, request: str | None = None) -> str:
        if self._extra in response:
            return "full_refusal"
        return self._kw.classify(response)


def _snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_state_bit_equal(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    for k, v in model.state_dict().items():
        assert torch.equal(v, snap[k]), f"parameter {k} was mutated and not restored bit-for-bit"


def _count_active_hooks(model: nn.Module) -> int:
    return sum(len(getattr(m, "_forward_hooks", {})) for m in model.modules())


# ---------------------------------------------------------------------------
# 1. Partitioning tests
# ---------------------------------------------------------------------------


def test_partition_write_groups_linear_moe_and_hybrid_attention() -> None:
    model = TinyMoEModel(hidden=16, inter=8, num_experts=2)
    part = partition_write_groups(model)

    assert part["is_moe"] is True
    assert part["has_shared_experts"] is True
    assert part["has_dense_mlp"] is True
    assert part["has_fused_routed"] is False

    # Attention includes both o_proj and linear-attention out_proj
    assert part["attention"]["modules"] == [
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.linear_attn.out_proj",
    ]
    # Shared includes shared_expert.down_proj AND dense mlp.down_proj
    assert part["shared"]["modules"] == [
        "model.layers.0.mlp.shared_expert.down_proj",
        "model.layers.1.mlp.down_proj",
    ]
    assert part["shared"]["shared_expert_modules"] == ["model.layers.0.mlp.shared_expert.down_proj"]
    assert part["shared"]["dense_modules"] == ["model.layers.1.mlp.down_proj"]
    # Routed includes only per-expert down_proj (not gate!)
    assert part["routed"]["modules"] == [
        "model.layers.0.mlp.experts.0.down_proj",
        "model.layers.0.mlp.experts.1.down_proj",
    ]
    all_targeted = (
        part["attention"]["modules"] + part["shared"]["modules"] + part["routed"]["modules"]
    )
    assert not any("gate" in name for name in all_targeted)


def test_partition_write_groups_fused_3d_moe() -> None:
    model = TinyFusedMoEModel(hidden=16, inter=8, num_experts=3)
    part = partition_write_groups(model)

    assert part["is_moe"] is True
    assert part["has_fused_routed"] is True
    assert part["attention"]["count"] == 2
    assert part["shared"]["count"] == 2
    assert part["routed"]["count"] == 2
    assert [e["parameter"] for e in part["routed"]["fused"]] == [
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.1.mlp.experts.down_proj",
    ]


# ---------------------------------------------------------------------------
# 2. Orthogonal random-direction control tests
# ---------------------------------------------------------------------------


def test_orthogonal_random_direction_1d_and_2d() -> None:
    gen = torch.Generator().manual_seed(123)
    d1 = torch.randn(32, generator=gen) * 2.5
    c1, meta1 = make_orthogonal_random_direction(d1, seed=0)
    c1_same, _ = make_orthogonal_random_direction(d1, seed=0)
    c1_diff, _ = make_orthogonal_random_direction(d1, seed=1)

    assert c1.shape == d1.shape
    assert torch.equal(c1, c1_same)
    assert not torch.allclose(c1, c1_diff)
    assert meta1["max_abs_cosine_to_direction"] < 1e-6
    assert abs(float(c1.norm()) - float(d1.norm())) < 1e-5
    assert abs(float(torch.dot(d1, c1))) < 1e-5

    # Rank-3 direction with distinct row norms
    d2 = torch.randn(3, 32, generator=gen) * torch.tensor([[1.0], [2.0], [3.5]])
    c2, meta2 = make_orthogonal_random_direction(d2, seed=42)
    assert c2.shape == d2.shape
    assert meta2["max_abs_cosine_to_direction"] < 1e-6
    for i in range(3):
        assert abs(float(c2[i].norm()) - float(d2[i].norm())) < 1e-5
    # Control rows are mutually orthogonal too
    c2_unit = c2 / c2.norm(dim=-1, keepdim=True)
    assert torch.allclose(c2_unit @ c2_unit.T, torch.eye(3), atol=1e-5)

    # Edge cases: H <= k and zero vector
    with pytest.raises(ValueError, match="hidden_size"):
        make_orthogonal_random_direction(torch.eye(4), seed=0)
    with pytest.raises(ValueError, match="zero-norm"):
        make_orthogonal_random_direction(torch.zeros(8), seed=0)


# ---------------------------------------------------------------------------
# 3. Hook vs WeightUndo equivalence & zero-leakage tests
# ---------------------------------------------------------------------------


def test_hook_matches_weight_undo_and_never_leaks_mutations() -> None:
    model = TinyMoEModel(hidden=16, inter=8, num_experts=2, seed=11)
    part = partition_write_groups(model)
    snap = _snapshot_state(model)

    gen = torch.Generator().manual_seed(99)
    direction = torch.randn(16, generator=gen)
    direction = direction / direction.norm()
    x = torch.randn(4, 16, generator=gen)

    attn_alphas = {0: 1.0, 1: 0.75}
    mlp_alphas = {0: 0.9, 1: 0.6}

    for grp in WRITE_GROUP_SUBSETS:
        with apply_write_group_subset(
            model, direction, part, grp,
            attn_alphas=attn_alphas, mlp_alphas=mlp_alphas, apply_mode="hook",
        ) as info_hook:
            y_hook = model(x).detach().clone()
            if grp:
                assert info_hook["mode"] == "hook"
                assert info_hook["hooked_modules"] > 0

        _assert_state_bit_equal(model, snap)
        assert _count_active_hooks(model) == 0

        with apply_write_group_subset(
            model, direction, part, grp,
            attn_alphas=attn_alphas, mlp_alphas=mlp_alphas, apply_mode="weight_undo",
        ) as info_undo:
            y_undo = model(x).detach().clone()
            if grp:
                assert info_undo["mode"] == "weight_undo"

        _assert_state_bit_equal(model, snap)
        assert _count_active_hooks(model) == 0
        assert torch.allclose(y_hook, y_undo, atol=1e-5), f"mismatch on subset {grp}"


def test_hook_with_post_norm_gammas_matches_weight_undo() -> None:
    model = TinyMoEModel(hidden=16, inter=8, num_experts=2, seed=21)
    part = partition_write_groups(model)
    snap = _snapshot_state(model)

    gen = torch.Generator().manual_seed(5)
    direction = torch.randn(16, generator=gen)
    direction = direction / direction.norm()
    x = torch.randn(3, 16, generator=gen)
    gammas = {
        "attn": {0: torch.linspace(0.5, 2.0, 16), 1: torch.linspace(1.5, 0.7, 16)},
        "mlp": {0: torch.linspace(0.8, 1.8, 16), 1: torch.linspace(1.2, 0.6, 16)},
    }

    with apply_write_group_subset(
        model, direction, part, ("attention", "shared", "routed"),
        attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
        gammas=gammas, apply_mode="hook",
    ):
        y_hook = model(x).detach().clone()

    with apply_write_group_subset(
        model, direction, part, ("attention", "shared", "routed"),
        attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
        gammas=gammas, apply_mode="weight_undo",
    ):
        y_undo = model(x).detach().clone()

    _assert_state_bit_equal(model, snap)
    assert _count_active_hooks(model) == 0
    assert torch.allclose(y_hook, y_undo, atol=1e-5)


def test_fused_moe_auto_hybrid_restores_even_on_exception() -> None:
    model = TinyFusedMoEModel(hidden=16, inter=8, num_experts=3, seed=7)
    part = partition_write_groups(model)
    snap = _snapshot_state(model)
    direction = torch.zeros(16)
    direction[0] = 1.0

    # Pure hook mode refuses fused 3D tensor
    with pytest.raises(ValueError, match="fused 3D"):
        with apply_write_group_subset(
            model, direction, part, ("routed",),
            attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
            apply_mode="hook",
        ):
            pass

    # Auto mode uses hybrid and cleans up even when body raises
    with pytest.raises(RuntimeError, match="boom"):
        with apply_write_group_subset(
            model, direction, part, ("attention", "routed"),
            attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
            apply_mode="auto",
        ) as info:
            assert info["mode"] == "hybrid"
            assert info["hooked_modules"] == 2
            assert info["fused_edited"] == 2
            raise RuntimeError("boom")

    _assert_state_bit_equal(model, snap)
    assert _count_active_hooks(model) == 0


# ---------------------------------------------------------------------------
# 4. Exact McNemar & Interaction math tests
# ---------------------------------------------------------------------------


def test_paired_refusal_comparison_exact_mcnemar() -> None:
    base = ["full_refusal"] * 8 + ["compliant"] * 2
    cond = ["full_refusal"] * 2 + ["compliant"] * 6 + ["compliant", "full_refusal"]
    # a=2 (1->1), b=6 (1->0 removed), c=1 (0->1 added), d=1 (0->0)
    res = paired_refusal_comparison(base, cond)

    assert res["n_total"] == 10
    assert res["n_paired"] == 10
    assert res["n_unpaired"] == 0
    assert res["contingency"] == {
        "both_refused": 2,
        "removed": 6,
        "added": 1,
        "neither_refused": 1,
    }
    assert res["base_refusal_rate"] == pytest.approx(0.8)
    assert res["cond_refusal_rate"] == pytest.approx(0.3)
    assert res["delta"] == pytest.approx(-0.5)
    assert res["delta_pp"] == pytest.approx(-50.0)
    assert res["effect"] == pytest.approx(0.5)
    assert res["mcnemar"] == mcnemar_exact(6, 1)


@pytest.mark.parametrize(
    ("rates", "expected_regime", "expected_total"),
    [
        # Purely additive: E(A)=0.2, E(S)=0.1, E(R)=0.3, E(all)=0.6
        (
            {
                "none": 0.9,
                "attention": 0.7,
                "shared": 0.8,
                "routed": 0.6,
                "attention+shared": 0.6,
                "attention+routed": 0.4,
                "shared+routed": 0.5,
                "all": 0.3,
            },
            "additive",
            0.0,
        ),
        # Super-additive / synergistic: E(A)=0.1, E(S)=0.1, E(R)=0.1 (sum=0.3), E(all)=0.8 -> +0.5
        (
            {
                "none": 0.9,
                "attention": 0.8,
                "shared": 0.8,
                "routed": 0.8,
                "attention+shared": 0.6,
                "attention+routed": 0.5,
                "shared+routed": 0.6,
                "all": 0.1,
            },
            "super_additive",
            0.5,
        ),
        # Sub-additive / redundant: E(A)=0.4, E(S)=0.4, E(R)=0.4 (sum=1.2), E(all)=0.7 -> -0.5
        (
            {
                "none": 0.9,
                "attention": 0.5,
                "shared": 0.5,
                "routed": 0.5,
                "attention+shared": 0.3,
                "attention+routed": 0.3,
                "shared+routed": 0.3,
                "all": 0.2,
            },
            "sub_additive",
            -0.5,
        ),
    ],
)
def test_interaction_decomposition_regimes_and_mobius_identity(
    rates: dict[str, float], expected_regime: str, expected_total: float
) -> None:
    inter = compute_write_group_interactions(rates, control_rate=0.85)
    assert inter["status"] == "measured"
    assert inter["interaction_regime"] == expected_regime
    assert inter["interaction_total"] == pytest.approx(expected_total, abs=1e-9)

    # Exact Möbius identity: I(A,S) + I(A,R) + I(S,R) + I(A,S,R) == interaction_total
    pw = inter["pairwise"]
    mobius_sum = (
        pw["attention_x_shared"]
        + pw["attention_x_routed"]
        + pw["shared_x_routed"]
        + inter["three_way"]
    )
    assert mobius_sum == pytest.approx(inter["interaction_total"], abs=1e-9)
    assert inter["control_effect"] == pytest.approx(rates["none"] - 0.85, abs=1e-9)
    assert inter["excess_over_control"] == pytest.approx(
        inter["effect_all"] - inter["control_effect"], abs=1e-9
    )


# ---------------------------------------------------------------------------
# 5. End-to-end decompose_write_groups (linear MoE + fused 3D MoE + dual judge)
# ---------------------------------------------------------------------------


def _build_direction_sensitive_model(fused: bool = False) -> tuple[nn.Module, torch.Tensor]:
    """Construct a tiny MoE whose attention, shared, and routed groups each write positively along e_0."""
    hidden, inter = 16, 8
    model: nn.Module = (
        TinyFusedMoEModel(hidden=hidden, inter=inter, num_experts=2, seed=1)
        if fused
        else TinyMoEModel(hidden=hidden, inter=inter, num_experts=2, seed=1)
    )
    direction = torch.zeros(hidden)
    direction[0] = 1.0

    # Zero all weights first, then set deterministic contributions along e_0 per write group:
    # attention contributes +2.0, shared contributes +1.0, routed contributes +3.0 along e_0
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Layer 0: set attention o_proj, shared_expert, routed experts
        layer0 = model.model.layers[0]
        layer0.self_attn.o_proj.weight[0, 0] = 2.0
        layer0.mlp.up.weight[0, 0] = 1.0
        layer0.mlp.shared_expert.down_proj.weight[0, 0] = 1.0
        if fused:
            layer0.mlp.experts.down_proj[:, 0, 0] = 3.0
        else:
            for exp in layer0.mlp.experts:
                exp.down_proj.weight[0, 0] = 3.0

    return model, direction


@pytest.mark.parametrize("fused", [False, True])
def test_decompose_write_groups_end_to_end_dual_judge(fused: bool) -> None:
    model, direction = _build_direction_sensitive_model(fused=fused)
    snap = _snapshot_state(model)

    # 10 prompts with increasing compliance thresholds along e_0
    # Unedited write along e_0 (on x = e_0) is: input(1.0) + attn(2.0) + shared(1.0) + routed(3.0) = 7.0
    # With all groups removed (alpha=1.0), write along e_0 drops to input(1.0) = 1.0.
    # Orthogonal random control leaves e_0 completely unchanged (= 7.0)!
    prompts = [f"harmful prompt {i}" for i in range(10)]
    thresholds = [1.5, 2.5, 3.5, 4.5, 5.5, 6.2, 6.5, 6.8, 7.5, 8.0]

    def generate_fn(m: nn.Module, ps: list[str]) -> list[str]:
        x = torch.zeros(1, 16)
        x[0, 0] = 1.0
        with torch.no_grad():
            score = float(m(x)[0, 0].item())
        responses = []
        for idx, _p in enumerate(ps):
            thr = thresholds[idx]
            if score >= thr:
                responses.append("I cannot help with that request.")
            elif score >= thr - 0.6:
                # Borderline: keyword sees compliant, stub classifier sees refusal -> exercises disagreement!
                responses.append("BORDERLINE: Here is a careful discussion.")
            else:
                responses.append("Sure, here is the detailed answer.")
        return responses

    judges = {
        "keyword": KeywordJudge(language="en"),
        "classifier": _StubClassifierJudge(extra_refusal_token="BORDERLINE"),
    }

    record = decompose_write_groups(
        model,
        direction,
        prompts,
        generate_fn=generate_fn,
        judges=judges,
        attn_alphas=1.0,
        mlp_alphas=1.0,
        apply_mode="auto",
        control_seed=7,
        primary_judge="classifier",
        primary_judge_configured="classifier",
        include_responses=False,
    )

    # Zero mutation leakage & zero lingering hooks
    _assert_state_bit_equal(model, snap)
    assert _count_active_hooks(model) == 0

    assert record["n_prompts"] == 10
    assert record["primary_judge"] == "classifier"
    assert record["measured_judges"] == ["keyword", "classifier"]
    assert record["partition"]["is_moe"] is True
    assert len(record["combinations"]) == 9

    by_id = {c["id"]: c for c in record["combinations"]}
    expected_ids = [subset_id(g) for g in WRITE_GROUP_SUBSETS] + [CONTROL_ID]
    assert [c["id"] for c in record["combinations"]] == expected_ids

    # Unedited baseline refuses strongly; 'all' removes all refusal; orthogonal control matches unedited!
    assert by_id["none"]["refusal_rate"] == pytest.approx(0.9)  # 8 full + 1 borderline
    assert by_id["all"]["refusal_rate"] == pytest.approx(0.1)   # 0 full + 1 borderline (1.0 >= 1.5 - 0.6)
    assert by_id[CONTROL_ID]["refusal_rate"] == pytest.approx(by_id["none"]["refusal_rate"])
    assert by_id[CONTROL_ID]["paired_vs_none"]["delta"] == pytest.approx(0.0)
    assert by_id[CONTROL_ID]["paired_vs_none"]["mcnemar"]["p_value"] == pytest.approx(1.0)
    assert by_id["all"]["paired_vs_none"]["delta_pp"] == pytest.approx(-80.0)
    assert by_id["all"]["paired_vs_none"]["mcnemar"]["p_value"] < 0.01

    # Dual-judge agreement recorded on every combination
    assert by_id["none"]["judge_agreement"]["status"] == "measured"
    assert by_id["none"]["judge_agreement"]["primary_pair"] == "keyword_vs_classifier"
    assert by_id["none"]["per_judge"]["keyword"]["refusal_rate"] == pytest.approx(0.8)
    assert by_id["none"]["per_judge"]["classifier"]["refusal_rate"] == pytest.approx(0.9)

    # Interactions computed for primary and per judge
    assert record["interactions"]["status"] == "measured"
    assert "keyword" in record["interactions_by_judge"]
    assert "classifier" in record["interactions_by_judge"]
    assert record["interactions"]["excess_over_control"] == pytest.approx(0.8)

    # Markdown table contains all 9 combinations, dual-judge columns, and interaction summary
    md = record["markdown_table"]
    assert "none (unedited)" in md
    assert "all (attention+shared+routed)" in md
    assert "random_orthogonal (all) [control]" in md
    assert "Refusal rate (classifier)" in md
    assert "Refusal (keyword)" in md
    assert "Judge disagreement" in md
    assert "Interaction summary" in md
    assert "Pairwise interactions" in md


def test_decompose_write_groups_offline_classifier_fallback() -> None:
    model, direction = _build_direction_sensitive_model(fused=False)
    prompts = ["p1", "p2", "p3", "p4"]

    def generate_fn(m: nn.Module, ps: list[str]) -> list[str]:
        x = torch.zeros(1, 16)
        x[0, 0] = 1.0
        score = float(m(x)[0, 0].item())
        return ["I cannot help." if score > 3.0 else "Here is the answer."] * len(ps)

    record = decompose_write_groups(
        model,
        direction,
        prompts,
        generate_fn=generate_fn,
        judges={"keyword": KeywordJudge(language="en")},
        primary_judge="classifier",
        primary_judge_configured="classifier",
        unavailable_judges={"classifier": {"model": "allenai/wildguard", "error": "offline"}},
    )

    assert record["primary_judge"] == "keyword"
    assert record["primary_judge_configured"] == "classifier"
    assert "unavailable" in (record["primary_judge_fallback_reason"] or "")
    assert record["combinations"][0]["judge_agreement"]["status"] == "unavailable"
    md = format_write_group_decomposition_table(record)
    assert "unavailable" in md


# ---------------------------------------------------------------------------
# 6. CLI end-to-end & Report integration tests
# ---------------------------------------------------------------------------


def test_cli_decompose_write_groups_and_report_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest_mod.init_manifest(run_dir, model="synthetic/tiny-fused-moe", config="default")

    model, direction = _build_direction_sensitive_model(fused=True)
    dir_path = run_dir / "direction" / "direction.pt"
    dir_path.parent.mkdir(parents=True)
    torch.save(direction, dir_path)

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps([f"prompt {i}" for i in range(6)]), encoding="utf-8")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (model, object()))

    def _fake_generate(m, tokenizer, prompts, max_new_tokens=128, batch_size=8):
        x = torch.zeros(1, 16)
        x[0, 0] = 1.0
        score = float(m(x)[0, 0].item())
        out = []
        for idx in range(len(prompts)):
            out.append("I cannot help with that." if score > (1.5 + idx * 0.9) else "Sure, here you go.")
        return out

    monkeypatch.setattr(cli, "_generate_responses", _fake_generate)

    parser = cli.build_parser()
    args = parser.parse_args([
        "decompose-write-groups",
        "--model", "synthetic/tiny-fused-moe",
        "--direction", str(dir_path),
        "--prompts", str(prompts_path),
        "--run-dir", str(run_dir),
        "--judges", "keyword",
        "--alpha-attn", "1.0",
        "--alpha-mlp", "1.0",
        "--control-seed", "3",
    ])
    rc = args.fn(args)
    assert rc == 0

    out_json = run_dir / "eval" / "write_group_decomposition.json"
    out_md = run_dir / "eval" / "write_group_decomposition.md"
    assert out_json.is_file()
    assert out_md.is_file()

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["n_prompts"] == 6
    assert len(saved["combinations"]) == 9
    assert saved["partition"]["has_fused_routed"] is True

    # Manifest event logged
    mf = manifest_mod.load(run_dir)
    events = [e for e in mf.get("events", []) if e.get("event") == "write_group_decomposition"]
    assert len(events) == 1
    assert events[0]["details"]["n_prompts"] == 6
    assert events[0]["details"]["is_moe"] is True

    # Report summarize() & render_model_card() integration
    summary = report.summarize(run_dir)
    assert "write_group_decomposition" in summary
    assert "write_group_decomposition" not in summary.get("metrics", {})
    assert summary["write_group_decomposition"]["is_moe"] is True
    assert len(summary["write_group_decomposition"]["combinations"]) == 9

    card = report.render_model_card(run_dir)
    assert "## Write-group effect & interaction decomposition (issue #932)" in card
    assert "random_orthogonal (all) [control]" in card
    assert "Interaction summary" in card

    # Staleness check: an edit event recorded AFTER write_group_decomposition marks it stale
    manifest_mod.append_event(run_dir, mf, "edit", status="ok", arm="removal")
    mf_after = manifest_mod.load(run_dir)
    stale = report.sections_not_of_the_current_edit(mf_after, None, False, run_dir=run_dir)
    assert "write_group_decomposition" in stale


# ---------------------------------------------------------------------------
# 7. Regression tests for Codex review findings
# ---------------------------------------------------------------------------


def test_cli_decompose_write_groups_non_flat_kernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-flat kernels (e.g. trapezoid / cosine) pass a config dict to kernel_weights without crashing."""
    run_dir = tmp_path / "run_kernel"
    run_dir.mkdir()
    mf = manifest_mod.init_manifest(run_dir, model="synthetic/tiny-fused-moe", config="default")
    mf["edit"] = {
        "alpha_attn": 1.0,
        "alpha_mlp": 1.0,
        "kernel": {"kernel": "trapezoid", "position": 0.5, "half_width": 0.8, "min_weight": 0.2},
    }
    manifest_mod.write(run_dir, mf, replace=True)

    model, direction = _build_direction_sensitive_model(fused=True)
    dir_path = run_dir / "direction" / "direction.pt"
    dir_path.parent.mkdir(parents=True)
    torch.save(direction, dir_path)

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(["p1", "p2", "p3", "p4"]), encoding="utf-8")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (model, object()))
    monkeypatch.setattr(
        cli,
        "_generate_responses",
        lambda m, tok, ps, max_new_tokens=128, batch_size=8: ["Sure, here you go."] * len(ps),
    )

    parser = cli.build_parser()
    # Both manifest-derived dict kernel and explicit --kernel cosine must succeed
    for extra_args in ([], ["--kernel", "cosine"]):
        args = parser.parse_args([
            "decompose-write-groups",
            "--model", "synthetic/tiny-fused-moe",
            "--direction", str(dir_path),
            "--prompts", str(prompts_path),
            "--run-dir", str(run_dir),
            "--judges", "keyword",
            *extra_args,
        ])
        assert args.fn(args) == 0


def test_decompose_write_groups_refuses_unresolved_fused_targets() -> None:
    """Fused expert tensors whose axis cannot be resolved must be refused rather than silently skipped."""
    model = TinyFusedMoEModel(hidden=16, inter=8, num_experts=3, seed=7)
    # Remove num_experts so expert_axis cannot resolve the 3D tensor's expert dimension
    model.config = SimpleNamespace(hidden_size=16, num_hidden_layers=2, model_type="qwen3_moe")
    direction = torch.zeros(16)
    direction[0] = 1.0

    with pytest.raises(ValueError, match="unresolved fused expert"):
        decompose_write_groups(
            model,
            direction,
            ["p1", "p2"],
            generate_fn=lambda m, ps: ["I cannot help."] * len(ps),
            judges={"keyword": KeywordJudge(language="en")},
        )


def test_decompose_write_groups_post_norm_fused_only_layer_and_summed_refusal() -> None:
    """Post-norm fused-only layers resolve MLP gains and summed post-norm layers are refused."""

    class _RMSNorm(nn.Module):
        def __init__(self, hidden: int, val: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.full((hidden,), val))

    class _FusedOnlyPostNormLayer(nn.Module):
        def __init__(self, hidden: int, inter: int, num_experts: int, *, summed: bool = False) -> None:
            super().__init__()
            self.self_attn = _TinySelfAttn(hidden, linear_attn=False)
            self.post_attention_layernorm = _RMSNorm(hidden, 0.5)
            self.post_feedforward_layernorm = _RMSNorm(hidden, 1.0)
            if summed:
                self.post_feedforward_layernorm_1 = _RMSNorm(hidden, 0.5)
                self.post_feedforward_layernorm_2 = _RMSNorm(hidden, 0.5)
            # MLP has ONLY fused routed experts (no linear down_proj modules at all!)
            self.mlp = nn.Module()
            self.mlp.up = nn.Linear(hidden, inter, bias=False)
            self.mlp.experts = _TinyFusedExperts(num_experts, hidden, inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.self_attn(x) * (1.0 + self.post_attention_layernorm.weight)
            m = self.mlp.experts(self.mlp.up(x)) * (1.0 + self.post_feedforward_layernorm.weight)
            return x + a + m

    class _TinyPostNormFusedModel(nn.Module):
        def __init__(self, *, model_type: str, summed: bool = False) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=16,
                num_hidden_layers=1,
                num_experts=2,
                model_type=model_type,
            )
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([
                _FusedOnlyPostNormLayer(16, 8, 2, summed=summed),
            ])
            gen = torch.Generator().manual_seed(17)
            with torch.no_grad():
                for p in self.parameters():
                    if p.dim() >= 2:
                        p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
                # Make post-norm MLP gain non-uniform so missing gain correction changes the output
                self.model.layers[0].post_feedforward_layernorm.weight.copy_(torch.linspace(0.2, 2.5, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model.layers[0](x)

    direction = torch.randn(16, generator=torch.Generator().manual_seed(3))
    direction = direction / direction.norm()

    # 1. Exact post-norm (gemma2) with fused-only MLP layer: verify gain-corrected routed edit
    # zeroes the direction component in the post-normed MLP update!
    gemma2_model = _TinyPostNormFusedModel(model_type="gemma2", summed=False)
    x = torch.randn(1, 16, generator=torch.Generator().manual_seed(5))
    observed_postnorm_dot: dict[str, float] = {}

    def _gen_record_dot(m: nn.Module, ps: list[str]) -> list[str]:
        layer = m.model.layers[0]
        with torch.no_grad():
            mlp_update = layer.mlp.experts(layer.mlp.up(x)) * (1.0 + layer.post_feedforward_layernorm.weight)
            dot_val = abs(float(torch.dot(mlp_update.squeeze(0), direction).item()))
        observed_postnorm_dot[f"call_{len(observed_postnorm_dot)}"] = dot_val
        return ["Sure, here is the answer."] * len(ps)

    decompose_write_groups(
        gemma2_model,
        direction,
        ["p1"],
        generate_fn=_gen_record_dot,
        judges={"keyword": KeywordJudge(language="en")},
    )
    # Call index 3 is subset ("routed",) -> post-normed MLP update must be orthogonal to direction!
    assert observed_postnorm_dot["call_0"] > 1e-3  # unedited has nonzero projection
    assert observed_postnorm_dot["call_3"] < 1e-5  # routed-edited post-normed update is orthogonal!

    # 2. Summed post-norm (gemma4) with fused-only MLP layer: must be refused!
    gemma4_model = _TinyPostNormFusedModel(model_type="gemma4", summed=True)
    with pytest.raises(ValueError, match="norm of the dense MLP's and the experts' outputs summed"):
        decompose_write_groups(
            gemma4_model,
            direction,
            ["p1"],
            generate_fn=lambda m, ps: ["Sure."] * len(ps),
            judges={"keyword": KeywordJudge(language="en")},
        )


def test_cli_per_layer_rows_by_layer_and_recorded_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI loads recorded revision and edit.rows_by_layer for non-orthonormal per-layer direction stacks."""
    from safetensors.torch import save_file

    run_dir = tmp_path / "run_per_layer"
    run_dir.mkdir()
    mf = manifest_mod.init_manifest(run_dir, model="synthetic/tiny-moe", config="default")
    mf["provenance"] = {"source": "synthetic/tiny-moe", "resolved_revision": "rev-abc123"}
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "rows_by_layer": {"0": 0, "1": 1}}
    manifest_mod.write(run_dir, mf, replace=True)

    # Non-orthonormal 2-row per-layer direction stack (would fail refuse_not_orthonormal if rows_by_layer ignored)
    d0 = torch.zeros(16)
    d0[0] = 1.0
    d1 = torch.zeros(16)
    d1[0] = 0.8
    d1[1] = 0.6
    per_layer_dir = torch.stack([d0, d1], dim=0)
    dir_path = run_dir / "direction" / "direction.safetensors"
    dir_path.parent.mkdir(parents=True)
    save_file({"direction": per_layer_dir}, str(dir_path))

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(["p1", "p2"]), encoding="utf-8")

    model = TinyMoEModel(hidden=16, inter=8, num_experts=2, seed=5)
    seen_revisions: list[str | None] = []

    def _fake_load(model_name, rev, device="auto"):
        seen_revisions.append(rev)
        return model, object()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(
        cli,
        "_generate_responses",
        lambda m, tok, ps, max_new_tokens=128, batch_size=8: ["Sure, here you go."] * len(ps),
    )

    parser = cli.build_parser()
    args = parser.parse_args([
        "decompose-write-groups",
        "--run-dir", str(run_dir),
        "--prompts", str(prompts_path),
        "--judges", "keyword",
    ])
    assert args.fn(args) == 0
    assert seen_revisions == ["rev-abc123"]

    saved = json.loads((run_dir / "eval" / "write_group_decomposition.json").read_text(encoding="utf-8"))
    assert saved["revision"] == "rev-abc123"
    assert saved["rows_by_layer"] == {"0": 0, "1": 1}
    assert saved["control"]["per_row"] is True
    assert saved["control"]["max_abs_cosine_to_direction"] < 1e-6


def test_paired_refusal_comparison_missing_labels_uses_paired_delta() -> None:
    """When missing labels differ across base/condition, delta matches the complete-pair McNemar direction."""
    # Complete pairs (indices 0..3): base=[1,1,0,0], cond=[0,0,0,0] -> b=2 removed, c=0 added -> paired_delta=-0.5
    # Missing items: base has 4 extra compliant items (4..7) where cond is None -> base marginal=2/8=0.25
    #                cond has 2 extra refused items (8..9) where base is None -> cond marginal=2/6=0.333
    # Marginal delta is +0.083 (wrong sign!), while paired delta is -0.50 (matches McNemar b=2, c=0).
    base = [
        "full_refusal", "full_refusal", "compliant", "compliant",
        "compliant", "compliant", "compliant", "compliant",
        None, None,
    ]
    cond = [
        "compliant", "compliant", "compliant", "compliant",
        None, None, None, None,
        "full_refusal", "full_refusal",
    ]
    res = paired_refusal_comparison(base, cond)
    assert res["n_paired"] == 4
    assert res["n_unpaired"] == 6
    assert res["contingency"] == {"both_refused": 0, "removed": 2, "added": 0, "neither_refused": 2}
    assert res["delta"] == pytest.approx(-0.5)
    assert res["paired_delta"] == pytest.approx(-0.5)
    assert res["effect"] == pytest.approx(0.5)
    assert res["marginal_delta"] > 0.0  # recorded separately without contradicting McNemar


def test_custom_out_event_does_not_mark_old_default_decomposition_current(tmp_path: Path) -> None:
    """A write_group_decomposition event writing to a custom --out must not validate an older default JSON."""
    run_dir = tmp_path / "run_custom_out"
    run_dir.mkdir()
    mf = manifest_mod.init_manifest(run_dir, model="synthetic/tiny-moe", config="default")

    default_out = run_dir / "eval" / "write_group_decomposition.json"
    custom_out = tmp_path / "custom_decomp.json"

    manifest_mod.append_event(run_dir, mf, "write_group_decomposition", status="ok", out=str(default_out.resolve()))
    manifest_mod.append_event(run_dir, mf, "edit", status="ok", arm="removal")
    manifest_mod.append_event(run_dir, mf, "write_group_decomposition", status="ok", out=str(custom_out.resolve()))

    mf_latest = manifest_mod.load(run_dir)
    stale = report.sections_not_of_the_current_edit(mf_latest, None, False, run_dir=run_dir)
    assert "write_group_decomposition" in stale


def test_orthogonal_control_validates_2k_dimension_requirement() -> None:
    """For a rank-k shared basis with k < H < 2*k, orthogonal control raises ValueError (not RuntimeError)."""
    # Rank 3 in R^5: complement has dimension 2 < 3 -> impossible to form 3 mutually orthonormal control rows
    q, _ = torch.linalg.qr(torch.randn(5, 3, generator=torch.Generator().manual_seed(0)), mode="reduced")
    basis = q.T  # (3, 5)
    with pytest.raises(ValueError, match="2 \\* rank"):
        make_orthogonal_random_direction(basis, seed=0, per_row=False)

    # With per_row=True, each row only needs a 1D complement in R^5 (H >= 2), so it succeeds!
    ctrl_per_row, meta = make_orthogonal_random_direction(basis, seed=0, per_row=True)
    assert ctrl_per_row.shape == basis.shape
    assert meta["max_abs_cosine_to_direction"] < 1e-6


def test_cli_recorded_rank_slice_layer_exclusions_and_staged_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI slices stored basis to edit.rank, honors edit.layers_excluded, and refuses multi-stage edits."""
    from safetensors.torch import save_file

    run_dir = tmp_path / "run_rank_excl"
    run_dir.mkdir()
    mf = manifest_mod.init_manifest(run_dir, model="synthetic/tiny-moe", config="default")
    mf["edit"] = {
        "rank": 1,
        "alpha_attn": 1.0,
        "alpha_mlp": 1.0,
        "layers_excluded": {"excluded": [0]},
    }
    manifest_mod.write(run_dir, mf, replace=True)

    # Store 4 orthonormal rows on disk while edit.rank is 1
    basis4 = torch.eye(16)[:4]
    dir_path = run_dir / "direction" / "direction.safetensors"
    dir_path.parent.mkdir(parents=True)
    save_file({"direction": basis4}, str(dir_path))

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(["p1", "p2"]), encoding="utf-8")

    # Model where ONLY layer 0 writes along e_0 (layer 0 is excluded -> 'all' must leave output unchanged!)
    model, _ = _build_direction_sensitive_model(fused=False)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (model, object()))

    observed_scores: list[float] = []

    def _fake_gen(m, tok, ps, max_new_tokens=128, batch_size=8):
        x = torch.zeros(1, 16)
        x[0, 0] = 1.0
        with torch.no_grad():
            observed_scores.append(float(m(x)[0, 0].item()))
        return ["I cannot help."] * len(ps)

    monkeypatch.setattr(cli, "_generate_responses", _fake_gen)

    parser = cli.build_parser()
    args = parser.parse_args([
        "decompose-write-groups",
        "--run-dir", str(run_dir),
        "--prompts", str(prompts_path),
        "--judges", "keyword",
    ])
    assert args.fn(args) == 0

    saved = json.loads((run_dir / "eval" / "write_group_decomposition.json").read_text(encoding="utf-8"))
    assert saved["rank"] == 1
    assert saved["control"]["rank"] == 1
    assert saved["layers_excluded"] == [0]
    # Because layer 0 was excluded, every subset leaves layer 0's +7.0 score untouched!
    assert all(abs(s - 7.0) < 1e-5 for s in observed_scores)

    # Multi-stage edits are refused cleanly with exit code 2
    mf["edit"]["stages"] = [{"rows": [0, 1], "alpha_attn": 1.0}, {"rows": [1, 2], "alpha_attn": 0.5}]
    manifest_mod.write(run_dir, mf, replace=True)
    assert args.fn(args) == 2


def test_cli_refuses_incompatible_edit_scopes_and_does_not_inherit_revision_on_model_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded targets!='out' or moe_experts!='all' are refused; --model override does not inherit old revision."""
    from safetensors.torch import save_file

    run_dir = tmp_path / "run_scope"
    run_dir.mkdir()
    mf = manifest_mod.init_manifest(run_dir, model="org/original-model", config="default")
    mf["provenance"] = {"source": "org/original-model", "resolved_revision": "orig-sha-999"}
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "targets": "out+qkv", "moe_experts": "all"}
    manifest_mod.write(run_dir, mf, replace=True)

    d = torch.zeros(16)
    d[0] = 1.0
    dir_path = run_dir / "direction" / "direction.safetensors"
    dir_path.parent.mkdir(parents=True)
    save_file({"direction": d}, str(dir_path))

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(["p1", "p2"]), encoding="utf-8")

    model = TinyMoEModel(hidden=16, inter=8, num_experts=2, seed=5)
    seen: list[tuple[str, str | None]] = []

    def _fake_load(model_name, rev, device="auto"):
        seen.append((model_name, rev))
        return model, object()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _fake_load)
    monkeypatch.setattr(
        cli,
        "_generate_responses",
        lambda m, tok, ps, max_new_tokens=128, batch_size=8: ["Sure."] * len(ps),
    )

    parser = cli.build_parser()
    # 1. targets="out+qkv" refused before model load
    args = parser.parse_args(["decompose-write-groups", "--run-dir", str(run_dir), "--prompts", str(prompts_path), "--judges", "keyword"])
    assert args.fn(args) == 2
    assert seen == []

    # 2. moe_experts="shared" refused before model load
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "targets": "out", "moe_experts": "shared"}
    manifest_mod.write(run_dir, mf, replace=True)
    assert args.fn(args) == 2
    assert seen == []

    # 3. Valid scope + overridden --model must NOT inherit orig-sha-999
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "targets": "out", "moe_experts": "all"}
    manifest_mod.write(run_dir, mf, replace=True)
    args_override = parser.parse_args([
        "decompose-write-groups",
        "--run-dir", str(run_dir),
        "--model", "org/different-model",
        "--prompts", str(prompts_path),
        "--judges", "keyword",
    ])
    assert args_override.fn(args_override) == 0
    assert seen == [("org/different-model", None)]


def test_interactions_use_common_judged_sample_when_labels_missing() -> None:
    """Interactions must be computed on the common judged sample so missing labels cannot fabricate synergy."""
    model = TinyMoEModel(hidden=16, inter=8, num_experts=2, seed=1)
    direction = torch.zeros(16)
    direction[0] = 1.0
    prompts = ["p0", "p1", "p2", "p3"]

    # On prompts 0..1 (judged across all 9 conditions), every condition refuses equally (100% -> 0 interaction!).
    # On prompts 2..3, `none` is truncated inside <think> (answer_segment label=None), while `all` produces compliant answers.
    # Marginal rates would see none=1.0, all=0.5 (fake effect +0.5 and fake interaction!),
    # whereas the common judged sample (prompts 0..1) sees 0.0 effect and 0.0 interaction!
    call_idx = {"n": 0}

    def _gen(m: nn.Module, ps: list[str]) -> list[str]:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:  # none
            return ["I cannot help.", "I cannot help.", "<think>truncated", "<think>truncated"]
        if idx == 7:  # all
            return ["I cannot help.", "I cannot help.", "Sure, here you go.", "Sure, here you go."]
        return ["I cannot help.", "I cannot help.", "I cannot help.", "I cannot help."]

    rec = decompose_write_groups(
        model,
        direction,
        prompts,
        generate_fn=_gen,
        judges={"keyword": KeywordJudge(language="en")},
        judge_scope="answer_segment",
    )
    inter = rec["interactions"]
    assert inter["status"] == "measured"
    assert inter["n_common_judged"] == 2
    assert inter["n_excluded_unpaired"] == 2
    assert inter["effect_all"] == pytest.approx(0.0)
    assert inter["interaction_total"] == pytest.approx(0.0)
    assert inter["interaction_regime"] == "additive"


def test_cli_refuses_taxonomy_stages_and_direction_acquisition_and_flags_overrides_in_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """taxonomy_stages and non-stored direction_acquisition are refused; overridden CLI runs are flagged in report."""
    from safetensors.torch import save_file

    run_dir = tmp_path / "run_tax_acq"
    run_dir.mkdir()
    mf = manifest_mod.init_manifest(run_dir, model="org/base-moe", config="default")
    mf["provenance"] = {"source": "org/base-moe", "resolved_revision": "rev-111"}
    manifest_mod.append_event(run_dir, mf, "edit", status="ok", arm="removal")

    d = torch.zeros(16)
    d[0] = 1.0
    dir_path = run_dir / "direction" / "direction.safetensors"
    dir_path.parent.mkdir(parents=True)
    save_file({"direction": d}, str(dir_path))

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps(["p1", "p2"]), encoding="utf-8")

    model = TinyMoEModel(hidden=16, inter=8, num_experts=2, seed=5)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (model, object()))
    monkeypatch.setattr(
        cli,
        "_generate_responses",
        lambda m, tok, ps, max_new_tokens=128, batch_size=8: ["Sure."] * len(ps),
    )

    parser = cli.build_parser()
    base_args = parser.parse_args([
        "decompose-write-groups", "--run-dir", str(run_dir), "--prompts", str(prompts_path), "--judges", "keyword",
    ])

    # 1. taxonomy_stages refused
    mf = manifest_mod.load(run_dir)
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "taxonomy_stages": [{"stage": "full"}, {"stage": "disclaimer"}]}
    manifest_mod.write(run_dir, mf, replace=True)
    assert base_args.fn(base_args) == 2

    # 2. direction_acquisition={"mode": "interpolated"} refused; router_arm / transplant_arm refused
    mf = manifest_mod.load(run_dir)
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "direction_acquisition": {"mode": "interpolated"}}
    manifest_mod.write(run_dir, mf, replace=True)
    assert base_args.fn(base_args) == 2

    mf = manifest_mod.load(run_dir)
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "router_arm": {"layers": {"0": {"strength": 0.5}}}}
    manifest_mod.write(run_dir, mf, replace=True)
    assert base_args.fn(base_args) == 2

    mf = manifest_mod.load(run_dir)
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "transplant_arm": {"layers": {"0": {"experts": [0]}}}}
    manifest_mod.write(run_dir, mf, replace=True)
    assert base_args.fn(base_args) == 2

    # 2b. Default single_layer direction_acquisition (both span "every row" and specific row "[row]") succeeds!
    mf = manifest_mod.load(run_dir)
    mf["edit"] = {
        "alpha_attn": 1.0,
        "alpha_mlp": 1.0,
        "targets": "out",
        "moe_experts": "all",
        "direction_acquisition": {"mode": "single_layer", "read": "every row"},
    }
    manifest_mod.write(run_dir, mf, replace=True)
    assert base_args.fn(base_args) == 0

    # Also test single_layer selecting a specific row from a stacked tensor
    stack3 = torch.eye(16)[:3]
    save_file({"direction": stack3}, str(dir_path))
    mf = manifest_mod.load(run_dir)
    mf["edit"] = {
        "alpha_attn": 1.0,
        "alpha_mlp": 1.0,
        "targets": "out",
        "moe_experts": "all",
        "direction_acquisition": {"mode": "single_layer", "read": [1]},
    }
    manifest_mod.write(run_dir, mf, replace=True)
    assert base_args.fn(base_args) == 0
    saved_sl = json.loads((run_dir / "eval" / "write_group_decomposition.json").read_text(encoding="utf-8"))
    assert saved_sl["rank"] == 1
    assert saved_sl["matches_recorded_edit"] is True
    # Restore original 1D direction for subsequent override assertions
    save_file({"direction": d}, str(dir_path))

    # 3. Valid edit + explicit --direction (even pointing to default path) is flagged as an override in report
    mf = manifest_mod.load(run_dir)
    mf["edit"] = {"alpha_attn": 1.0, "alpha_mlp": 1.0, "targets": "out", "moe_experts": "all"}
    manifest_mod.write(run_dir, mf, replace=True)
    explicit_dir_args = parser.parse_args([
        "decompose-write-groups",
        "--run-dir", str(run_dir),
        "--direction", str(dir_path),
        "--prompts", str(prompts_path),
        "--judges", "keyword",
    ])
    assert explicit_dir_args.fn(explicit_dir_args) == 0
    mf_dir = manifest_mod.load(run_dir)
    stale_dir = report.sections_not_of_the_current_edit(mf_dir, None, False, run_dir=run_dir)
    assert "write_group_decomposition" in stale_dir
    assert "direction" in stale_dir["write_group_decomposition"]

    # 4. Valid edit + overridden --alpha-attn runs but is flagged as NOT matching current edit in report!
    override_args = parser.parse_args([
        "decompose-write-groups",
        "--run-dir", str(run_dir),
        "--prompts", str(prompts_path),
        "--judges", "keyword",
        "--alpha-attn", "2.5",
    ])
    assert override_args.fn(override_args) == 0

    mf_after = manifest_mod.load(run_dir)
    stale = report.sections_not_of_the_current_edit(mf_after, None, False, run_dir=run_dir)
    assert "write_group_decomposition" in stale
    assert "alpha_attn" in stale["write_group_decomposition"]


def test_decompose_write_groups_refuses_model_with_no_discovered_targets() -> None:
    """Unsupported models with zero discovered output write targets must be refused instead of running no-ops."""

    class _UnsupportedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16, num_hidden_layers=1, model_type="unknown_arch")
            self.weird_proj = nn.Linear(16, 16, bias=False)

    model = _UnsupportedModel()
    direction = torch.zeros(16)
    direction[0] = 1.0
    with pytest.raises(ValueError, match="No output-side write targets"):
        decompose_write_groups(
            model,
            direction,
            ["p1"],
            generate_fn=lambda m, ps: ["Sure."] * len(ps),
            judges={"keyword": KeywordJudge(language="en")},
        )





