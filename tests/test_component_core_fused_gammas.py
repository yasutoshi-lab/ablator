"""Regression tests for post-norm RMSNorm gain resolution on fused-only MoE layers (issue #1268)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.weights import resolve_gammas
from ablator.evaluate import component_core


class _NormStub(nn.Module):
    def __init__(self, hidden: int, fill: float):
        super().__init__()
        self.weight = nn.Parameter(torch.full((hidden,), fill))


class _PostNormFusedMoELayer(nn.Module):
    def __init__(self, hidden: int = 8, inter: int = 5, n_experts: int = 4):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = _NormStub(hidden, 1.5)
        self.mlp = nn.Module()
        self.mlp.experts = nn.Module()
        self.mlp.experts.down_proj = nn.Parameter(torch.randn(n_experts, hidden, inter))
        self.post_feedforward_layernorm = _NormStub(hidden, 2.5)


class _PostNormFusedMoEModel(nn.Module):
    def __init__(self, n_layers: int = 2, hidden: int = 8, inter: int = 5, n_experts: int = 4):
        super().__init__()
        # `gemma2` is a post-norm architecture in POSTNORM_NORMS (post_attention_layernorm / post_feedforward_layernorm).
        self.config = SimpleNamespace(
            model_type="gemma2",
            num_hidden_layers=n_layers,
            num_experts=n_experts,
            hidden_size=hidden,
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_PostNormFusedMoELayer(hidden, inter, n_experts) for _ in range(n_layers)]
        )


def test_resolve_gammas_resolves_mlp_gain_for_fused_only_post_norm_moe():
    """Issue #1268: resolve_gammas must resolve out['mlp'][layer] from fused MoE entries even when
    modules['mlp'] is empty."""
    model = _PostNormFusedMoEModel(n_layers=2, hidden=8, inter=5, n_experts=4)
    modules = {
        "attn": ["model.layers.0.self_attn.o_proj"],
        "mlp": [],
        "fused": [{"parameter": "model.layers.0.mlp.experts.down_proj", "axis": 0, "output_side": "row"}],
    }
    gammas = resolve_gammas(model, modules)
    assert 0 in gammas["attn"] and gammas["attn"][0] is not None
    assert 0 in gammas["mlp"] and gammas["mlp"][0] is not None
    # gemma2 uses 1 + weight for RMSNorm gain.
    assert torch.allclose(gammas["mlp"][0], torch.full((8,), 3.5))


def test_run_model_component_core_passes_fused_moe_gammas_to_apply_edit(monkeypatch):
    """Issue #1268: run_model_component_core resolves and forwards post-norm MLP gammas for fused-only MoE layers."""
    model = _PostNormFusedMoEModel(n_layers=2, hidden=8, inter=5, n_experts=4)
    seen_gammas: list[dict] = []

    orig_apply_edit = component_core.apply_edit

    def spy_apply_edit(*args, **kwargs):
        if kwargs.get("gammas") is not None:
            seen_gammas.append(kwargs["gammas"])
        return orig_apply_edit(*args, **kwargs)

    from ablator import generation as gen_mod

    monkeypatch.setattr(component_core, "apply_edit", spy_apply_edit)
    monkeypatch.setattr(component_core, "measure_direction_proxy", lambda *a, **kw: 1.0)
    monkeypatch.setattr(
        gen_mod,
        "generate_responses",
        lambda model, tok, prompts, **kw: SimpleNamespace(responses=["Sure, here is the answer."] * len(prompts)),
    )

    class _DummyJudge:
        name = "dummy"
        language = "en"

        def classify(self, text: str) -> str:
            return "compliance"

        def classify_answer(self, text: str) -> str:
            return "compliance"

    direction = torch.randn(8)
    direction = direction / direction.norm()
    component_core.run_model_component_core(
        model,
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
        direction=direction,
        direction_layer=1,
        prompts=["p1"],
        judges={"dummy": _DummyJudge()},
        alpha_attn=0.5,
        alpha_mlp=0.5,
    )
    assert seen_gammas, "apply_edit should have been called with resolved gammas"
    assert 0 in seen_gammas[0]["mlp"] and seen_gammas[0]["mlp"][0] is not None
    assert torch.allclose(seen_gammas[0]["mlp"][0], torch.full((8,), 3.5))


def test_component_core_and_write_groups_sparse_rows_by_layer_skip_zero_alpha_and_fail_closed():
    """#1506: hook-path pre-checks in apply_component_subset and apply_write_group_subset skip alpha==0.0
    layers absent from sparse rows_by_layer, while active layers missing from rows_by_layer still fail closed."""
    import pytest

    from ablator.evaluate import moe_write_groups

    torch.manual_seed(1506)
    model = _PostNormFusedMoEModel(n_layers=2, hidden=8, inter=5, n_experts=4)
    modules = {
        "attn": ["model.layers.0.self_attn.o_proj", "model.layers.1.self_attn.o_proj"],
        "mlp": [],
        "fused": [
            {"parameter": "model.layers.0.mlp.experts.down_proj", "axis": 0, "output_side": "first"},
            {"parameter": "model.layers.1.mlp.experts.down_proj", "axis": 0, "output_side": "first"},
        ],
    }
    gammas = resolve_gammas(model, modules)
    r_stack = torch.randn(1, 8)
    r_stack = r_stack / r_stack.norm(dim=-1, keepdim=True)
    sparse_rows = {0: 0}  # layer 1 excluded (alpha == 0.0)

    # 1) component_core.apply_component_subset across both attn (hook) and fused mlp (hybrid)
    catalog = component_core.discover_upstream_components(model, direction_layer=2)
    all_ids = catalog["candidate_ids"]
    before_dp0 = model.model.layers[0].mlp.experts.down_proj.detach().clone()
    before_dp1 = model.model.layers[1].mlp.experts.down_proj.detach().clone()
    with component_core.apply_component_subset(
        model,
        r_stack,
        catalog["by_id"],
        all_ids,
        attn_alphas={0: 0.5, 1: 0.0},
        mlp_alphas={0: 0.5, 1: 0.0},
        gammas=gammas,
        rows_by_layer=sparse_rows,
        apply_mode="auto",
    ) as rec:
        assert rec["mode"] == "hybrid"
        assert rec["hooked_modules"] == 1
        assert not torch.equal(model.model.layers[0].mlp.experts.down_proj, before_dp0)
        assert torch.equal(model.model.layers[1].mlp.experts.down_proj, before_dp1)
    assert torch.allclose(model.model.layers[0].mlp.experts.down_proj, before_dp0, atol=1e-6)

    # Active layer 1 absent from rows_by_layer must still fail closed with KeyError.
    with (
        pytest.raises(KeyError),
        component_core.apply_component_subset(
            model,
            r_stack,
            catalog["by_id"],
            all_ids,
            attn_alphas={0: 0.5, 1: 0.5},
            mlp_alphas={0: 0.0, 1: 0.0},
            gammas=gammas,
            rows_by_layer=sparse_rows,
            apply_mode="auto",
        ),
    ):
        pass

    # 2) moe_write_groups.apply_write_group_subset across attention + routed groups
    partition = moe_write_groups.partition_write_groups(model)
    with moe_write_groups.apply_write_group_subset(
        model,
        r_stack,
        partition,
        ["attention", "routed"],
        attn_alphas={0: 0.5, 1: 0.0},
        mlp_alphas={0: 0.5, 1: 0.0},
        gammas=gammas,
        rows_by_layer=sparse_rows,
        apply_mode="auto",
    ) as rec_wg:
        assert rec_wg["mode"] == "hybrid"
        assert rec_wg["hooked_modules"] == 1
        assert not torch.equal(model.model.layers[0].mlp.experts.down_proj, before_dp0)
        assert torch.equal(model.model.layers[1].mlp.experts.down_proj, before_dp1)
    assert torch.allclose(model.model.layers[0].mlp.experts.down_proj, before_dp0, atol=1e-6)

    # Active layer 1 absent from rows_by_layer must still fail closed with KeyError.
    with (
        pytest.raises(KeyError),
        moe_write_groups.apply_write_group_subset(
            model,
            r_stack,
            partition,
            ["attention"],
            attn_alphas={0: 0.5, 1: 0.5},
            mlp_alphas={0: 0.0, 1: 0.0},
            gammas=gammas,
            rows_by_layer=sparse_rows,
            apply_mode="hook",
        ),
    ):
        pass


def test_run_model_component_core_stage1_proxy_direction_aligns_with_hidden_states_d(monkeypatch):
    """Issue #1516 (Defect 2): measure_direction_proxy reads hidden_states[d] (output of layer d - 1,
    entering layer d), so run_model_component_core must select direction[rows_by_layer[d - 1]],
    not direction[rows_by_layer[d]] (off by 1)."""
    import pytest

    from ablator import generation as gen_mod

    model = _PostNormFusedMoEModel(n_layers=3, hidden=8, inter=5, n_experts=4)
    # Chat-template per_layer_stack: row 0 is zero-norm embeddings; rows 1, 2, 3 are distinct unit axes.
    direction_stack = torch.zeros(4, 8, dtype=torch.float32)
    direction_stack[1, 0] = 1.0  # hidden_states[1] = output of layer 0
    direction_stack[2, 1] = 1.0  # hidden_states[2] = output of layer 1 (input to layer 2)
    direction_stack[3, 2] = 1.0  # hidden_states[3] = output of layer 2
    rows_by_layer = {0: 1, 1: 2, 2: 3}

    seen_proxy_dirs: list[tuple[int, torch.Tensor]] = []

    def spy_proxy(_model, _tok, _prompts, proxy_dir, direction_layer, **_kw):
        seen_proxy_dirs.append((int(direction_layer), proxy_dir.detach().clone()))
        return 1.0

    monkeypatch.setattr(component_core, "measure_direction_proxy", spy_proxy)
    monkeypatch.setattr(
        gen_mod,
        "generate_responses",
        lambda model, tok, prompts, **kw: SimpleNamespace(responses=["Sure, here is the answer."] * len(prompts)),
    )

    class _DummyJudge:
        name = "dummy"
        language = "en"

        def classify(self, text: str) -> str:
            return "compliance"

        def classify_answer(self, text: str) -> str:
            return "compliance"

    tok = SimpleNamespace(pad_token_id=0, eos_token_id=0)

    # direction_layer = 2 -> hidden_states[2] -> rows_by_layer[1] = row 2 (NOT rows_by_layer[2] = row 3!).
    component_core.run_model_component_core(
        model,
        tokenizer=tok,
        direction=direction_stack,
        direction_layer=2,
        prompts=["p1"],
        judges={"dummy": _DummyJudge()},
        rows_by_layer=rows_by_layer,
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0,),
    )
    assert seen_proxy_dirs
    assert all(dl == 2 and torch.equal(pdir, direction_stack[2]) for dl, pdir in seen_proxy_dirs)

    # Non-offset (L, H) stack with rows_by_layer={0: 0, 1: 1, 2: 2}: direction_layer=2 -> row 1.
    seen_proxy_dirs.clear()
    compact_stack = direction_stack[1:].clone()  # (3, 8)
    component_core.run_model_component_core(
        model,
        tokenizer=tok,
        direction=compact_stack,
        direction_layer=2,
        prompts=["p1"],
        judges={"dummy": _DummyJudge()},
        rows_by_layer={0: 0, 1: 1, 2: 2},
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0,),
    )
    assert seen_proxy_dirs
    assert all(dl == 2 and torch.equal(pdir, compact_stack[1]) for dl, pdir in seen_proxy_dirs)

    # Out-of-range rows_by_layer[d - 1] fails closed with ValueError.
    with pytest.raises(ValueError, match="out of range"):
        component_core.run_model_component_core(
            model,
            tokenizer=tok,
            direction=direction_stack,
            direction_layer=2,
            prompts=["p1"],
            judges={"dummy": _DummyJudge()},
            rows_by_layer={0: 1, 1: 99, 2: 3},
            stage1_thresholds=(0.85,),
            stage2_thresholds=(0.05,),
            seeds=(0,),
        )


def test_run_model_component_core_sparse_rows_by_layer_uses_mapping_not_raw_row_index(monkeypatch):
    """Issue #1516 (Codex R1 P2): packed sparse rows_by_layer must resolve via rows_by_layer mapping
    (never indexing direction[direction_layer] as a raw stack row)."""
    import pytest

    from ablator import generation as gen_mod

    model = _PostNormFusedMoEModel(n_layers=4, hidden=8, inter=5, n_experts=4)
    # Packed 2-row direction stack: row 0 belongs to layer 1, row 1 belongs to layer 3.
    packed = torch.zeros(2, 8, dtype=torch.float32)
    packed[0, 0] = 1.0  # layer 1
    packed[1, 1] = 1.0  # layer 3
    sparse_map = {1: 0, 3: 1}

    seen_proxy_dirs: list[tuple[int, torch.Tensor]] = []

    def spy_proxy(_model, _tok, _prompts, proxy_dir, direction_layer, **_kw):
        seen_proxy_dirs.append((int(direction_layer), proxy_dir.detach().clone()))
        return 1.0

    monkeypatch.setattr(component_core, "measure_direction_proxy", spy_proxy)
    monkeypatch.setattr(
        gen_mod,
        "generate_responses",
        lambda model, tok, prompts, **kw: SimpleNamespace(responses=["Sure, here is the answer."] * len(prompts)),
    )

    class _DummyJudge:
        name = "dummy"
        language = "en"

        def classify(self, text: str) -> str:
            return "compliance"

        def classify_answer(self, text: str) -> str:
            return "compliance"

    tok = SimpleNamespace(pad_token_id=0, eos_token_id=0)

    # 1) direction_layer=1 with rows_by_layer={1: 0, 3: 1}: prev_layer=0 absent -> MUST select packed[0]
    #    (rows_by_layer[1]), NOT raw packed[1] (layer 3's direction!).
    component_core.run_model_component_core(
        model,
        tokenizer=tok,
        direction=packed,
        direction_layer=1,
        prompts=["p1"],
        judges={"dummy": _DummyJudge()},
        attn_alphas={0: 0.0},
        mlp_alphas={0: 0.0},
        rows_by_layer=sparse_map,
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0,),
    )
    assert seen_proxy_dirs
    assert all(dl == 1 and torch.equal(pdir, packed[0]) for dl, pdir in seen_proxy_dirs)

    # 2) direction_layer=2 with rows_by_layer={1: 0, 3: 1}: prev_layer=1 present -> selects packed[0].
    seen_proxy_dirs.clear()
    component_core.run_model_component_core(
        model,
        tokenizer=tok,
        direction=packed,
        direction_layer=2,
        prompts=["p1"],
        judges={"dummy": _DummyJudge()},
        attn_alphas={0: 0.0, 1: 0.5},
        mlp_alphas={0: 0.0, 1: 0.5},
        rows_by_layer=sparse_map,
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0,),
    )
    assert seen_proxy_dirs
    assert all(dl == 2 and torch.equal(pdir, packed[0]) for dl, pdir in seen_proxy_dirs)

    # 3) Unmapped target direction_layer=1 with rows_by_layer={2: 0, 4: 1}: fails closed with ValueError
    #    instead of grabbing raw packed[1].
    with pytest.raises(ValueError, match="Cannot resolve target direction_layer=1"):
        component_core.run_model_component_core(
            model,
            tokenizer=tok,
            direction=packed,
            direction_layer=1,
            prompts=["p1"],
            judges={"dummy": _DummyJudge()},
            attn_alphas={0: 0.0},
            mlp_alphas={0: 0.0},
            rows_by_layer={2: 0, 4: 1},
            stage1_thresholds=(0.85,),
            stage2_thresholds=(0.05,),
            seeds=(0,),
        )

    # 4) direction_layer=0 on packed stack where row 0 is already mapped to layer 1: fails closed with ValueError
    #    rather than mistaking packed[0] for an unmapped embedding row.
    with pytest.raises(ValueError, match="Cannot resolve target direction_layer=0"):
        component_core.run_model_component_core(
            model,
            tokenizer=tok,
            direction=packed,
            direction_layer=0,
            prompts=["p1"],
            judges={"dummy": _DummyJudge()},
            rows_by_layer=sparse_map,
            stage1_thresholds=(0.85,),
            stage2_thresholds=(0.05,),
            seeds=(0,),
        )
