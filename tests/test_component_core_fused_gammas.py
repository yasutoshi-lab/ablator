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
