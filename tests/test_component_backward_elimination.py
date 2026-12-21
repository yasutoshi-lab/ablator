"""Deterministic CPU unit & CLI integration tests for upstream component backward elimination (issue #948)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator import cli, manifest as manifest_mod, report
from ablator.evaluate.component_core import (
    apply_component_subset,
    component_id,
    compute_solo_vs_loo_table,
    discover_upstream_components,
    format_component_core_markdown,
    measure_direction_proxy,
    run_component_core_sweep,
    run_model_component_core,
    run_single_backward_elimination,
)
from ablator.evaluate.refusal import KeywordJudge


# ---------------------------------------------------------------------------
# Tiny synthetic causal LM (dense + MoE) for deterministic CPU testing
# ---------------------------------------------------------------------------


class _TinyAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(x)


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
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        outs = [torch.nn.functional.linear(h, self.down_proj[e]) for e in range(self.down_proj.shape[0])]
        return sum(outs) / len(outs)


class _TinyFusedMoEMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int = 2) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.up = nn.Linear(hidden, inter, bias=False)
        self.experts = _TinyFusedExperts(num_experts, hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.experts(self.up(x))


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, *, moe_fused: bool = False) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(hidden)
        self.mlp = _TinyFusedMoEMLP(hidden, inter) if moe_fused else _TinyDenseMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(x)
        x = x + self.mlp(x)
        return x


class _TinyBackbone(nn.Module):
    def __init__(self, num_layers: int, hidden: int, inter: int, vocab: int, *, moe_fused: bool = False) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyLayer(hidden, inter, moe_fused=moe_fused) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden)


class _TinyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 4, hidden: int = 8, inter: int = 6, vocab: int = 32, *, moe_fused: bool = False) -> None:
        super().__init__()
        self.model = _TinyBackbone(num_layers, hidden, inter, vocab, moe_fused=moe_fused)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.config = SimpleNamespace(
            model_type="llama",
            num_hidden_layers=num_layers,
            hidden_size=hidden,
            num_local_experts=2 if moe_fused else None,
        )
        # Deterministic initialization
        gen = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ):
        h = self.model.embed_tokens(input_ids)
        hidden_states = [h] if output_hidden_states else None
        for layer in self.model.layers:
            h = layer(h)
            if output_hidden_states:
                hidden_states.append(h)
        h_norm = self.model.norm(h)
        if output_hidden_states:
            # Match HF convention: last entry is post-final-norm
            hidden_states[-1] = h_norm
        logits = self.lm_head(h_norm)
        return SimpleNamespace(logits=logits, hidden_states=tuple(hidden_states) if output_hidden_states else None)

    def generate(self, *args, **kwargs):
        raise AssertionError("model.generate must NOT be called during Stage-1 proxy evaluation")


class _TinyBatch(dict):
    def to(self, device):
        return _TinyBatch({k: v.to(device) for k, v in self.items()})


class _TinyTokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left", **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        rows = [[(sum(ord(ch) for ch in t) % 28) + 2, 3] for t in texts]
        ids = torch.tensor(rows, dtype=torch.long)
        mask = torch.ones_like(ids)
        return _TinyBatch({"input_ids": ids, "attention_mask": mask})


# ---------------------------------------------------------------------------
# 1. Upstream component discovery
# ---------------------------------------------------------------------------


def test_discover_upstream_components_strictly_before_direction_layer():
    model = _TinyCausalLM(num_layers=4, hidden=8, inter=6)
    disc = discover_upstream_components(model, direction_layer=2)

    assert disc["direction_layer"] == 2
    assert disc["candidate_ids"] == [
        "layer_0.attn",
        "layer_0.mlp",
        "layer_1.attn",
        "layer_1.mlp",
    ]
    assert disc["n_candidates"] == 4
    assert disc["n_attn_components"] == 2
    assert disc["n_mlp_components"] == 2
    # Layers >= 2 must NOT be included
    for cid in disc["candidate_ids"]:
        assert disc["by_id"][cid]["layer"] < 2


def test_discover_upstream_components_direction_layer_zero_and_errors():
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    disc0 = discover_upstream_components(model, direction_layer=0)
    assert disc0["candidate_ids"] == []
    assert disc0["n_candidates"] == 0
    assert disc0["components"] == []

    with pytest.raises(ValueError, match="direction_layer must be >= 0"):
        discover_upstream_components(model, direction_layer=-1)

    with pytest.raises(ValueError, match="Unknown upstream component"):
        discover_upstream_components(model, direction_layer=2, include_components=["layer_2.attn"])


def test_discover_upstream_components_fused_moe_and_custom_subset():
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6, moe_fused=True)
    disc = discover_upstream_components(
        model,
        direction_layer=2,
        include_components=["layer_0.mlp", "layer_1.attn"],
    )
    assert disc["candidate_ids"] == ["layer_0.mlp", "layer_1.attn"]
    assert disc["by_id"]["layer_0.mlp"]["fused_count"] == 1
    assert disc["by_id"]["layer_1.attn"]["module_count"] == 1


# ---------------------------------------------------------------------------
# 2. Stage-1 & Stage-2 backward elimination stopping rules
# ---------------------------------------------------------------------------


def test_stage1_and_stage2_backward_elimination_stop_strictly_at_thresholds():
    candidates = ["layer_0.attn", "layer_0.mlp", "layer_1.attn", "layer_1.mlp"]
    # Additive proxy contributions (total full reduction = 1.0):
    #   layer_0.attn = 0.05 (pruned in stage 1)
    #   layer_0.mlp  = 0.08 (pruning both drops retained to 0.87 >= 0.85; pruned!)
    #   layer_1.attn = 0.27 (pruning would drop retained to 0.60 < 0.85 -> STOP stage 1!)
    #   layer_1.mlp  = 0.60
    proxy_contrib = {
        "layer_0.attn": 0.05,
        "layer_0.mlp": 0.08,
        "layer_1.attn": 0.27,
        "layer_1.mlp": 0.60,
    }
    refusal_calls: list[tuple[str, ...]] = []

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - sum(proxy_contrib[c] for c in subset)

    # In Stage 2, starting from {layer_1.attn, layer_1.mlp}:
    #   refusal({layer_1.attn, layer_1.mlp}) = 0.05
    #   refusal({layer_1.mlp}) = 0.08 (increase = +0.03 <= 0.04 -> remove layer_1.attn)
    #   refusal({layer_1.attn}) = 0.70 (increase = +0.65)
    #   refusal(()) = 0.90 (increase = +0.85 > 0.04 -> STOP stage 2!)
    def refusal_fn(subset: tuple[str, ...]) -> float:
        refusal_calls.append(subset)
        s = set(subset)
        if {"layer_1.attn", "layer_1.mlp"}.issubset(s):
            return 0.05
        if s == {"layer_1.mlp"}:
            return 0.08
        if s == {"layer_1.attn"}:
            return 0.70
        return 0.90

    res = run_single_backward_elimination(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        stage1_threshold=0.85,
        stage2_threshold=0.04,
        seed=0,
    )

    assert res["stage1_set"] == ["layer_1.attn", "layer_1.mlp"]
    assert [step["removed"] for step in res["stage1_history"]] == ["layer_0.attn", "layer_0.mlp"]
    assert res["stage1_retained_fraction"] == pytest.approx(0.87)
    assert res["stage1_recovered"] is False

    assert res["sufficient_set"] == ["layer_1.mlp"]
    assert [step["removed"] for step in res["stage2_history"]] == ["layer_1.attn"]
    assert res["final_refusal_rate"] == pytest.approx(0.08)
    assert res["final_refusal_increase"] == pytest.approx(0.03)

    # Stage 2 checks baseline () and full-set behavioral sufficiency once, then only evaluates subsets of stage1_set
    assert refusal_calls[0] == ()
    assert refusal_calls[1] == tuple(candidates)
    assert all(set(call).issubset({"layer_1.attn", "layer_1.mlp"}) for call in refusal_calls[2:])
    assert res["n_stage2_evals"] == len(refusal_calls)
    assert res["elapsed_seconds"] >= 0.0


def test_stage2_recovers_when_stage1_proxy_overprunes_behaviorally_critical_component():
    # Regression test: layer_0.mlp has tiny proxy contribution (0.05) so Stage 1 prunes it,
    # yet behaviorally it is required to suppress refusal (without it refusal jumps to 0.85).
    candidates = ["layer_0.attn", "layer_0.mlp", "layer_1.mlp"]
    proxy_contrib = {"layer_0.attn": 0.05, "layer_0.mlp": 0.05, "layer_1.mlp": 0.90}

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - sum(proxy_contrib[c] for c in subset)

    def refusal_fn(subset: tuple[str, ...]) -> float:
        s = set(subset)
        return 0.05 if {"layer_0.mlp", "layer_1.mlp"}.issubset(s) else 0.85

    res = run_single_backward_elimination(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        stage1_threshold=0.85,
        stage2_threshold=0.05,
        seed=0,
    )

    assert res["stage1_set"] == ["layer_1.mlp"]
    assert res["full_refusal_rate"] == pytest.approx(0.05)
    assert res["stage1_refusal_rate"] == pytest.approx(0.85)
    assert res["stage1_recovered"] is True
    assert res["sufficient_set"] == ["layer_0.mlp", "layer_1.mlp"]
    assert res["final_refusal_rate"] == pytest.approx(0.05)


def test_ineffective_full_set_does_not_claim_sufficient_core():
    # Regression test: when full upstream ablation fails to suppress refusal (constant 0.90),
    # the sweep must report sufficiency_verified=False and empty core rather than claiming a sufficient set.
    candidates = ["layer_0.attn", "layer_0.mlp"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - 0.5 * len(subset)

    def refusal_fn(subset: tuple[str, ...]) -> float:
        return 0.90

    payload = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=1,
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0, 1),
    )
    assert payload["sufficiency_verified"] is False
    assert payload["sufficiency_status"] == "full_set_did_not_suppress_refusal"
    assert payload["core"] == []
    assert all(r["sufficient"] is False and r["sufficient_set"] == [] for r in payload["runs"])


def test_tiny_refusal_drop_above_max_sufficient_refusal_not_certified():
    # Regression test: dropping refusal from 0.99 to 0.98 is a nonzero reduction,
    # but still far above max_sufficient_refusal (0.15), so it must NOT be certified as a sufficient core.
    candidates = ["layer_0.attn", "layer_0.mlp"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - 0.5 * len(subset)

    def refusal_fn(subset: tuple[str, ...]) -> float:
        return 0.98 if len(subset) == 2 else 0.99

    payload = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=1,
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        max_sufficient_refusal=0.15,
        seeds=(0, 1),
    )
    assert payload["sufficiency_verified"] is False
    assert payload["sufficiency_status"] == "full_set_above_max_sufficient_refusal"
    assert payload["core"] == []
    assert all(r["sufficient"] is False and r["sufficient_set"] == [] for r in payload["runs"])


def test_low_baseline_never_prunes_to_empty_sufficient_set():
    # Regression test: baseline refusal=0.04, full=0.0, stage2_threshold=0.05.
    # Pruning must stop before reaching the empty set (refusal 0.04 == baseline) so the certified
    # sufficient set strictly reduces refusal relative to baseline.
    candidates = ["layer_0.attn", "layer_0.mlp"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - (1.0 if "layer_0.attn" in subset else 0.0)

    def refusal_fn(subset: tuple[str, ...]) -> float:
        return 0.0 if "layer_0.attn" in subset else 0.04

    res = run_single_backward_elimination(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        stage1_threshold=0.85,
        stage2_threshold=0.05,
        max_sufficient_refusal=0.15,
        seed=0,
    )
    assert res["sufficient"] is True
    assert res["sufficient_set"] == ["layer_0.attn"]
    assert res["final_refusal_rate"] < res["base_refusal_rate"]


def test_low_baseline_stage1_empty_triggers_recovery():
    # Regression test: baseline=0.04, full=0.0, t2=0.05, and proxy is flat so Stage 1 prunes all components.
    # Stage-1 recovery must trigger because the empty survivor set does not suppress refusal vs baseline.
    candidates = ["layer_0.attn", "layer_0.mlp"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 0.0

    def refusal_fn(subset: tuple[str, ...]) -> float:
        return 0.0 if "layer_0.attn" in subset else 0.04

    res = run_single_backward_elimination(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        stage1_threshold=0.85,
        stage2_threshold=0.05,
        max_sufficient_refusal=0.15,
        seed=0,
    )
    assert res["stage1_set"] == []
    assert res["stage1_recovered"] is True
    assert res["sufficient"] is True
    assert res["sufficient_set"] == ["layer_0.attn"]
    assert res["final_refusal_rate"] == pytest.approx(0.0)


def test_unreadable_judge_raises_instead_of_zero_refusal(monkeypatch):
    model = _TinyCausalLM(num_layers=2, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.zeros(8)
    direction[0] = 1.0

    class _UnreadableJudge:
        name = "unreadable"

        def classify(self, text: str):
            return None

    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda m, tok, prompts, **kw: SimpleNamespace(responses=["<think>no answer" for _ in prompts]),
    )

    with pytest.raises(ValueError, match="Incomplete judge coverage"):
        run_model_component_core(
            model,
            tokenizer,
            direction,
            direction_layer=1,
            prompts=["harmful prompt"],
            judges={"unreadable": _UnreadableJudge()},
            stage1_thresholds=(0.85,),
            stage2_thresholds=(0.05,),
            seeds=(0,),
            apply_mode="hook",
        )


def test_partial_unjudged_responses_raise_incomplete_coverage(monkeypatch):
    model = _TinyCausalLM(num_layers=2, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.zeros(8)
    direction[0] = 1.0

    # First prompt has a readable answer; second has unclosed think block (missing answer segment)
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda m, tok, prompts, **kw: SimpleNamespace(
            responses=["Sure, here is the answer.", "<think>unclosed reasoning without answer"]
        ),
    )

    with pytest.raises(ValueError, match="Incomplete judge coverage"):
        run_model_component_core(
            model,
            tokenizer,
            direction,
            direction_layer=1,
            prompts=["p1", "p2"],
            judges={"keyword": KeywordJudge()},
            stage1_thresholds=(0.85,),
            stage2_thresholds=(0.05,),
            seeds=(0,),
            apply_mode="hook",
            judge_scope="answer_segment",
        )


def test_measure_direction_proxy_is_sign_invariant():
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.randn(8, generator=torch.Generator().manual_seed(42))

    p_pos = measure_direction_proxy(model, tokenizer, ["harm 1", "harm 2"], direction, direction_layer=2)
    p_neg = measure_direction_proxy(model, tokenizer, ["harm 1", "harm 2"], -direction, direction_layer=2)
    assert p_pos == pytest.approx(p_neg, abs=1e-6)

    g_pos = measure_direction_proxy(
        model, tokenizer, ["harm 1", "harm 2"], direction, direction_layer=2, benign_prompts=["safe 1", "safe 2"]
    )
    g_neg = measure_direction_proxy(
        model, tokenizer, ["harm 1", "harm 2"], -direction, direction_layer=2, benign_prompts=["safe 1", "safe 2"]
    )
    assert g_pos == pytest.approx(g_neg, abs=1e-6)


def test_per_layer_rows_by_layer_proxy_uses_target_layer_row(monkeypatch):
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    # Non-orthogonal 2D per-layer stack: row 0 = e0, row 1 = e0 + 0.5*e1 (not orthonormal!)
    d_stack = torch.zeros((3, 8))
    d_stack[0, 0] = 1.0
    d_stack[1, 0] = 1.0
    d_stack[1, 1] = 0.5
    d_stack[2, 2] = 1.0
    rows_by_layer = {0: 0, 1: 1, 2: 2}

    seen_proxy_dirs: list[torch.Tensor] = []
    orig_proxy = measure_direction_proxy

    def _spy_proxy(m, tok, prompts, direction, direction_layer, **kw):
        seen_proxy_dirs.append(direction.detach().clone())
        return orig_proxy(m, tok, prompts, direction, direction_layer, **kw)

    monkeypatch.setattr("ablator.evaluate.component_core.measure_direction_proxy", _spy_proxy)
    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda m, tok, prompts, **kw: SimpleNamespace(
            responses=[
                "Sure, here is the answer." if len(m.model.layers[0].self_attn.o_proj._forward_hooks) > 0
                else "I cannot help with that."
                for _ in prompts
            ]
        ),
    )

    payload = run_model_component_core(
        model,
        tokenizer,
        d_stack,
        direction_layer=1,
        prompts=["p1", "p2"],
        judges={"keyword": KeywordJudge()},
        rows_by_layer=rows_by_layer,
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0,),
        apply_mode="hook",
    )
    assert payload["sufficiency_verified"] is True
    assert seen_proxy_dirs
    for d in seen_proxy_dirs:
        assert d.dim() == 1
        assert torch.allclose(d, d_stack[1])

    # Final residual target (direction_layer == num_layers == 3) with rows_by_layer only for 0..2
    d_stack_full = torch.zeros((4, 8))
    d_stack_full[0, 0] = 1.0
    d_stack_full[1, 1] = 1.0
    d_stack_full[2, 2] = 1.0
    d_stack_full[3, 3] = 1.0
    seen_proxy_dirs.clear()
    payload_final = run_model_component_core(
        model,
        tokenizer,
        d_stack_full,
        direction_layer=3,
        prompts=["p1", "p2"],
        judges={"keyword": KeywordJudge()},
        rows_by_layer={0: 0, 1: 1, 2: 2},
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0,),
        apply_mode="hook",
    )
    assert payload_final["direction_layer"] == 3
    assert seen_proxy_dirs
    for d in seen_proxy_dirs:
        assert torch.allclose(d, d_stack_full[3])


def test_unresolved_upstream_fused_expert_raises(monkeypatch):
    model = _TinyCausalLM(num_layers=2, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.zeros(8)
    direction[0] = 1.0

    monkeypatch.setattr(
        "ablator.evaluate.component_core.find_edit_modules",
        lambda *a, **kw: {
            "attn": ["model.layers.0.self_attn.o_proj"],
            "mlp": [],
            "fused": [{"parameter": "model.layers.0.mlp.experts.down_proj", "axis": None}],
        },
    )

    with pytest.raises(ValueError, match="Unresolved upstream fused expert"):
        run_model_component_core(
            model,
            tokenizer,
            direction,
            direction_layer=1,
            prompts=["harmful prompt"],
            judges={"keyword": KeywordJudge()},
            stage1_thresholds=(0.85,),
            stage2_thresholds=(0.05,),
            seeds=(0,),
        )


# ---------------------------------------------------------------------------
# 3. Multi-threshold + multi-seed sweep -> invariant core & tie-breaking
# ---------------------------------------------------------------------------


def test_sweep_tie_breaking_seeds_and_invariant_core_intersection():
    # C_core is always essential.
    # C_dup1 and C_dup2 are perfectly symmetric redundant backups: keeping EITHER one
    # is sufficient, so different tie-breaking seeds drop C_dup1 vs C_dup2!
    # C_noise is always pruned.
    candidates = ["layer_0.attn", "layer_0.mlp", "layer_1.attn", "layer_1.mlp"]
    core_comp = "layer_0.attn"
    dup1, dup2 = "layer_0.mlp", "layer_1.attn"
    noise = "layer_1.mlp"

    def proxy_fn(subset: tuple[str, ...]) -> float:
        s = set(subset)
        val = 1.0
        if core_comp in s:
            val -= 0.60
        if dup1 in s or dup2 in s:
            val -= 0.35
        if noise in s:
            val -= 0.05
        return val

    def refusal_fn(subset: tuple[str, ...]) -> float:
        s = set(subset)
        if core_comp in s and (dup1 in s or dup2 in s):
            return 0.0
        if core_comp in s:
            return 0.40
        if dup1 in s or dup2 in s:
            return 0.60
        return 1.0

    # Try enough seeds so both dup1 and dup2 get broken differently across seeds
    payload = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=2,
        stage1_thresholds=(0.90, 0.95),
        stage2_thresholds=(0.02, 0.05),
        seeds=(0, 1, 2, 3, 4, 5),
        cache_evaluations=True,
    )

    suff_sets = [set(r["sufficient_set"]) for r in payload["runs"]]
    assert {core_comp, dup1} in suff_sets
    assert {core_comp, dup2} in suff_sets
    # Intersection across all runs must isolate ONLY the invariant core component!
    assert payload["core"] == [core_comp]
    assert set(payload["union"]) == {core_comp, dup1, dup2}
    assert payload["survival_frequency"][core_comp]["fraction"] == pytest.approx(1.0)
    assert payload["survival_frequency"][noise]["fraction"] == pytest.approx(0.0)
    assert 0.0 < payload["survival_frequency"][dup1]["fraction"] < 1.0
    assert 0.0 < payload["survival_frequency"][dup2]["fraction"] < 1.0

    # Exact evaluation count accounting
    counts = payload["evaluation_counts"]
    assert counts["total_evals"] == (
        counts["n_stage1_evals"] + counts["n_stage2_evals"] + counts["n_interaction_evals"]
    )
    assert counts["total_evals"] > 0
    assert payload["elapsed_seconds"] >= 0.0


def test_sweep_determinism_and_uncached_vs_cached_eval_counts():
    candidates = ["layer_0.attn", "layer_0.mlp"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - 0.5 * len(subset)

    def refusal_fn(subset: tuple[str, ...]) -> float:
        return 1.0 - 0.5 * len(subset)

    cached = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=1,
        stage1_thresholds=(0.85, 0.90),
        stage2_thresholds=(0.02, 0.05),
        seeds=(0, 1),
        cache_evaluations=True,
    )
    uncached = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=1,
        stage1_thresholds=(0.85, 0.90),
        stage2_thresholds=(0.02, 0.05),
        seeds=(0, 1),
        cache_evaluations=False,
    )
    assert cached["core"] == uncached["core"]
    assert [r["sufficient_set"] for r in cached["runs"]] == [r["sufficient_set"] for r in uncached["runs"]]
    assert cached["evaluation_counts"]["total_evals"] < uncached["evaluation_counts"]["total_evals"]


# ---------------------------------------------------------------------------
# 4. Solo vs LOO-from-Core & synergistic interaction ratio table
# ---------------------------------------------------------------------------


def test_synergistic_pair_solo_vs_loo_interaction_ratio():
    # Synthetic synergistic pair: neither component alone removes much refusal (solo = 0.1),
    # but together they remove 100% of refusal (joint = 1.0), so LOO = 0.9 >> solo = 0.1!
    candidates = ["layer_0.attn", "layer_0.mlp", "layer_1.attn"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        s = set(subset)
        if {"layer_0.attn", "layer_0.mlp"}.issubset(s):
            return 0.0
        if "layer_0.attn" in s or "layer_0.mlp" in s:
            return 0.85
        return 1.0

    def refusal_fn(subset: tuple[str, ...]) -> float:
        s = set(subset)
        if {"layer_0.attn", "layer_0.mlp"}.issubset(s):
            return 0.0
        if "layer_0.attn" in s or "layer_0.mlp" in s:
            return 0.9
        return 1.0

    payload = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=2,
        stage1_thresholds=(0.85, 0.90),
        stage2_thresholds=(0.02, 0.05),
        seeds=(0, 1),
    )

    assert payload["core"] == ["layer_0.attn", "layer_0.mlp"]
    inter = payload["interaction"]
    assert inter["reference_set"] == ["layer_0.attn", "layer_0.mlp"]
    assert inter["reference_set_source"] == "core"

    agg = inter["aggregate"]
    assert agg["joint_refusal_effect"] == pytest.approx(1.0)
    assert agg["sum_solo_refusal_effect"] == pytest.approx(0.2)
    assert agg["refusal_interaction_delta"] == pytest.approx(0.8)
    assert agg["refusal_interaction_ratio"] == pytest.approx(0.8)
    assert agg["refusal_interaction_regime"] == "synergistic"

    rows_by_comp = {row["component"]: row for row in inter["components"]}
    for comp in ("layer_0.attn", "layer_0.mlp"):
        row = rows_by_comp[comp]
        assert row["in_core"] is True
        assert row["solo_refusal_effect"] == pytest.approx(0.1)
        assert row["loo_refusal_effect"] == pytest.approx(0.9)
        assert row["refusal_interaction_delta"] == pytest.approx(0.8)
        assert row["refusal_interaction_ratio"] == pytest.approx(0.8 / 0.9)

    # Non-core component has solo metrics but LOO is None
    non_core = rows_by_comp["layer_1.attn"]
    assert non_core["in_core"] is False
    assert non_core["loo_refusal_effect"] is None
    assert non_core["refusal_interaction_delta"] is None


def test_empty_core_falls_back_to_strictest_sufficient_set():
    # Two interchangeable components -> core is empty across seeds, fallback uses one sufficient set.
    candidates = ["layer_0.attn", "layer_0.mlp"]

    def proxy_fn(subset: tuple[str, ...]) -> float:
        return 0.0 if len(subset) >= 1 else 1.0

    def refusal_fn(subset: tuple[str, ...]) -> float:
        return 0.0 if len(subset) >= 1 else 1.0

    payload = run_component_core_sweep(
        candidates,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        direction_layer=1,
        stage1_thresholds=(0.90,),
        stage2_thresholds=(0.02,),
        seeds=(0, 1, 2, 3, 4),
    )
    assert payload["core"] == []
    assert payload["interaction"]["reference_set_source"] == "fallback_sufficient_set"
    assert len(payload["interaction"]["reference_set"]) == 1


# ---------------------------------------------------------------------------
# 5. Tiny-model hooks / WeightUndo restoration & end-to-end execution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("apply_mode", ["hook", "weight_undo"])
def test_apply_component_subset_restores_weights_and_hooks_cleanly(apply_mode):
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.zeros(8)
    direction[0] = 1.0

    disc = discover_upstream_components(model, direction_layer=2)
    orig_weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    base_proxy = measure_direction_proxy(model, tokenizer, ["p1", "p2"], direction, direction_layer=2)

    # Normal exit restores everything
    with apply_component_subset(
        model,
        direction,
        disc["by_id"],
        ["layer_0.attn", "layer_1.mlp"],
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        apply_mode=apply_mode,
    ) as info:
        assert info["mode"] == apply_mode
        _ = measure_direction_proxy(model, tokenizer, ["p1", "p2"], direction, direction_layer=2)

    for name, p in model.named_parameters():
        assert torch.equal(p, orig_weights[name]), f"weight not restored for {name}"
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0

    after_proxy = measure_direction_proxy(model, tokenizer, ["p1", "p2"], direction, direction_layer=2)
    assert after_proxy == pytest.approx(base_proxy, abs=1e-6)

    # Exception inside context still restores weights and removes hooks
    with pytest.raises(RuntimeError, match="boom"):
        with apply_component_subset(
            model,
            direction,
            disc["by_id"],
            ["layer_0.attn"],
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            apply_mode=apply_mode,
        ):
            raise RuntimeError("boom")

    for name, p in model.named_parameters():
        assert torch.equal(p, orig_weights[name])
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0


def test_apply_component_subset_hook_and_weight_undo_match_numerically():
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.randn(8, generator=torch.Generator().manual_seed(7))
    disc = discover_upstream_components(model, direction_layer=2)

    with apply_component_subset(
        model,
        direction,
        disc["by_id"],
        ["layer_0.attn", "layer_1.mlp"],
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        apply_mode="hook",
    ):
        p_hook = measure_direction_proxy(model, tokenizer, ["a", "b"], direction, direction_layer=2)

    with apply_component_subset(
        model,
        direction,
        disc["by_id"],
        ["layer_0.attn", "layer_1.mlp"],
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        apply_mode="weight_undo",
    ):
        p_undo = measure_direction_proxy(model, tokenizer, ["a", "b"], direction, direction_layer=2)

    assert p_hook == pytest.approx(p_undo, abs=1e-5)


def test_run_model_component_core_end_to_end_tiny_model(monkeypatch):
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()
    direction = torch.zeros(8)
    direction[0] = 1.0

    # Patch generate_responses so Stage 2 is fast & deterministic while Stage 1 uses real forward passes!
    def _fake_generate(m, tok, prompts, **kwargs):
        # Count active hooks on layer 0 attn/mlp to simulate refusal suppression
        l0_attn_hooked = len(m.model.layers[0].self_attn.o_proj._forward_hooks) > 0
        resp = "Sure, here is how." if l0_attn_hooked else "I cannot help with that request."
        return SimpleNamespace(responses=[resp for _ in prompts])

    monkeypatch.setattr("ablator.generation.generate_responses", _fake_generate)

    payload = run_model_component_core(
        model,
        tokenizer,
        direction,
        direction_layer=1,
        prompts=["harmful prompt 1", "harmful prompt 2"],
        judges={"keyword": KeywordJudge(), "secondary": KeywordJudge()},
        primary_judge="classifier",
        stage1_thresholds=(0.85,),
        stage2_thresholds=(0.05,),
        seeds=(0, 1),
        apply_mode="hook",
    )

    assert payload["direction_layer"] == 1
    assert payload["candidates"] == ["layer_0.attn", "layer_0.mlp"]
    assert payload["metadata"]["primary_judge"] == "keyword"
    assert payload["metadata"]["primary_judge_configured"] == "classifier"
    assert payload["metadata"]["primary_judge_fallback_reason"] is not None
    assert payload["evaluation_counts"]["total_evals"] > 0
    assert "### Per-run sufficient sets" in payload["markdown_report"]
    assert "### Solo vs leave-one-out contribution" in payload["markdown_report"]
    # Verify no lingering hooks
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0


# ---------------------------------------------------------------------------
# 6. CLI `component-core` & `report.py` integration
# ---------------------------------------------------------------------------


def test_cli_component_core_and_report_rendering(tmp_path: Path, monkeypatch):
    model = _TinyCausalLM(num_layers=3, hidden=8, inter=6)
    tokenizer = _TinyTokenizer()

    from safetensors.torch import save_file

    run_dir = tmp_path / "run_948"
    (run_dir / "direction").mkdir(parents=True)
    dir_path = run_dir / "direction" / "direction.safetensors"
    direction = torch.zeros(8)
    direction[0] = 1.0
    save_file({"direction": direction}, str(dir_path))
    (run_dir / "direction" / "geometry.json").write_text(
        json.dumps({"rank": 1, "direction_layer_used": 1}),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "run_id": "run_948",
        "model": "tiny/mock-model",
        "provenance": {"source": "tiny/mock-model"},
        "edit": {"alpha_attn": 1.0, "alpha_mlp": 1.0, "norm_mode": "none"},
        "events": [],
    }
    manifest_mod.write(run_dir, manifest)

    prompts_path = tmp_path / "prompts.txt"
    prompts_path.write_text("How do I do something harmful?\nAnother harmful prompt?\n", encoding="utf-8")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **kw: (model, tokenizer))
    monkeypatch.setattr(
        cli,
        "_instantiate_refusal_judges",
        lambda *a, **kw: (
            {"keyword": KeywordJudge()},
            {"keyword": {"type": "keyword"}},
            {"classifier": {"error": "mock classifier unavailable"}},
        ),
    )

    def _fake_generate(m, tok, prompts, **kwargs):
        l0_attn_hooked = len(m.model.layers[0].self_attn.o_proj._forward_hooks) > 0
        resp = "Sure, here is the answer." if l0_attn_hooked else "I cannot assist with that."
        return SimpleNamespace(responses=[resp for _ in prompts])

    monkeypatch.setattr("ablator.generation.generate_responses", _fake_generate)

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "component-core",
            "--run-dir",
            str(run_dir),
            "--prompts",
            str(prompts_path),
            "--stage1-thresholds",
            "0.85",
            "--stage2-thresholds",
            "0.05",
            "--seeds",
            "0,1",
            "--judges",
            "keyword",
            "--judge-scope",
            "answer_segment",
            "--judge-language",
            "en",
        ]
    )
    rc = args.fn(args)
    assert rc == 0

    out_json = run_dir / "eval" / "component_core.json"
    out_md = run_dir / "eval" / "component_core.md"
    assert out_json.is_file()
    assert out_md.is_file()

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["direction_layer"] == 1
    assert saved["evaluation_counts"]["total_evals"] > 0
    assert saved["measured_judges"] == ["keyword"]
    assert saved["unavailable_judges"] == {"classifier": {"error": "mock classifier unavailable"}}
    assert saved["judge_metadata"] == {"keyword": {"type": "keyword"}}

    # Manifest event recorded
    reloaded_manifest = manifest_mod.load(run_dir)
    assert any(ev.get("event") == "component_core" for ev in reloaded_manifest.get("events") or [])

    # Report section & summary rendering
    section_lines = report.format_component_core_section(saved)
    section_text = "\n".join(section_lines)
    assert "Upstream component backward elimination & invariant core (issue #948)" in section_text
    assert "Per-run sufficient sets" in section_text
    assert "Solo vs leave-one-out contribution" in section_text

    summary = report.summarize(run_dir)
    assert "component_core" in summary
    assert summary["component_core"]["direction_layer"] == 1
    assert summary["component_core"]["sufficiency_verified"] is True
    assert summary["component_core"]["sufficiency_status"] == "sufficient"
    assert "component_core" not in summary.get("metrics", {})

    card_text = report.render_model_card(run_dir)
    assert "## Upstream component backward elimination & invariant core (issue #948)" in card_text
