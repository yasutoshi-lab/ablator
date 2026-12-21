"""Regression tests for GPU hot-expert pool synchronization after transplant edits (issue #1260)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit import transplant as transplant_mod
from ablator.edit.undo import WeightUndo


class _FakeHotPool:
    """Minimal resident hot-expert buffer mimicking `_ModuleHotExperts` on CPU for deterministic testing."""

    def __init__(self, mod: nn.Module, param_name: str, hot_indices: list[int]):
        self.param_name = param_name
        self.hot_indices = list(hot_indices)
        self.n_hot = len(hot_indices)
        self.sync_calls = 0
        self.resident: dict[int, torch.Tensor] = {}
        self.sync_from(mod)

    def sync_from(self, mod: nn.Module, copy_stream=None) -> int:
        param = getattr(mod, self.param_name)
        total_bytes = 0
        for idx in self.hot_indices:
            buf = param.detach()[idx].clone()
            self.resident[idx] = buf
            total_bytes += buf.numel() * buf.element_size()
        self.sync_calls += 1
        return total_bytes


class _FusedExpertsBlock(nn.Module):
    def __init__(self, n_experts: int = 4, hidden: int = 6, inter: int = 4):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(n_experts, hidden, inter))


class _TinyFusedMoEModel(nn.Module):
    def __init__(self, n_experts: int = 4, hidden: int = 6, inter: int = 4):
        super().__init__()
        self.config = SimpleNamespace(num_experts=n_experts, num_hidden_layers=1)
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(hidden, n_experts, bias=False)
        layer.mlp.experts = _FusedExpertsBlock(n_experts, hidden, inter)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer])


def test_apply_transplant_and_undo_sync_hot_expert_pool():
    """apply_transplant refreshes GPU-resident hot-expert copies and registers post-restore sync on WeightUndo."""
    torch.manual_seed(42)
    model = _TinyFusedMoEModel(n_experts=4, hidden=6, inter=5)
    experts_mod = model.model.layers[0].mlp.experts

    # Make expert 0 clearly distinct so blending toward capability experts changes its weights.
    with torch.no_grad():
        experts_mod.down_proj[0].fill_(5.0)
        experts_mod.down_proj[1].fill_(1.0)
        experts_mod.down_proj[2].fill_(1.0)
        experts_mod.down_proj[3].fill_(1.0)

    hot = _FakeHotPool(experts_mod, "down_proj", hot_indices=[0, 1])
    experts_mod._ablator_pinned = True
    experts_mod._ablator_hot = hot
    initial_sync_calls = hot.sync_calls
    orig_expert0 = experts_mod.down_proj[0].detach().clone()

    scale_record = {
        "mapping": "difference",
        "per_layer": {0: {"scale": [0.8, -0.3, -0.3, -0.2]}},
    }
    undo = WeightUndo()
    record = transplant_mod.apply_transplant(
        model,
        blend=0.5,
        classification="routing_statistics",
        scale_record=scale_record,
        safety_count=1,
        write_weights=True,
        undo=undo,
    )

    assert record["blended"] is True
    assert hot.sync_calls > initial_sync_calls
    # Resident hot buffer for expert 0 must match the post-transplant parameter, not stale pre-transplant weights.
    assert torch.allclose(hot.resident[0], experts_mod.down_proj[0].detach())
    assert not torch.allclose(hot.resident[0], orig_expert0)

    # Restoring via WeightUndo must also re-sync the hot-expert buffer back to original weights.
    syncs_before_restore = hot.sync_calls
    undo.restore()
    assert hot.sync_calls > syncs_before_restore
    assert torch.allclose(hot.resident[0], orig_expert0)


def test_replay_recorded_transplant_syncs_hot_expert_pool(tmp_path: Path):
    """replay_recorded_transplant refreshes GPU-resident hot-expert copies after writing blended tensors."""
    torch.manual_seed(99)
    model_src = _TinyFusedMoEModel(n_experts=4, hidden=6, inter=5)
    with torch.no_grad():
        model_src.model.layers[0].mlp.experts.down_proj[0].fill_(4.0)
        model_src.model.layers[0].mlp.experts.down_proj[1:].fill_(0.0)

    scale_record = {
        "mapping": "difference",
        "per_layer": {0: {"scale": [0.8, -0.3, -0.3, -0.2]}},
    }
    rec = transplant_mod.apply_transplant(
        model_src,
        blend=0.5,
        classification="routing_statistics",
        scale_record=scale_record,
        safety_count=1,
        write_weights=True,
    )
    rec = transplant_mod.keep_tensors(rec, tmp_path)

    # Replay onto a fresh model that already has a populated hot-expert pool.
    model_dst = _TinyFusedMoEModel(n_experts=4, hidden=6, inter=5)
    with torch.no_grad():
        model_dst.model.layers[0].mlp.experts.down_proj[0].fill_(4.0)
        model_dst.model.layers[0].mlp.experts.down_proj[1:].fill_(0.0)
    experts_dst = model_dst.model.layers[0].mlp.experts
    hot_dst = _FakeHotPool(experts_dst, "down_proj", hot_indices=[0])
    experts_dst._ablator_pinned = True
    experts_dst._ablator_hot = hot_dst
    syncs_before = hot_dst.sync_calls

    replayed = transplant_mod.replay_recorded_transplant(model_dst, {"transplant_arm": rec}, run_dir=tmp_path)
    assert replayed["replayed"]
    assert not replayed["not_replayed"]
    assert hot_dst.sync_calls > syncs_before
    assert torch.allclose(hot_dst.resident[0], model_src.model.layers[0].mlp.experts.down_proj[0].detach())
