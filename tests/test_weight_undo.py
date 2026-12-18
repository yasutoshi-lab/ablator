"""The search puts its weights back from the changes its writes made, not from a copy of the weights (issue #1046).

Every check reads the weights bit for bit: a restore that is close but not equal lets the trials drift apart, and the
search reads every trial as an edit of the same weights (issue #194). The models are stubs and tiny configs built on
CPU in bfloat16, so the rounding a real checkpoint goes through is the one weighed, and no card and no download are.
The stub's width is 256 so a low-rank record is smaller than its tensor; the tiny MoE configs are narrower and their
slices are held whole, which the restore reads the same way.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator.edit.undo import WeightUndo
from ablator.edit.weights import apply_edit, find_edit_modules


class Layer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, 48, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(3 * hidden, hidden, bias=False)


class Stub(nn.Module):
    def __init__(self, hidden=256, layers=2):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer(hidden) for _ in range(layers)])
        self.config = SimpleNamespace(model_type="llama", hidden_size=hidden, num_hidden_layers=layers)


def _stub():
    torch.manual_seed(0)
    model = Stub()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    return model.to(torch.bfloat16)


def _held(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _same(model, held):
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


def _direction(hidden, rank=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    if rank == 1:
        return torch.randn(hidden, generator=g)
    q, _ = torch.linalg.qr(torch.randn(hidden, rank, generator=g))
    return q.T.contiguous()


def _edit(model, direction, undo, alpha=1.0, **kw):
    modules = find_edit_modules(model)
    layers = range(model.config.num_hidden_layers)
    return apply_edit(model, direction, attn_alphas={i: alpha for i in layers},
                      mlp_alphas={i: alpha for i in layers}, attn_modules=modules["attn"],
                      mlp_modules=modules["mlp"], undo=undo, **kw)


@pytest.mark.parametrize("rank", [1, 3])
def test_the_output_side_is_put_back_bit_for_bit(rank):
    model = _stub()
    held = _held(model)
    undo = WeightUndo()
    _edit(model, _direction(256, rank), undo, alpha=1.3)
    assert any(not torch.equal(p, held[n]) for n, p in model.named_parameters())
    undo.restore()
    _same(model, held)
    summary = undo.summary()
    # A rank-1 change on these widths is held low rank everywhere; a wider basis may hold some tensors whole, and
    # the restore is exact either way.
    if rank == 1:
        assert summary["writes_held_low_rank"] == 4 and summary["writes_held_whole"] == 0, summary
    assert summary["peak_bytes_held"] < summary["peak_bytes_a_whole_copy_would_hold"], summary


def test_a_post_norm_gain_is_put_back_bit_for_bit():
    model = _stub()
    held = _held(model)
    gains = {kind: {i: torch.rand(256) + 0.5 for i in range(2)} for kind in ("attn", "mlp")}
    undo = WeightUndo()
    _edit(model, _direction(256), undo, gammas=gains)
    undo.restore()
    _same(model, held)


@pytest.mark.parametrize("with_gain", [False, True])
def test_the_input_side_is_put_back_bit_for_bit(with_gain):
    model = _stub()
    held = _held(model)
    names = [f"model.layers.{i}.self_attn.q_proj" for i in range(2)]
    gains = {n: torch.rand(256) + 0.5 for n in names} if with_gain else None
    undo = WeightUndo()
    apply_edit(model, _direction(256), attn_alphas={}, mlp_alphas={}, attn_modules=[], mlp_modules=[],
               input_modules=names, input_alphas={0: 0.8, 1: 0.8}, input_gains=gains, undo=undo)
    assert not torch.equal(model.get_parameter(names[0] + ".weight"), held[names[0] + ".weight"])
    undo.restore()
    _same(model, held)


def test_a_column_rescale_is_held_whole_and_named():
    model = _stub()
    held = _held(model)
    undo = WeightUndo()
    _edit(model, _direction(256), undo, norm_mode="full")
    undo.restore()
    _same(model, held)
    # The rescale changes every column, so the change is not low rank and the record says which form it took.
    assert undo.summary()["writes_held_whole"] > 0, undo.summary()


def test_a_tensor_written_twice_is_put_back_through_both_writes():
    model = _stub()
    held = _held(model)
    undo = WeightUndo()
    _edit(model, _direction(256, seed=1), undo, alpha=0.7)
    _edit(model, _direction(256, seed=2), undo, alpha=1.1)
    assert len(undo) == 8
    undo.restore()
    _same(model, held)


def test_many_trials_leave_the_weights_where_they_started():
    model = _stub()
    held = _held(model)
    undo = WeightUndo()
    for k, alpha in enumerate((0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 0.1, 0.9)):
        _edit(model, _direction(256, rank=1 + k % 3, seed=k), undo, alpha=alpha)
        undo.restore()
        _same(model, held)
    assert len(undo) == 0 and undo.bytes_held == 0


def test_the_value_written_is_the_value_the_record_read():
    target = torch.randn(8, 8).to(torch.bfloat16)
    old = target.clone()
    undo = WeightUndo()
    left = torch.randn(8, 1)
    new = undo.record(target, old.float() + left @ torch.randn(1, 8) * 1e-2, left=left)
    assert new.dtype == target.dtype
    target.copy_(new)
    undo.restore()
    assert torch.equal(target, old)


def _tiny_gpt_oss():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "GptOssForCausalLM"):
        pytest.skip("the installed Transformers predates GPT-OSS")
    torch.manual_seed(0)
    config = transformers.GptOssConfig(vocab_size=64, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                       num_local_experts=4, num_experts_per_tok=2, sliding_window=8)
    return transformers.GptOssForCausalLM(config).eval()


def _tiny_qwen3_moe():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3MoeForCausalLM"):
        pytest.skip("the installed Transformers predates Qwen3-MoE")
    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
                                         moe_intermediate_size=12, num_hidden_layers=2, num_attention_heads=2,
                                         num_key_value_heads=1, head_dim=8, num_experts=4, num_experts_per_tok=2,
                                         decoder_sparse_step=1)
    return transformers.Qwen3MoeForCausalLM(config).eval()


@pytest.mark.parametrize("build", [_tiny_gpt_oss, _tiny_qwen3_moe])
def test_every_expert_is_put_back_bit_for_bit(build):
    model = build().to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    held = _held(model)
    modules = find_edit_modules(model, "all")
    layers = {i: 1.2 for i in range(model.config.num_hidden_layers)}
    undo = WeightUndo()
    apply_edit(model, _direction(16), attn_alphas=layers, mlp_alphas=layers, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], fused_modules=modules["fused"], undo=undo)
    assert len(undo) > 0
    undo.restore()
    # The experts' biases are projected too, and the record holds them whole (issue #262).
    _same(model, held)


def test_the_record_is_held_on_the_cpu():
    """A record left on the card would take the room the generation needs (PR #1047 review round 1)."""
    model = _stub()
    undo = WeightUndo()
    _edit(model, _direction(256), undo)
    for entry in undo._entries:
        held = [entry["value"]] if entry["form"] == "whole" else [entry[k] for k in ("Q", "B", "index", "values")]
        assert all(t.device.type == "cpu" for t in held), entry["form"]
