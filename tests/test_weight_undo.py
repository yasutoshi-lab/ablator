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

from ablator.edit.undo import WeightUndo, _neighbour, _pack, _unpack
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


def test_a_column_rescale_is_put_back_and_its_form_named():
    model = _stub()
    held = _held(model)
    undo = WeightUndo()
    _edit(model, _direction(256), undo, norm_mode="full")
    summary = undo.summary()
    undo.restore()
    _same(model, held)
    # The rescale moves every column a little, off the low-rank term: most of that is one step of the dtype, which
    # the bits hold, and a tensor it is not is held whole. Either way the record names the form each write took.
    assert summary["writes_held_low_rank"] + summary["writes_held_whole"] == 4, summary
    assert summary["writes_held_as_bits"] + summary["writes_held_whole"] == 4, summary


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
        held = ([entry["value"]] if entry["form"] == "whole"
                else [entry[k] for k in ("Q", "B", "index", "values")] + list((entry["bits"] or ())[:2]))
        assert all(t.device.type == "cpu" for t in held), entry["form"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_neighbour_is_the_next_value_the_dtype_holds(dtype):
    """Read against every finite value the dtype holds, so the step on the bits is the step on the values, the two
    zeros and the signs included (issue #1048)."""
    every = torch.arange(-(2 ** 15), 2 ** 15, dtype=torch.int32).to(torch.int16).view(dtype)
    every = every[torch.isfinite(every)]
    ordered = torch.unique(every.float()).sort().values
    for toward, offset in ((1.0, 1), (-1.0, -1)):
        stepped = _neighbour(every, torch.full(every.shape, toward)).float()
        place = torch.searchsorted(ordered, every.float())
        inside = (place + offset >= 0) & (place + offset < ordered.numel())
        assert torch.equal(stepped[inside], ordered[(place + offset)[inside]]), (dtype, toward)
    assert torch.equal(_neighbour(every, torch.zeros(every.shape)).view(torch.int16), every.view(torch.int16))


def test_the_neighbour_matches_nextafter_in_float32():
    x = torch.cat([torch.randn(4096), torch.tensor([0.0, -0.0, 1e-45, -1e-45])])
    for toward in (1.0, -1.0):
        expected = torch.nextafter(x, torch.full_like(x, toward * float("inf")))
        assert torch.equal(_neighbour(x, torch.full_like(x, toward)), expected), toward


@pytest.mark.parametrize("count", [1, 7, 8, 9, 1000])
def test_the_bits_unpack_to_the_mask_they_were_packed_from(count):
    mask = torch.rand(count, generator=torch.Generator().manual_seed(count)) < 0.3
    packed = _pack(mask)
    assert packed.dtype == torch.uint8 and packed.numel() == (count + 7) // 8
    assert torch.equal(_unpack(packed, count), mask)


def test_a_rank_four_record_holds_its_corrections_as_bits():
    """At rank 4 one element in a few dozen needs correcting, so a bit per element is smaller than a position and a
    value per element corrected, and the restore through the bits is exact (issue #1048)."""
    model = _stub()
    held = _held(model)
    undo = WeightUndo()
    _edit(model, _direction(256, rank=4), undo, alpha=1.5)
    summary = undo.summary()
    undo.restore()
    _same(model, held)
    assert summary["writes_held_as_bits"] > 0, summary
    assert summary["elements_corrected_by_bit"] > 0, summary
    assert summary["elements_corrected_by_bit"] + summary["elements_held_by_position"] == \
        summary["elements_corrected"], summary
    # Most corrections are one step of the dtype; the rest are held by position.
    assert summary["elements_held_by_position"] < summary["elements_corrected_by_bit"], summary


def test_a_record_with_few_corrections_keeps_them_by_position():
    """A change so small that almost nothing needs correcting is held by position, which is then the smaller form."""
    target = (torch.randn(256, 256) * 0.05).to(torch.bfloat16)
    old = target.clone()
    left = torch.zeros(256, 1)
    left[0, 0] = 1.0
    undo = WeightUndo()
    new = undo.record(target, old.float() + left @ torch.randn(1, 256) * 1e-3, left=left)
    target.copy_(new)
    assert undo.summary()["writes_held_as_bits"] == 0, undo.summary()
    undo.restore()
    assert torch.equal(target, old)


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_weight_read_in_many_blocks_is_put_back_bit_for_bit(monkeypatch, side):
    """The record and the restore read a weight a block of rows at a time; with blocks of eight rows over a weight
    whose row count is not a multiple of eight, the bits of every block and the last short one land where they
    belong (PR #1053 review round 1)."""
    from ablator.edit import undo as undo_module

    monkeypatch.setattr(undo_module, "BLOCK_ELEMENTS", 1000)
    g = torch.Generator().manual_seed(3)
    target = (torch.randn(100, 256, generator=g) * 0.05).to(torch.bfloat16)
    old = target.clone()
    basis, _ = torch.linalg.qr(torch.randn(256 if side == "right" else 100, 4, generator=g))
    if side == "left":
        change = basis @ torch.randn(4, 256, generator=g) * 0.05
        kw = {"left": basis}
    else:
        change = torch.randn(100, 4, generator=g) @ basis.T * 0.05
        kw = {"right": basis.T}
    undo = WeightUndo()
    target.copy_(undo.record(target, old.float() + change, **kw))
    assert len(undo_module._row_blocks(target)) == 13
    assert undo.summary()["writes_held_as_bits"] == 1, undo.summary()
    undo.restore()
    assert torch.equal(target, old)


def test_strength_search_save_restore_and_trial_generate_oom_release_offload(monkeypatch):
    """Issue #1501: StrengthSearch._save wires model into WeightUndo, and _restore / _trial_generate OOM paths
    always invoke release_after_failed_forward(self.model)."""
    from ablator import expert_offload, generation
    from ablator.edit.search import StrengthSearch

    model = _stub()
    s = object.__new__(StrengthSearch)
    s.model = model
    s.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    s.trial_server = None
    s.trial_batch = "all"
    s._trial_batch_fit = None
    s._trial_batch_halvings = []
    s._trial_batch_used = None
    s.max_new_tokens = 4
    s._snapshot = None
    s._maybe_populate_hot_experts = lambda: None

    # 1) _save passes model=self.model to WeightUndo.
    s._save()
    assert s._snapshot is not None
    assert s._snapshot._model is model

    # 2) _restore calls release_after_failed_forward(model) before snapshot.restore().
    order: list[str] = []
    monkeypatch.setattr(
        expert_offload,
        "release_after_failed_forward",
        lambda m: (order.append(f"release:{m is model}"), {"modules_offloaded": 0, "prefetches_dropped": 0})[1],
    )
    orig_restore = s._snapshot.restore
    monkeypatch.setattr(s._snapshot, "restore", lambda: (order.append("restore"), orig_restore())[1])
    s._restore()
    assert order == ["release:True", "restore"]

    # 3) _trial_generate calls release_after_failed_forward on OOM during batch halving AND on size==1 re-raise.
    release_calls: list[bool] = []
    monkeypatch.setattr(
        expert_offload,
        "release_after_failed_forward",
        lambda m: (release_calls.append(m is model), {"modules_offloaded": 1, "prefetches_dropped": 1})[1],
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def _oom_then_ok(m, tok, prompts, *, batch_size, **kw):
        if batch_size > 1:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return SimpleNamespace(responses=["ok"] * len(prompts))

    monkeypatch.setattr(generation, "generate_responses", _oom_then_ok)
    out = s._trial_generate(["p1", "p2"])
    assert out == ["ok", "ok"]
    assert release_calls == [True]
    assert s._trial_batch_fit == 1

    # At size == 1, OOM still releases offloaded weights before re-raising.
    release_calls.clear()
    monkeypatch.setattr(
        generation,
        "generate_responses",
        lambda *a, **k: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("OOM at batch=1")),
    )
    with pytest.raises(torch.cuda.OutOfMemoryError):
        s._trial_generate(["p1"])
    assert release_calls == [True]
