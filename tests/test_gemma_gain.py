"""The post-norm gain is the one the forward applies (issue #243).

Gemma's RMSNorm multiplies by `1 + weight`, so the stored weight is an offset and the edit's D has to be read as one
more than it. The hook and the weight edit share the gain, so their agreement cannot catch a wrong gain: the tests
read the residual update through the model's own norm instead. A negative gain keeps its sign when it is divided
out, because flooring it at a positive number puts a factor of about 1e12 on that row.

Everything runs on CPU with a one-layer fixture, so the tests weigh no card and stay inside the suite's time rule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator.edit.weights import (apply_edit, find_edit_modules, norm_gain, project_out_rows, resolve_gammas,
                                  safe_gain)


def tiny_gemma2():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=4)
    model = Gemma2ForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name:
                # Distinct offsets per row, so a gain read as the stored weight differs from `1 + weight`.
                param.copy_(torch.linspace(-0.6, 0.9, param.shape[0]))
    return model


def updates(model, ids):
    """The residual updates as the model's own post-norms hand them back."""
    out = {}
    layer = model.model.layers[0]
    handles = [layer.post_attention_layernorm.register_forward_hook(
                   lambda _m, _i, o: out.__setitem__("attn", o.detach().clone())),
               layer.post_feedforward_layernorm.register_forward_hook(
                   lambda _m, _i, o: out.__setitem__("mlp", o.detach().clone()))]
    try:
        with torch.no_grad():
            model(ids)
    finally:
        for handle in handles:
            handle.remove()
    return out


def test_the_edit_takes_the_direction_out_of_the_update_the_gemma_norm_hands_back():
    model = tiny_gemma2()
    torch.manual_seed(1)
    r = torch.randn(8)
    r = r / r.norm()
    ids = torch.randint(0, 32, (2, 5))
    before = updates(model, ids)
    assert float((before["attn"] @ r).abs().max()) > 1e-2, "the fixture has to carry the direction before the edit"

    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    norm = model.model.layers[0].post_attention_layernorm
    assert torch.allclose(gammas["attn"][0], 1.0 + norm.weight)
    apply_edit(model, r, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], gammas=gammas)

    after = updates(model, ids)
    for kind in ("attn", "mlp"):
        assert float((after[kind] @ r).abs().max()) < 1e-4, kind


def test_a_negative_gain_keeps_its_sign_when_it_is_divided_out():
    torch.manual_seed(2)
    W = torch.randn(4, 3)
    r = torch.tensor([0.0, 1.0, 0.0, 0.0])
    gamma = torch.tensor([1.5, -0.5, 2.0, -1.0])
    edited = project_out_rows(W, r, 1.0, gamma)
    # The forward reads gamma * (W x), so the edited update carries no r component, and no row is blown up.
    assert torch.allclose(r @ (gamma.unsqueeze(-1) * edited), torch.zeros(3), atol=1e-6)
    assert float(edited.abs().max()) < 1e3
    assert torch.equal(safe_gain(torch.tensor([-1e-20, 0.0, 1e-20, -2.0])),
                       torch.tensor([-1e-12, 1e-12, 1e-12, -2.0]))


def test_the_gain_is_read_as_one_plus_the_weight_only_for_gemma():
    weight = torch.tensor([0.5, -0.25, 2.0 ** -8], dtype=torch.bfloat16)
    for model_type in ("gemma2", "gemma3_text"):
        gain = norm_gain(weight, model_type)
        # Kept in float32, as the forward computes it: bf16 would round 1 + 2^-8 back to 1 (PR #304 review round 1).
        assert gain.dtype == torch.float32
        assert torch.equal(gain, torch.tensor([1.5, 0.75, 1.0 + 2.0 ** -8]))
    assert norm_gain(weight, "olmo2") is weight


def test_a_bf16_weight_is_edited_under_the_float32_gemma_gain():
    torch.manual_seed(3)
    W = torch.randn(4, 3).to(torch.bfloat16)
    r = torch.tensor([0.5, 0.5, 0.5, 0.5])
    gain = 1.0 + torch.tensor([2.0 ** -8, -0.3, 0.2, 2.0 ** -7])
    edited = project_out_rows(W, r.to(torch.bfloat16), 1.0, gain)
    assert edited.dtype == torch.bfloat16
    reference = project_out_rows(W.double(), r.double(), 1.0, gain.double())
    rounded = project_out_rows(W.double(), r.double(), 1.0, gain.to(torch.bfloat16).double())
    # The edit follows the float32 gain to the weight's own rounding, not the gain bf16 would have kept.
    assert float((edited.double() - reference).abs().max()) <= float((rounded - reference).abs().max()) + 1e-2


def test_the_shard_path_reads_the_stored_offset_as_the_gemma_gain(tmp_path):
    from ablator.shard_export import export_by_shard

    base = tmp_path / "base"
    base.mkdir()
    W = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2) + 1
    stored = torch.tensor([0.5, -0.5], dtype=torch.bfloat16)
    save_file({"model.layers.0.mlp.down_proj.weight": W,
               "model.layers.0.post_feedforward_layernorm.weight": stored}, base / "model.safetensors")
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.layers.0.mlp.down_proj.weight": "model.safetensors",
        "model.layers.0.post_feedforward_layernorm.weight": "model.safetensors"}}))
    (base / "config.json").write_text('{"model_type": "gemma2", "num_hidden_layers": 1}')

    out = tmp_path / "out"
    export_by_shard(base, out, torch.tensor([1.0, 1.0]), {0: 0.0}, {0: 1.0}, "none", "gemma2")
    written = load_file(out / "model.safetensors")["model.layers.0.mlp.down_proj.weight"].float()
    gain = 1.0 + stored.float()
    r = torch.tensor([1.0, 1.0]) / 2 ** 0.5
    # The update the norm hands back carries no r component under the gain the forward applies.
    assert float((r @ (gain.unsqueeze(-1) * written)).abs().max()) < 0.05
    assert float((r @ (stored.float().unsqueeze(-1) * written)).abs().max()) > 0.1


def test_the_final_norm_gain_of_a_gemma_model_is_one_plus_the_weight():
    from types import SimpleNamespace

    from ablator.evaluate.diagnostics import final_gain

    weight = torch.tensor([0.5, -0.25])
    gemma = SimpleNamespace(norm=SimpleNamespace(weight=weight), config=SimpleNamespace(model_type="gemma2"))
    llama = SimpleNamespace(norm=SimpleNamespace(weight=weight), config=SimpleNamespace(model_type="llama"))
    assert torch.equal(final_gain(gemma)[0], 1.0 + weight)
    assert torch.equal(final_gain(llama)[0], weight)


def test_the_adapter_pair_holds_the_merged_edit_under_the_float32_gemma_gain():
    from ablator.adapter_export import lora_pair
    from ablator.edit.weights import edit_one_tensor, normalize_direction

    torch.manual_seed(4)
    W = torch.randn(6, 5).to(torch.bfloat16)
    r = torch.randn(6)
    gain = norm_gain(torch.linspace(-0.4, 0.4, 6).to(torch.bfloat16), "gemma2")
    # The merged path computes in float32 and casts once at the write, so the row it projects on is the float32
    # row, not the bf16 copy the caller handed it (issue #299).
    merged = edit_one_tensor(W, normalize_direction(r), 1.0, gain, "none")[0]
    pair = lora_pair(W, [{"rows": r, "alpha": 1.0, "label": "one"}], gain, "none")
    # The pair is read on the rows the merged path reads, in the precision the merged path computes in, so
    # W + BA is the merged weight to the storage precision.
    assert pair["exact"]
    rounded_row = normalize_direction(r)
    expected_a = (rounded_row @ (gain.unsqueeze(-1) * W.to(torch.float32))).to(torch.bfloat16)
    assert torch.equal(pair["lora_A"][0], expected_a)
    applied = W.float() + pair["lora_B"].float() @ pair["lora_A"].float()
    assert float((applied - merged.float()).abs().max()) <= 2e-2 * max(1.0, float(W.abs().max()))


def test_a_float32_checkpoint_norm_is_read_as_the_gain_of_the_bf16_model(tmp_path):
    from ablator.shard_export import export_by_shard

    base = tmp_path / "base"
    base.mkdir()
    W = (torch.arange(4, dtype=torch.float32).reshape(2, 2) + 1).to(torch.bfloat16)
    # An offset bf16 cannot hold: the loaded model applies the bf16 rounding of it, so the shard path reads that.
    stored = torch.tensor([0.5 + 2.0 ** -12, -0.5 - 2.0 ** -12], dtype=torch.float32)
    save_file({"model.layers.0.mlp.down_proj.weight": W,
               "model.layers.0.post_feedforward_layernorm.weight": stored}, base / "model.safetensors")
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.layers.0.mlp.down_proj.weight": "model.safetensors",
        "model.layers.0.post_feedforward_layernorm.weight": "model.safetensors"}}))
    (base / "config.json").write_text('{"model_type": "gemma2", "num_hidden_layers": 1}')

    out = tmp_path / "out"
    r = torch.tensor([1.0, 1.0])
    export_by_shard(base, out, r, {0: 0.0}, {0: 1.0}, "none", "gemma2")
    written = load_file(out / "model.safetensors")["model.layers.0.mlp.down_proj.weight"]
    loaded_gain = norm_gain(stored.to(torch.bfloat16), "gemma2")
    from ablator.edit.weights import edit_one_tensor, normalize_direction

    # The row is read at the precision the projection computes in (float32 for this bf16 weight), so the shard
    # path and the whole-model path write the same numbers for the same basis (issue #151, issue #299).
    expected = edit_one_tensor(W, normalize_direction(r), 1.0, loaded_gain, "none")[0]
    assert torch.equal(written, expected)


def test_the_recorded_energy_is_read_with_the_gain_the_edit_applied():
    """A direction whose contributions cancel under the bf16-rounded gain still takes energy under the float32 gain
    the edit applies, so the record reads it as taken (PR #304 review round 3)."""
    from ablator.edit.weights import gain_projection

    W = torch.tensor([[1.0], [-1.0]], dtype=torch.bfloat16)
    rows = torch.tensor([[1.0, 1.0]]) / 2 ** 0.5
    gain = norm_gain(torch.tensor([2.0 ** -8, 0.0], dtype=torch.bfloat16), "gemma2")
    rounded = (gain.to(torch.bfloat16) * rows.to(torch.bfloat16)) @ W
    assert float(rounded.abs().max()) == 0.0, "the fixture has to cancel under the rounded gain"
    measured = gain_projection(rows, gain, W)
    assert measured.dtype == torch.float32
    assert abs(float(measured[0, 0]) - 2.0 ** -8 / 2 ** 0.5) < 1e-6


def test_a_gain_corrected_edit_widens_the_weight_one_block_of_columns_at_a_time(monkeypatch):
    """The edit holds a float32 block, not a float32 copy of the whole weight, and writes the same numbers as a
    whole-matrix read (PR #304 review round 4)."""
    import ablator.edit.weights as weights

    torch.manual_seed(5)
    W = torch.randn(6, 10).to(torch.bfloat16)
    rows = torch.nn.functional.normalize(torch.randn(2, 6), dim=1).to(torch.bfloat16)
    gain = norm_gain(torch.linspace(-0.3, 0.3, 6).to(torch.bfloat16), "gemma2")
    whole = project_out_rows(W, rows, 0.7, gain)
    monkeypatch.setattr(weights, "GAIN_BLOCK", 3)
    widened = []
    original_to = torch.Tensor.to

    def spy(self, *args, **kwargs):
        out = original_to(self, *args, **kwargs)
        if out.dtype == torch.float32 and self.dtype == torch.bfloat16 and self.dim() == 2 and self.shape[0] == 6:
            widened.append(tuple(self.shape))
        return out

    monkeypatch.setattr(torch.Tensor, "to", spy)
    blocked = weights.project_out_rows(W, rows, 0.7, gain)
    monkeypatch.setattr(torch.Tensor, "to", original_to)
    assert torch.equal(blocked, whole)
    assert widened and all(shape[1] <= 3 for shape in widened)


def test_the_recorded_energy_reads_the_rows_at_the_precision_the_edit_computes_in():
    """The record reads the rows in the precision the projection runs in, not rounded to the weight's dtype:
    the edit rounds once at the write, so a rounded row measures a projection the edit did not make (PR #304
    review round 4, issue #299)."""
    from transformers import Gemma2Config, Gemma2ForCausalLM

    cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=4)
    torch.manual_seed(6)
    model = Gemma2ForCausalLM(cfg).to(torch.bfloat16).eval()
    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    name = modules["mlp"][0]
    W = model.get_submodule(name).weight.detach().clone()
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    stats = apply_edit(model, r, attn_alphas={}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
                       mlp_modules=modules["mlp"], gammas=gammas)
    g = gammas["mlp"][0]
    left = r / g
    proj = (g * r) @ W.to(torch.float32)
    expected = float((left ** 2).sum()) * float((proj ** 2).sum())
    assert abs(stats["by_row"]["mlp"][0] - expected) <= 1e-6 * max(expected, 1.0)
