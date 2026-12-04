"""An edit on a disk-offloaded model lands on the weights the next forward reads (issue #248).

accelerate's `disk_offload` keeps every parameter as a meta placeholder and reads the values lazily from the
safetensors files in the offload folder, so each lookup answers a new tensor. The edit has to rekey the hook's map
to a plain dict before writing, or it writes into a tensor the hook does not hold. CPU only, with a tiny random
Llama, so the test weighs no card.
"""

from __future__ import annotations

import copy

import torch

from ablator.edit.weights import _OverlayWeightsMap, apply_edit, edit_tensor, find_edit_modules


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    return LlamaForCausalLM(cfg).eval()


def test_an_edit_on_a_disk_offloaded_model_reaches_the_forward(tmp_path):
    from accelerate import disk_offload

    placed = _tiny_llama()
    offloaded = copy.deepcopy(placed)
    disk_offload(offloaded, tmp_path / "offload", execution_device=torch.device("cpu"))
    modules = find_edit_modules(offloaded)
    assert offloaded.get_submodule(modules["attn"][0]).weight.device.type == "meta"

    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    alphas = {0: 1.0, 1: 1.0}
    for model in (placed, offloaded):
        apply_edit(model, r, attn_alphas=alphas, mlp_alphas=alphas, attn_modules=modules["attn"],
                   mlp_modules=modules["mlp"])

    # The tensor the hook hands the next forward carries no r component.
    for name in modules["attn"] + modules["mlp"]:
        assert float((r @ edit_tensor(offloaded, name)).abs().max()) < 1e-5, name
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        assert torch.allclose(offloaded(ids).logits, placed(ids).logits, atol=1e-5)


def test_the_edit_holds_only_the_entries_it_wrote(tmp_path):
    """The rest of a disk-offloaded module stays on disk: the hook's map holds the entries the edit wrote and reads
    every other one from the offload folder (PR #315 review round 1)."""
    from accelerate import disk_offload

    model = _tiny_llama()
    disk_offload(model, tmp_path / "offload", execution_device=torch.device("cpu"))
    modules = find_edit_modules(model)
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    apply_edit(model, r, attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
               attn_modules=modules["attn"], mlp_modules=modules["mlp"])
    for name in modules["attn"] + modules["mlp"]:
        held = model.get_submodule(name)._hf_hook.weights_map
        # An overlay over the lazy reader, holding the written entry alone, not a dict of the module's tensors.
        assert isinstance(held, _OverlayWeightsMap) and not isinstance(held.base, dict)
        assert set(dict.keys(held)) == {"weight"}
    untouched = model.get_submodule("model.layers.0.self_attn.q_proj")._hf_hook.weights_map
    assert not isinstance(untouched, dict)


def test_a_read_that_writes_nothing_keeps_no_offloaded_weight(tmp_path):
    """An adapter export reads the weights and writes none, so the read leaves the lazy map as it was and holds no
    tensor (PR #315 review round 2)."""
    from accelerate import disk_offload

    model = _tiny_llama()
    disk_offload(model, tmp_path / "offload", execution_device=torch.device("cpu"))
    name = find_edit_modules(model)["attn"][0]
    lazy = model.get_submodule(name)._hf_hook.weights_map
    W = edit_tensor(model, name, hold=False)
    assert W.device.type == "cpu" and W.shape == (8, 8)
    assert model.get_submodule(name)._hf_hook.weights_map is lazy
