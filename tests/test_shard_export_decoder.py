"""The shard path edits the text decoder's layers only, as the whole-model path does (issue #260).

A vision tower's `encoder.layers.N.self_attn.out_proj`, a `visual.blocks.N.mlp.down_proj` and a layer past the
layer count (a multi-token-prediction layer the loader does not read) carry the leaf names the edit reads. The
checkpoints here are written on CPU from a dict or from a config, so no card and no download are weighed.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file, save_file

from ablator.shard_export import export_by_shard


def _stub_checkpoint(base):
    torch.manual_seed(0)
    tensors = {
        "model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4),
        "model.layers.0.mlp.down_proj.weight": torch.randn(4, 8),
        "model.layers.1.self_attn.o_proj.weight": torch.randn(4, 4),
        "model.layers.1.mlp.down_proj.weight": torch.randn(4, 8),
        # A layer past the count of 2: the loader does not read it, so the whole-model path does not edit it.
        "model.layers.2.self_attn.o_proj.weight": torch.randn(4, 4),
        "mtp.layers.0.mlp.down_proj.weight": torch.randn(4, 8),
        # Widths the direction does not match: an edit on them fails instead of leaving them as they were read.
        "model.vision_tower.encoder.layers.0.self_attn.out_proj.weight": torch.randn(6, 6),
        "visual.blocks.0.mlp.down_proj.weight": torch.randn(6, 6),
    }
    tensors = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
    base.mkdir()
    save_file(tensors, base / "model.safetensors")
    return tensors


def test_projections_outside_the_decoder_are_written_as_read(tmp_path):
    source = _stub_checkpoint(tmp_path / "base")
    out = tmp_path / "out"
    alphas = {0: 1.0, 1: 1.0, 2: 1.0}
    info = export_by_shard(tmp_path / "base", out, torch.arange(1, 5, dtype=torch.float32), alphas, alphas,
                           "none", "llama", layer_count=2)
    assert info["streamed"], info
    assert info["decoder_prefix"] == "model.layers"
    wrote = load_file(out / "model.safetensors")
    edited = {"model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight",
              "model.layers.1.self_attn.o_proj.weight", "model.layers.1.mlp.down_proj.weight"}
    assert set(info["tensors_the_edit_lands_on"]) == edited
    for name, before in source.items():
        if name in edited:
            assert not torch.equal(wrote[name], before), name
        else:
            assert torch.equal(wrote[name], before), name
    assert set(info["projections_outside_the_decoder"]) == set(source) - edited


def test_a_checkpoint_with_no_decoder_layer_is_not_streamed(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    save_file({"visual.blocks.0.mlp.down_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
              base / "model.safetensors")
    info = export_by_shard(base, tmp_path / "out", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "llama")
    assert not info["streamed"] and "issue #260" in info["reason"]


def test_the_decoder_prefix_is_the_text_one_when_a_vision_tower_sits_beside_it():
    from ablator.shard_export import decoder_prefix

    names = ["model.vision_tower.encoder.layers.0.self_attn.out_proj.weight",
             "model.language_model.layers.0.self_attn.o_proj.weight"]
    assert decoder_prefix(names) == "model.language_model.layers"
    assert decoder_prefix(["language_model.model.layers.3.mlp.down_proj.weight"]) == "language_model.model.layers"


def test_a_saved_gemma3_vlm_is_written_as_the_whole_model_path_writes_it(tmp_path):
    gemma3 = pytest.importorskip("transformers.models.gemma3")
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

    from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas

    torch.manual_seed(0)
    text = gemma3.Gemma3TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=8)
    vision = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                image_size=28, patch_size=14)
    config = gemma3.Gemma3Config(text_config=text.to_dict(), vision_config=vision.to_dict(), mm_tokens_per_image=4)
    model = gemma3.Gemma3ForConditionalGeneration(config).eval().to(torch.bfloat16)
    base = tmp_path / "base"
    model.save_pretrained(base)
    saved = load_file(base / "model.safetensors")

    direction = torch.randn(32)
    alphas = {0: 1.0, 1: 0.5}
    modules = find_edit_modules(model)
    apply_edit(model, direction, attn_alphas=alphas, mlp_alphas=alphas, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], gammas=resolve_gammas(model, modules))
    whole = {n: p.detach() for n, p in model.state_dict().items()}

    info = export_by_shard(base, tmp_path / "out", direction, alphas, alphas, "none", "gemma3")
    assert info["streamed"], info
    wrote = load_file(tmp_path / "out" / "model.safetensors")
    assert info["tensors_the_edit_lands_on"]
    assert not any("vision" in n for n in info["tensors_the_edit_lands_on"])
    for name in info["tensors_the_edit_lands_on"]:
        # The checkpoint and the loaded model can name the decoder under different paths across releases, so the
        # whole-model tensor is read by the name the loaded model gives the same module.
        match = [n for n in whole if n.endswith(name.split("layers.", 1)[1]) and "language_model" in n
                 and n.split("layers.", 1)[0].count("vision") == 0]
        assert len(match) == 1, (name, match)
        assert torch.equal(wrote[name], whole[match[0]]), name
    for name, before in saved.items():
        if "vision" in name:
            assert torch.equal(wrote[name], before), name


def test_an_excluded_projection_in_a_wider_dtype_is_named_as_rounded_with_its_shard(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    torch.manual_seed(0)
    source = {"model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4),
              "model.vision_tower.encoder.layers.0.self_attn.out_proj.weight": torch.randn(6, 6)}
    save_file(source, base / "model.safetensors")
    info = export_by_shard(base, tmp_path / "out", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "llama")
    wrote = load_file(tmp_path / "out" / "model.safetensors")
    vision = "model.vision_tower.encoder.layers.0.self_attn.out_proj.weight"
    assert torch.equal(wrote[vision], source[vision].to(torch.bfloat16))
    assert info["projections_outside_the_decoder"] == [vision]
    assert "rounded to BF16" in info["projections_outside_the_decoder_read_as"]
    assert info["source_dtypes_mixed_on_write"]["model.safetensors"]["read_as"] == ["F32"]
