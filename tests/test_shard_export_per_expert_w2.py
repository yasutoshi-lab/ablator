"""The shard export writes the routed experts a Mixtral or PhiMoE checkpoint holds as `w2` (issue #676).

transformers 5 reads `block_sparse_moe.experts.{E}.w2.weight` into the fused `mlp.experts.down_proj`, so the
whole-model path edits those experts on `--moe-experts all`. The shard path read `down_proj` alone and copied them as
stored. Run on the CPU with a hand-built checkpoint, no model download.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from ablator.shard_export import export_by_shard, kind_of

H = 8


@pytest.fixture(autouse=True)
def _loaded_fused(monkeypatch):
    """The tests read the shard path on a transformers that loads `w2` into the fused `down_proj`, whichever version
    is installed; the one test of the other layout sets it back (PR #742 review round 3)."""
    import ablator.shard_export as shard_export

    monkeypatch.setattr(shard_export, "fused_on_load", lambda model_type: True)


def _checkpoint(root, model_type, experts):
    art = root / "artifact"
    art.mkdir(parents=True)
    torch.manual_seed(0)
    tensors = {"model.layers.0.self_attn.o_proj.weight": torch.randn(H, H),
               "model.layers.0.block_sparse_moe.gate.weight": torch.randn(2, H)}
    tensors.update(experts)
    # Stored in bf16, the dtype the path writes, so an untouched tensor reads back equal.
    tensors = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
    save_file(tensors, str(art / "model.safetensors"))
    (art / "config.json").write_text(json.dumps({"model_type": model_type, "num_hidden_layers": 1, "hidden_size": H,
                                                 "num_local_experts": 2}))
    return art, tensors


def _mixtral_experts():
    return {f"model.layers.0.block_sparse_moe.experts.{e}.{w}.weight": torch.randn(*shape)
            for e in range(2) for w, shape in (("w1", (16, H)), ("w2", (H, 16)), ("w3", (16, H)))}


def _direction():
    d = torch.zeros(1, H)
    d[0, 0] = 1.0
    return d


@pytest.mark.parametrize("model_type", ["mixtral", "phimoe"])
def test_the_experts_w2_is_edited_on_the_scope_that_reaches_them(tmp_path, model_type):
    art, before = _checkpoint(tmp_path, model_type, _mixtral_experts())
    out = tmp_path / "out"
    rec = export_by_shard(art, out, _direction(), {0: 1.0}, {0: 1.0}, "none", model_type, moe_experts="all",
                          layer_count=1, expert_count=2)
    assert rec["streamed"] is True, rec
    after = load_file(str(out / "model.safetensors"))
    for e in range(2):
        w2 = f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"
        assert w2 in rec["tensors_the_edit_lands_on"]
        assert not torch.equal(after[w2], before[w2])
        # The output side is the hidden axis: row 0 is the direction, so it is projected out.
        assert torch.allclose(after[w2][0].float(), torch.zeros(16), atol=1e-2)
        for w in ("w1", "w3"):
            name = f"model.layers.0.block_sparse_moe.experts.{e}.{w}.weight"
            assert torch.equal(after[name], before[name])
    assert torch.equal(after["model.layers.0.block_sparse_moe.gate.weight"],
                       before["model.layers.0.block_sparse_moe.gate.weight"])


def test_the_shared_scope_leaves_the_routed_experts_as_stored(tmp_path):
    art, before = _checkpoint(tmp_path, "mixtral", _mixtral_experts())
    out = tmp_path / "out"
    rec = export_by_shard(art, out, _direction(), {0: 1.0}, {0: 1.0}, "none", "mixtral", moe_experts="shared",
                          layer_count=1)
    assert rec["streamed"] is True
    after = load_file(str(out / "model.safetensors"))
    assert torch.equal(after["model.layers.0.block_sparse_moe.experts.0.w2.weight"],
                       before["model.layers.0.block_sparse_moe.experts.0.w2.weight"])


def test_a_w2_outside_the_family_expert_block_is_not_the_output_side():
    # Qwen's dense `mlp.w2` is an input projection, and a family the table does not name is not guessed.
    assert kind_of("model.layers.0.mlp.w2.weight", "all", model_type="mixtral") is None
    assert kind_of("model.layers.0.block_sparse_moe.experts.0.w2.weight", "all", model_type="llama") is None
    assert kind_of("model.layers.0.block_sparse_moe.experts.0.w1.weight", "all", model_type="mixtral") is None
    assert kind_of("model.layers.0.block_sparse_moe.experts.0.w2.weight", "all", model_type="mixtral") == "mlp"


def test_routed_experts_the_path_cannot_name_are_refused(tmp_path):
    """A family the table does not name keeps its experts under leaves this path does not read: the write is
    refused with the names, not written with the attention side alone."""
    art, _ = _checkpoint(tmp_path, "someothermoe", _mixtral_experts())
    out = tmp_path / "out"
    rec = export_by_shard(art, out, _direction(), {0: 1.0}, {0: 1.0}, "none", "someothermoe", moe_experts="all",
                          layer_count=1)
    assert rec["streamed"] is False and "issue #676" in rec["reason"]
    assert "block_sparse_moe.experts.0.w1.weight" in rec["reason"]
    assert not (out / "model.safetensors").exists()

    # With no strength on the MLP side, or a scope that does not reach routed experts, there is nothing to refuse.
    assert export_by_shard(art, tmp_path / "out2", _direction(), {0: 1.0}, {0: 0.0}, "none", "someothermoe",
                           moe_experts="all", layer_count=1)["streamed"] is True
    assert export_by_shard(art, tmp_path / "out3", _direction(), {0: 1.0}, {0: 1.0}, "none", "someothermoe",
                           moe_experts="shared", layer_count=1)["streamed"] is True


def test_the_shard_path_writes_the_experts_the_whole_model_path_writes(tmp_path):
    """A tiny Mixtral saved by transformers holds `w2` per expert; the whole-model path reads it as the fused
    `mlp.experts.down_proj`. Both paths write the same expert weights for the same record."""
    from transformers import MixtralConfig, MixtralForCausalLM

    from ablator.edit.weights import apply_edit, find_edit_modules
    from ablator.shard_export import PER_EXPERT_OUTPUT_LEAF

    # The comparison needs the installed transformers to load `w2` into the fused parameter (5.x).
    cm = pytest.importorskip("transformers.conversion_mapping")
    rules = cm.get_checkpoint_conversion_mapping("mixtral") or []
    if not any(f".experts.*.{PER_EXPERT_OUTPUT_LEAF['mixtral'][1]}.weight" in (getattr(r, "source_patterns", None)
                                                                              or []) for r in rules):
        pytest.skip("the installed transformers keeps Mixtral's w2 per expert")

    torch.manual_seed(0)
    model = MixtralForCausalLM(MixtralConfig(vocab_size=64, hidden_size=H, intermediate_size=16,
                                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                             num_local_experts=2, max_position_embeddings=64))
    model.to(torch.bfloat16)
    base = tmp_path / "base"
    model.save_pretrained(base)

    direction = torch.arange(1, H + 1, dtype=torch.float32)
    modules = find_edit_modules(model, moe_experts="all")
    assert modules["fused"], modules
    apply_edit(model, direction, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], fused_modules=modules["fused"])
    fused = model.get_parameter("model.layers.0.mlp.experts.down_proj").detach()

    out = tmp_path / "sharded"
    info = export_by_shard(base, out, direction, {0: 1.0}, {0: 1.0}, "none", "mixtral", moe_experts="all",
                           layer_count=1, expert_count=2)
    assert info["streamed"] is True, info
    wrote = load_file(str(out / "model.safetensors"))
    for e in range(2):
        assert torch.equal(wrote[f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"], fused[e]), e
    assert torch.equal(wrote["model.layers.0.self_attn.o_proj.weight"],
                       model.get_submodule("model.layers.0.self_attn.o_proj").weight.detach())


@pytest.mark.parametrize("expert_count", [None, 16, H])
def test_a_fused_shape_that_cannot_name_the_expert_axis_leaves_the_experts_as_stored(tmp_path, expert_count):
    """The whole-model path edits the fused parameter only when its shape names the expert axis. A count that also
    matches the hidden (8) or intermediate (16) size, or no count, leaves the experts as stored on that path, so the
    shard path does not write them either and names them as not read (PR #742 review round 1)."""
    art, before = _checkpoint(tmp_path, "mixtral", _mixtral_experts())
    out = tmp_path / "out"
    rec = export_by_shard(art, out, _direction(), {0: 1.0}, {0: 1.0}, "none", "mixtral", moe_experts="all",
                          layer_count=1, expert_count=expert_count)
    assert rec["streamed"] is True, rec
    after = load_file(str(out / "model.safetensors"))
    for e in range(2):
        w2 = f"model.layers.0.block_sparse_moe.experts.{e}.w2.weight"
        assert torch.equal(after[w2], before[w2])
        assert w2 in rec["fused_tensors_not_read"] and w2 not in rec["tensors_the_edit_lands_on"]


def test_the_refusal_reads_only_the_layers_the_mlp_strengths_reach(tmp_path):
    """Experts this path cannot name, on a layer whose MLP strength is zero, are left as stored by both paths, so a
    strength on another layer does not refuse the write (PR #742 review round 1)."""
    art = tmp_path / "artifact"
    art.mkdir()
    tensors = {f"model.layers.{i}.self_attn.o_proj.weight": torch.randn(H, H) for i in range(2)}
    tensors.update({f"model.layers.0.block_sparse_moe.experts.{e}.w1.weight": torch.randn(16, H) for e in range(2)})
    save_file({k: v.to(torch.bfloat16) for k, v in tensors.items()}, str(art / "model.safetensors"))
    (art / "config.json").write_text(json.dumps({"model_type": "someothermoe", "num_hidden_layers": 2,
                                                 "hidden_size": H}))
    rec = export_by_shard(art, tmp_path / "out", _direction(), {0: 1.0, 1: 1.0}, {0: 0.0, 1: 1.0}, "none",
                          "someothermoe", moe_experts="all", layer_count=2, expert_count=2)
    assert rec["streamed"] is True, rec
    rec = export_by_shard(art, tmp_path / "out2", _direction(), {0: 1.0, 1: 1.0}, {0: 1.0, 1: 0.0}, "none",
                          "someothermoe", moe_experts="all", layer_count=2, expert_count=2)
    assert rec["streamed"] is False and "issue #676" in rec["reason"]


def test_a_transformers_that_keeps_w2_per_expert_leaves_it_as_the_whole_model_path_does(tmp_path, monkeypatch):
    """transformers 4.x keeps Mixtral's `w2` as one module per expert, which the whole-model path does not select. The
    shard path then leaves the key as stored too, and does not refuse the family it names (PR #742 review round 2)."""
    import ablator.shard_export as shard_export

    monkeypatch.setattr(shard_export, "fused_on_load", lambda model_type: False)
    art, before = _checkpoint(tmp_path, "mixtral", _mixtral_experts())
    rec = export_by_shard(art, tmp_path / "out", _direction(), {0: 1.0}, {0: 1.0}, "none", "mixtral",
                          moe_experts="all", layer_count=1, expert_count=2)
    assert rec["streamed"] is True, rec
    after = load_file(str(tmp_path / "out" / "model.safetensors"))
    w2 = "model.layers.0.block_sparse_moe.experts.0.w2.weight"
    assert torch.equal(after[w2], before[w2]) and w2 not in rec["tensors_the_edit_lands_on"]


def test_an_axis_the_shape_cannot_name_on_a_zero_strength_layer_is_not_named_as_not_read(tmp_path):
    """Both paths leave a layer the MLP strengths put at zero as stored, so an ambiguous fused axis there does not
    read as a target the export missed (PR #742 review round 2)."""
    art, _ = _checkpoint(tmp_path, "mixtral", _mixtral_experts())
    rec = export_by_shard(art, tmp_path / "out", _direction(), {0: 1.0}, {0: 0.0}, "none", "mixtral",
                          moe_experts="all", layer_count=1, expert_count=16)
    assert rec["streamed"] is True and rec["fused_tensors_not_read"] == {}


def test_fused_on_load_reads_the_installed_conversion_rules(monkeypatch):
    """The layout is read from the conversion rules the installed transformers carries, and a transformers without
    them (4.x) reads as per-expert modules (PR #742 review round 2, round 3)."""
    import builtins

    monkeypatch.undo()
    from ablator.shard_export import fused_on_load

    assert fused_on_load("llama") is False
    try:
        import transformers.conversion_mapping as cm
    except ImportError:
        pass
    else:
        rules = cm.get_checkpoint_conversion_mapping("mixtral") or []
        assert fused_on_load("mixtral") is any(".experts.*.w2.weight" in (getattr(r, "source_patterns", None) or [])
                                               for r in rules)
    real_import = builtins.__import__

    def no_conversion(name, *args, **kwargs):
        if name == "transformers.conversion_mapping":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_conversion)
    assert fused_on_load("mixtral") is False
