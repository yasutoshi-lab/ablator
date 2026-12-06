"""issue #380: every post-norm family is edited with its gain correction, and a family whose correction is not
read is refused by name instead of edited with the plain projection.

The models are tiny ones built on CPU from the transformers configs, so the suite stays inside the five-minute
rule and no checkpoint is downloaded."""
import pytest
import torch
import transformers as T

from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas
from ablator.shard_export import gain_name

COMMON = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
          "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8, "pad_token_id": 0, "eos_token_id": 1,
          "bos_token_id": 2}
# Each family's model, and the norms its decoder layer puts each side's output through before the residual.
FAMILIES = {
    "olmo3": (lambda: T.Olmo3ForCausalLM(T.Olmo3Config(**COMMON)),
              "post_attention_layernorm", "post_feedforward_layernorm"),
    "exaone4": (lambda: T.Exaone4ForCausalLM(T.Exaone4Config(**COMMON)),
                "post_attention_layernorm", "post_feedforward_layernorm"),
    "glm4": (lambda: T.Glm4ForCausalLM(T.Glm4Config(**COMMON)),
             "post_self_attn_layernorm", "post_mlp_layernorm"),
    "gemma4_text": (lambda: T.Gemma4ForCausalLM(T.Gemma4TextConfig(
        **COMMON, hidden_size_per_layer_input=0, num_global_key_value_heads=4, global_head_dim=8)),
        "post_attention_layernorm", "post_feedforward_layernorm"),
}


def _left_after_the_norm(model, attn_norm: str, mlp_norm: str) -> dict[str, float]:
    """The share of the direction left in each side's update after its post-norm, with the edit at alpha 1."""
    for layer in model.model.layers:
        for norm in (attn_norm, mlp_norm):
            getattr(layer, norm).weight.data = torch.rand(32) * 2 + 0.1
    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    assert gammas, "the family is read as post-norm"
    r = torch.randn(32)
    r = r / r.norm()
    apply_edit(model, r, attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
               attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas)
    outs = {}
    layer = model.model.layers[0]
    getattr(layer, attn_norm).register_forward_hook(lambda m, i, o: outs.__setitem__("attn", o))
    getattr(layer, mlp_norm).register_forward_hook(lambda m, i, o: outs.__setitem__("mlp", o))
    with torch.no_grad():
        model(torch.randint(3, 64, (1, 8)))
    return {k: float((v @ r).norm() / v.norm()) for k, v in outs.items()}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_direction_is_gone_from_each_update_after_its_post_norm(family):
    build, attn_norm, mlp_norm = FAMILIES[family]
    torch.manual_seed(0)
    model = build().float().eval()
    left = _left_after_the_norm(model, attn_norm, mlp_norm)
    assert left["attn"] < 1e-4 and left["mlp"] < 1e-4, left


def test_glm4_reads_its_own_norms_and_not_the_one_before_its_mlp():
    """GLM-4's `post_attention_layernorm` is the norm before the MLP, so the MLP side reads `post_mlp_layernorm`."""
    torch.manual_seed(0)
    model = T.Glm4ForCausalLM(T.Glm4Config(**COMMON)).eval()
    layer = model.model.layers[0]
    layer.post_mlp_layernorm.weight.data = torch.full((32,), 3.0)
    layer.post_attention_layernorm.weight.data = torch.full((32,), 5.0)
    gammas = resolve_gammas(model, find_edit_modules(model))
    assert torch.equal(gammas["mlp"][0], torch.full((32,), 3.0))
    names = {f"model.layers.0.{n}.weight" for n in ("post_self_attn_layernorm", "post_attention_layernorm",
                                                    "post_mlp_layernorm")}
    assert gain_name("model.layers.0.mlp.down_proj.weight", names, "mlp", "glm4") == \
        "model.layers.0.post_mlp_layernorm.weight"
    assert gain_name("model.layers.0.self_attn.o_proj.weight", names, "attn", "glm4") == \
        "model.layers.0.post_self_attn_layernorm.weight"


def test_a_post_norm_family_the_table_does_not_name_is_refused():
    torch.manual_seed(0)
    model = T.Olmo3ForCausalLM(T.Olmo3Config(**COMMON)).eval()
    model.config.model_type = "olmo_unlisted"
    with pytest.raises(ValueError, match="post-norm correction is not read for this family"):
        resolve_gammas(model, find_edit_modules(model))


def test_a_pre_norm_family_reads_no_gain():
    torch.manual_seed(0)
    model = T.LlamaForCausalLM(T.LlamaConfig(**COMMON)).eval()
    assert resolve_gammas(model, find_edit_modules(model)) == {}


def test_a_gemma4_moe_layer_is_refused_on_its_mlp_side():
    """The MLP side of a Gemma 4 MoE layer passes a norm of a sum, so no single gain makes the projection exact."""
    torch.manual_seed(0)
    model = T.Gemma4ForCausalLM(T.Gemma4TextConfig(
        **COMMON, hidden_size_per_layer_input=0, num_global_key_value_heads=4, global_head_dim=8,
        enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=16)).eval()
    assert getattr(model.model.layers[0], "post_feedforward_layernorm_2", None) is not None
    with pytest.raises(ValueError, match="norm of the dense MLP's and the experts' outputs summed"):
        resolve_gammas(model, find_edit_modules(model))


def test_the_shard_path_refuses_the_same_checkpoints(tmp_path):
    """The shard path reads names, not modules, and refuses what the whole-model path refuses (issue #380)."""
    from safetensors.torch import save_file

    from ablator.shard_export import export_by_shard

    def checkpoint(dir, extra):
        dir.mkdir()
        tensors = {"model.layers.0.self_attn.o_proj.weight": torch.ones(4, 4),
                   "model.layers.0.mlp.down_proj.weight": torch.ones(4, 4)}
        tensors.update({f"model.layers.0.{n}.weight": torch.ones(4) for n in extra})
        save_file(tensors, dir / "model.safetensors")
        return dir

    unlisted = checkpoint(tmp_path / "unlisted", ["post_feedforward_layernorm"])
    info = export_by_shard(unlisted, tmp_path / "out-unlisted", torch.ones(4), {0: 1.0}, {0: 1.0}, "none",
                           "olmo_unlisted")
    assert info["streamed"] is False and "post-norm correction is not read" in info["reason"]
    assert not (tmp_path / "out-unlisted").exists()

    moe = checkpoint(tmp_path / "moe", ["post_attention_layernorm", "post_feedforward_layernorm",
                                        "post_feedforward_layernorm_1", "post_feedforward_layernorm_2"])
    info = export_by_shard(moe, tmp_path / "out-moe", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "gemma4_text")
    assert info["streamed"] is False and "outputs summed" in info["reason"]
    assert not (tmp_path / "out-moe").exists()
