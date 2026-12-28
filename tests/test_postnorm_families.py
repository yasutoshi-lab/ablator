"""issue #380: every post-norm family is edited with its gain correction, and a family whose correction is not
read is refused by name instead of edited with the plain projection.

The models are tiny ones built on CPU from the transformers configs, so the suite stays inside the ten-minute
rule and no checkpoint is downloaded."""
import pytest
import torch
import transformers as T

from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas
from ablator.shard_export import gain_name


def model_class(name: str):
    """The transformers class, or a skip: the package allows releases older than these families (PR #418 review
    round 1)."""
    found = getattr(T, name, None)
    if found is None:
        pytest.skip(f"this transformers ({T.__version__}) has no {name}")
    return found


COMMON = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
          "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8, "pad_token_id": 0, "eos_token_id": 1,
          "bos_token_id": 2}
# Each family's model, and the norms its decoder layer puts each side's output through before the residual.
FAMILIES = {
    "olmo3": (lambda: model_class("Olmo3ForCausalLM")(model_class("Olmo3Config")(**COMMON)),
              "post_attention_layernorm", "post_feedforward_layernorm"),
    "exaone4": (lambda: model_class("Exaone4ForCausalLM")(model_class("Exaone4Config")(**COMMON)),
                "post_attention_layernorm", "post_feedforward_layernorm"),
    "glm4": (lambda: model_class("Glm4ForCausalLM")(model_class("Glm4Config")(**COMMON)),
             "post_self_attn_layernorm", "post_mlp_layernorm"),
    "gemma4_text": (lambda: model_class("Gemma4ForCausalLM")(model_class("Gemma4TextConfig")(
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
    model = model_class("Glm4ForCausalLM")(model_class("Glm4Config")(**COMMON)).eval()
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
    model = model_class("Olmo3ForCausalLM")(model_class("Olmo3Config")(**COMMON)).eval()
    model.config.model_type = "olmo_unlisted"
    with pytest.raises(ValueError, match="post-norm correction is not read for this family"):
        resolve_gammas(model, find_edit_modules(model))


def test_a_pre_norm_family_reads_no_gain():
    torch.manual_seed(0)
    model = T.LlamaForCausalLM(T.LlamaConfig(**COMMON)).eval()
    assert resolve_gammas(model, find_edit_modules(model)) == {}


def test_a_gemma4_moe_layer_is_refused_on_its_mlp_side_only():
    """The MLP side of a Gemma 4 MoE layer passes a norm of a sum, so no single gain makes the projection exact.
    Its attention side is exact, so an attention-only edit is read (PR #418 review round 1)."""
    from ablator.hooks import AblationHook

    torch.manual_seed(0)
    model = model_class("Gemma4ForCausalLM")(model_class("Gemma4TextConfig")(
        **COMMON, hidden_size_per_layer_input=0, num_global_key_value_heads=4, global_head_dim=8,
        enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=16)).float().eval()
    assert getattr(model.model.layers[0], "post_feedforward_layernorm_2", None) is not None
    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    assert set(gammas["mlp_not_exact"]) == {0, 1} and gammas["attn"][0] is not None
    r = torch.randn(32)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with pytest.raises(ValueError, match="outputs summed"):
        apply_edit(model, r, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
                   mlp_modules=modules["mlp"], gammas=gammas)
    # The refusal comes before any write, so the attention side is not left edited (PR #418 review round 2).
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    apply_edit(model, r, attn_alphas={0: 1.0}, mlp_alphas={0: 0.0}, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], gammas=gammas)
    # The hook runs one strength on both sides of a layer, so a hooked layer reaches the MLP side.
    with pytest.raises(ValueError, match="outputs summed"):
        AblationHook(model, [0], r, {0: 1.0}, gammas=gammas).attach()
    # No hook is left registered by the refused attach.
    assert not any(m._forward_hooks for m in model.modules())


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

    # A tower outside the text decoder is not edited, so its norms do not refuse a pre-norm decoder (PR #418
    # review round 3).
    tower = checkpoint(tmp_path / "tower", [])
    from safetensors.torch import load_file
    held = load_file(tower / "model.safetensors")
    held["model.vision_tower.layers.0.post_feedforward_layernorm.weight"] = torch.ones(4)
    save_file(held, tower / "model.safetensors")
    info = export_by_shard(tower, tmp_path / "out-tower", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "llama")
    assert info["streamed"] is True, info.get("reason")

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
    # The attention side alone is exact, so a run that edits no MLP is written (PR #418 review round 1).
    info = export_by_shard(moe, tmp_path / "out-attn", torch.ones(4), {0: 1.0}, {0: 0.0}, "none", "gemma4_text")
    assert info["streamed"] is True


def _olmo3_with_gain(entry: float):
    torch.manual_seed(0)
    model = FAMILIES["olmo3"][0]().float().eval()
    for layer in model.model.layers:
        layer.post_attention_layernorm.weight.data = torch.ones(32)
        layer.post_feedforward_layernorm.weight.data = torch.ones(32)
    model.model.layers[0].post_attention_layernorm.weight.data[3] = entry
    modules = find_edit_modules(model)
    return model, modules, resolve_gammas(model, modules)


def test_an_output_side_gain_under_the_floor_is_refused_where_the_edit_reaches_it():
    """Issue #975: under raw `post_norm_mode='exact'`, `1/g` cannot be named on an entry under the floor, so an edit
    of that side is refused before any weight is written; a side the edit does not reach is not."""
    from ablator.edit.weights import refuse_not_exact

    model, modules, gammas = _olmo3_with_gain(0.0)
    before = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    r = torch.randn(32)
    with pytest.raises(ValueError, match="issue #975"):
        apply_edit(model, r / r.norm(), attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
                   attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas,
                   post_norm_mode="exact")
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight, before)
    refuse_not_exact(gammas, "attn", 0, 0.0, post_norm_mode="exact")
    refuse_not_exact(gammas, "mlp", 0, 1.0, post_norm_mode="exact")
    with pytest.raises(ValueError, match="an entry 0.0 under the floor"):
        refuse_not_exact(gammas, "attn", 0, 0.5, post_norm_mode="exact")  # the engine hook reads the same check (hooks.AblationHook)


def test_an_output_side_gain_over_the_condition_limit_is_named_in_the_record():
    """Issue #975: a condition over the input side's limit is kept and named, not refused (Gemma 4's post-norm gains
    span it on nearly every layer)."""
    model, modules, gammas = _olmo3_with_gain(1e-4)
    assert set(gammas) == {"attn", "mlp"}
    r = torch.randn(32)
    stats = apply_edit(model, r / r.norm(), attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 0.0},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas)
    read = stats["post_norm_gain"]
    assert read["over_condition_limit"] == ["attn 0"] and read["condition_limit"] == 100.0
    assert set(read["by_side"]["mlp"]) == {0}  # the side at strength 0 is not named


def test_the_shard_path_refuses_an_output_side_gain_under_the_floor(tmp_path):
    """Issue #975 (review round 1): under raw `post_norm_mode='exact'`, the streamed export refuses what the
    whole-model edit refuses, before writing."""
    from safetensors.torch import save_file

    from ablator.shard_export import export_by_shard

    src = tmp_path / "ckpt"
    src.mkdir()
    gain = torch.ones(4)
    gain[1] = 0.0
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(4, 4),
               "model.layers.0.mlp.down_proj.weight": torch.ones(4, 4),
               "model.layers.0.post_attention_layernorm.weight": gain,
               "model.layers.0.post_feedforward_layernorm.weight": torch.ones(4)}, src / "model.safetensors")
    info = export_by_shard(src, tmp_path / "out", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "olmo3",
                           post_norm_mode="exact")
    assert info["streamed"] is False and "issue #975" in info["reason"]
    assert not (tmp_path / "out").exists()
    # the attention side at strength 0 is not reached, so the export goes on
    info = export_by_shard(src, tmp_path / "out-mlp", torch.ones(4), {0: 0.0}, {0: 1.0}, "none", "olmo3",
                           post_norm_mode="exact")
    assert info["streamed"] is True, info.get("reason")
    assert list(info["post_norm_gain"]["by_tensor"]) == ["model.layers.0.mlp.down_proj.weight"]
    assert info["post_norm_gain"]["over_condition_limit"] == []


def test_a_fused_parameter_the_edit_cannot_write_does_not_refuse_the_edit(monkeypatch):
    """Issue #975 (review round 2): a fused parameter the edit skips does not divide by its gain."""
    from ablator.edit import weights

    model, modules, gammas = _olmo3_with_gain(1.0)
    gammas["mlp"][0] = torch.zeros(32)
    entry = {"parameter": "model.layers.0.mlp.down_proj.weight", "axis": None,
             "named": {"shape": [32, 64], "read_as": "no axis"}}
    r = torch.randn(32)
    weights.apply_edit(model, r / r.norm(), attn_alphas={0: 1.0}, mlp_alphas={0: 1.0},
                       attn_modules=modules["attn"], mlp_modules=[], gammas=gammas, fused_modules=[entry])


def test_the_shard_path_does_not_refuse_on_a_fused_tensor_it_leaves_as_stored(tmp_path):
    """Issue #975 (review round 3): a fused tensor whose expert axis the shape cannot name is not written, so its
    gain is not divided by and does not refuse the export."""
    from safetensors.torch import save_file

    from ablator.shard_export import export_by_shard, kind_of

    name = "model.layers.0.mlp.experts.down_proj"
    assert kind_of(name, "all", model_type="olmo3") == "mlp"
    src = tmp_path / "ckpt"
    src.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(4, 4),
               name: torch.ones(4, 4, 4),
               "model.layers.0.post_attention_layernorm.weight": torch.ones(4),
               "model.layers.0.post_feedforward_layernorm.weight": torch.zeros(4)}, src / "model.safetensors")
    info = export_by_shard(src, tmp_path / "out", torch.ones(4), {0: 0.0}, {0: 1.0}, "none", "olmo3",
                           moe_experts="all", layer_count=1)
    assert info["streamed"] is True, info.get("reason")
    assert name in info["fused_tensors_not_read"]


def test_a_module_whose_weight_nothing_holds_does_not_refuse_the_edit():
    """Issue #975 (review round 4): a meta weight no offload hook holds is skipped, so its gain is not divided by."""
    model, modules, gammas = _olmo3_with_gain(0.0)
    o_proj = model.model.layers[0].self_attn.o_proj
    o_proj.weight = torch.nn.Parameter(torch.empty(o_proj.weight.shape, device="meta"))
    r = torch.randn(32)
    apply_edit(model, r / r.norm(), attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
               attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas,
               post_norm_mode="exact")


def test_a_gain_that_is_not_finite_is_named_as_such():
    """Issue #975 (review round 5)."""
    from ablator.edit.weights import refuse_not_exact

    _, _, gammas = _olmo3_with_gain(float("nan"))
    with pytest.raises(ValueError, match="not finite"):
        refuse_not_exact(gammas, "attn", 0, 1.0)
