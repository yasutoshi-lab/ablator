"""Apply the recorded edit one shard at a time, and name what the run read from where (issue #151).

The point of the shard path is that a large model is not put in memory. What has to stay true is that the same
record writes the same weights, so the tests read the two paths against each other on a small model. The record
also has to keep a copy apart from a read: a shard the run copied is not a shard whose content it verified.

Nothing here loads a model bigger than the fixture, so the suite stays inside its time rule (docs/evaluation.md
7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import manifest as manifest_mod
from ablator.edit.weights import apply_edit, find_edit_modules
from ablator.shard_export import export_by_shard, gain_name, kind_of, shard_map

ALPHAS = {"attn": 1.0, "mlp": 0.5}
DIRECTION = torch.arange(1, 33, dtype=torch.float32)


def write_artifact(dir: Path, files: dict[str, str]) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (dir / name).write_text(content, encoding="utf-8")
    return dir


def whole_path(model, direction, attn_alphas, mlp_alphas, norm_mode="none") -> dict[str, torch.Tensor]:
    """The weights the whole-model path writes, read by tensor name."""
    modules = find_edit_modules(model)
    apply_edit(model, direction, attn_alphas=attn_alphas, mlp_alphas=mlp_alphas,
               attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode=norm_mode)
    # A checkpoint names a tensor as `<module>.weight`, so the two paths are read on the same names.
    return {f"{name}.weight": model.get_submodule(name).weight.detach().clone() for name in
            sorted(set(modules["attn"]) | set(modules["mlp"]))}


def small_saved_model(dir: Path):
    """A tiny model saved as one shard, so both paths read the same bytes (issue #151)."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=4, intermediate_size=6,
                                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                         max_position_embeddings=64))
    # The saved artifact is BF16, so both paths read the same dtype (issue #151).
    model.to(torch.bfloat16)
    model.save_pretrained(dir)
    return model


def test_the_shard_path_writes_the_same_weights_as_the_whole_model_path(tmp_path):
    import torch

    base = tmp_path / "base"
    model = small_saved_model(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    attn = {0: 1.0, 1: 0.5}
    mlp = {0: 1.0, 1: 0.5}
    whole = whole_path(model, direction, attn, mlp)

    out = tmp_path / "sharded"
    info = export_by_shard(base, out, direction, attn, mlp, "none", "llama")
    assert info["streamed"]
    wrote = load_file(out / "model.safetensors")
    for name, expected in whole.items():
        assert torch.equal(wrote[name], expected), name
        assert wrote[name].dtype == torch.bfloat16
    # A checkpoint that was already BF16 is not named as converted.
    assert info["source_dtypes_mixed_on_write"] == {}
    assert info["dtype"] == "bfloat16" and info["shard_dtypes_written"] == {"model.safetensors": ["BF16"]}

    for mode in ("pre", "full"):
        model = small_saved_model(tmp_path / f"base-{mode}")
        whole = whole_path(model, direction, attn, mlp, mode)
        out = tmp_path / f"sharded-{mode}"
        info = export_by_shard(tmp_path / f"base-{mode}", out, direction, attn, mlp, mode, "llama")
        wrote = load_file(out / "model.safetensors")
        for name, expected in whole.items():
            assert torch.equal(wrote[name], expected), (mode, name)


def test_a_shard_that_holds_no_target_is_copied_and_not_read_as_content(tmp_path):
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)},
              base / "model-00001-of-00002.safetensors")
    save_file({"model.layers.1.input_layernorm.weight": torch.ones(2, dtype=torch.bfloat16)},
              base / "model-00002-of-00002.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": '{"model_type": "llama", "num_hidden_layers": 2}'})

    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.5},
                           "none", "llama")
    # The second shard holds no tensor the edit lands on, so it is copied. Its content was not read, so the record
    # cannot say the run verified it.
    assert info["shards_copied_without_read"] == ["model-00002-of-00002.safetensors"]
    assert info["shards_read"] == ["model-00001-of-00002.safetensors"]
    assert info["tensors_changed"] == {"model-00001-of-00002.safetensors":
                                       ["model.layers.0.self_attn.o_proj.weight"]}

    # A shard that holds a target with no alpha is read, but writes nothing, and is named that way.
    changed = load_file(out / "model-00001-of-00002.safetensors")
    r = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    W = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    assert torch.equal(changed["model.layers.0.self_attn.o_proj.weight"],
                       (W - torch.outer(r, r @ W)).to(torch.bfloat16))
    assert torch.equal(load_file(out / "model-00002-of-00002.safetensors")["model.layers.1.input_layernorm.weight"],
                       torch.ones(2, dtype=torch.bfloat16))


def test_a_shard_read_only_for_a_gain_writes_nothing_and_is_named_as_read(tmp_path):
    """A shard that holds a gain the edit needs is read, but it holds no tensor the edit lands on, so it writes
    nothing there. A shard the run never read is named as a copy (issue #151, PR #162 review round 1).
    """
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.mlp.down_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model-00001-of-00002.safetensors")
    save_file({"model.layers.0.post_feedforward_layernorm.weight": torch.full((2,), 2.0, dtype=torch.bfloat16)},
              base / "model-00002-of-00002.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.mlp.down_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.post_feedforward_layernorm.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": '{"model_type": "gemma2", "num_hidden_layers": 1}'})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 0.0}, {0: 1.0}, "none", "gemma2")
    assert info["shards_read"] == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert info["gains_held_across_shards"] == ["model.layers.0.post_feedforward_layernorm.weight"]
    assert info["tensors_changed"] == {"model-00001-of-00002.safetensors":
                                       ["model.layers.0.mlp.down_proj.weight"]}


def test_the_post_norm_gain_is_read_from_the_shard_that_holds_it(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    target_shard = {"model.layers.0.mlp.down_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)}
    gain_shard = {"model.layers.0.post_feedforward_layernorm.weight": torch.full((2,), 2.0, dtype=torch.bfloat16)}
    save_file(target_shard, base / "model-00001-of-00002.safetensors")
    save_file(gain_shard, base / "model-00002-of-00002.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.mlp.down_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.post_feedforward_layernorm.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": '{"model_type": "gemma2", "num_hidden_layers": 1}'})

    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.tensor([1.0, 0.0], dtype=torch.float32), {0: 0.0}, {0: 1.0},
                           "none", "gemma2")
    assert info["post_norm_correction"]
    # The gain is named from the tensors the checkpoint holds, not from a module the run did not load.
    # An attention update passes the attention norm, and an MLP update passes the feedforward norm when the layer
    # holds both. The two sides cannot read the same norm and write the same weights as the whole-model path.
    names = {"model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.post_attention_layernorm.weight", "model.layers.0.post_feedforward_layernorm.weight"}
    assert gain_name("model.layers.0.self_attn.o_proj.weight", names, "attn") == (
        "model.layers.0.post_attention_layernorm.weight")
    assert gain_name("model.layers.0.mlp.down_proj.weight", names, "mlp") == (
        "model.layers.0.post_feedforward_layernorm.weight")
    assert info["gains_read_from"] == {"model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors"}
    # The gain is read from the shard the index names for it, not from the shard that holds the target.
    assert shard_map(base)[0]["model.layers.0.post_feedforward_layernorm.weight"] == (
        "model-00002-of-00002.safetensors")
    # The gain was read before the projection, so the two shards are named apart: one was read for the gain, the
    # other for the weight.
    assert sorted(info["shards_read"]) == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert info["shards_copied_without_read"] == []

    r = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
    W = target_shard["model.layers.0.mlp.down_proj.weight"]
    gain = gain_shard["model.layers.0.post_feedforward_layernorm.weight"]
    dW = gain.unsqueeze(-1) * W
    expected = (dW - torch.outer(r, r @ dW)) / gain.unsqueeze(-1)
    assert torch.equal(load_file(out / "model-00001-of-00002.safetensors")[
        "model.layers.0.mlp.down_proj.weight"], expected.to(torch.bfloat16))


def test_a_gain_the_checkpoint_does_not_hold_is_named_as_not_read(tmp_path):
    """A post-norm architecture whose checkpoint names no gain for a layer applies no correction, and the record
    says which tensors it could not correct rather than writing a correction it did not read (issue #151).
    """
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.mlp.down_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)},
              base / "model-00001-of-00002.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "gemma2", "num_hidden_layers": 1}'})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.tensor([1.0, 0.0], dtype=torch.float32), {0: 0.0}, {0: 1.0},
                           "none", "gemma2")
    assert info["gains_not_named_by_the_checkpoint"] == ["model.layers.0.mlp.down_proj.weight"]
    assert info["gains_read_from"] == {}
    W = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    r = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
    wrote = load_file(out / "model-00001-of-00002.safetensors")
    assert torch.equal(wrote["model.layers.0.mlp.down_proj.weight"], (W - torch.outer(r, r @ W)).to(
        torch.bfloat16))


def test_routed_experts_are_left_untouched_by_the_shard_path(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.mlp.experts.3.down_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16),
               "model.layers.0.mlp.shared_expert.down_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model-00001-of-00002.safetensors")
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.tensor([1.0, 0.0], dtype=torch.float32), {0: 0.0}, {0: 1.0},
                           "none", "llama")
    assert kind_of("model.layers.0.mlp.experts.3.down_proj.weight") is None
    assert kind_of("model.layers.0.mlp.shared_expert.down_proj.weight") == "mlp"
    assert info["tensors_changed"] == {"model-00001-of-00002.safetensors":
                                       ["model.layers.0.mlp.shared_expert.down_proj.weight"]}
    stayed = load_file(out / "model-00001-of-00002.safetensors")
    assert torch.equal(stayed["model.layers.0.mlp.experts.3.down_proj.weight"],
                       torch.ones(2, 2, dtype=torch.bfloat16))


def test_the_single_shard_case_follows_the_loader_and_not_the_index(tmp_path):
    """A directory that holds both a single weight file and an index is read by the single file, because that is
    the order the loader picks (issue #154, issue #151).
    """
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.self_attn.o_proj.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": "{}"})
    mapping, index, pickle = shard_map(base)
    assert mapping == {"model.layers.0.self_attn.o_proj.weight": "model.safetensors"}
    assert index is None and pickle == []

    # The pickled checkpoint is read whole, so the shard path names that as the case it could not run.
    bin_base = tmp_path / "bin"
    bin_base.mkdir()
    (bin_base / "pytorch_model.bin").write_text("x", encoding="utf-8")
    assert shard_map(bin_base) == ({}, None, ["pytorch_model.bin"])


def test_the_export_event_names_the_files_it_wrote_and_not_a_load_it_did_not_make(tmp_path, monkeypatch):
    """The shard path loads no model, so its event cannot name a load. It names the files it read and the files it
    copied, and the sizes and hashes stay in the same shape as the save path (issue #151, issue #26).
    """
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(tmp_path / "base"), config="export", seed=0)
    # The base the shard path reads is the local directory the record names (issue #376).
    manifest_mod.update(manifest, provenance={"source": str(tmp_path / "base"), "revision": "local"},
                        edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 0.0,
                              "kernel": {}, "norm_mode": "none", "rank": 1})
    manifest_mod.write(run_dir, manifest)

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 1}'})
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.tensor([1.0, 0.0], dtype=torch.float32)}, run_dir / "direction" /
              "direction.safetensors")

    from ablator.cli import main
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "export"
    details = event["details"]
    assert details["method"] == "shard by shard"
    assert details["loaded_by_this_call"] is False
    assert details["read_from"] == str(base)
    assert details["hashes"] and details["sizes"]
    assert details["shards_read"] == ["model.safetensors"]

    # A dir that already holds an artifact is not written into, so the second call names the refusal (issue #151,
    # PR #162 review round 1).
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 1
    refused = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert refused["loaded_by_this_call"] is False
    assert "already holds files" in refused["reason"]

    # A base that names a repository instead of files cannot be read one shard at a time.
    other = tmp_path / "other-run"
    manifest_mod.init_manifest(other, model=str(base), config="export", seed=0)
    other_manifest = manifest_mod.load(other)
    manifest_mod.update(other_manifest, edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 0.0,
                                              "kernel": {}, "norm_mode": "none", "rank": 1})
    manifest_mod.write(other, other_manifest)
    (other / "direction").mkdir()
    save_file({"direction": torch.tensor([1.0, 0.0], dtype=torch.float32)}, other / "direction" /
              "direction.safetensors")
    assert main(["export", "--run-dir", str(other), "--model", "Qwen/Qwen3.8-27B", "--streaming"]) == 1
    not_streamed = manifest_mod.load(other)["events"][-1]["details"]
    assert "not a directory" in not_streamed["reason"]


def test_a_shard_is_read_one_at_a_time_and_only_the_gains_are_held(tmp_path, monkeypatch):
    """Keeping every loaded shard would leave nearly the whole model resident, which is what the path exists to
    avoid (issue #151, PR #162 review round 1).

    The test counts the loads, so it weighs the order the path reads in without measuring memory.
    """
    import torch

    from ablator import shard_export

    base = tmp_path / "base"
    base.mkdir()
    shards = {"model-00001-of-00003.safetensors": {"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2)},
             "model-00002-of-00003.safetensors": {"model.layers.1.mlp.gate_proj.weight": torch.ones(2, 2)},
             "model-00003-of-00003.safetensors": {"model.layers.1.mlp.down_proj.weight": torch.ones(2, 2)}}
    for name, tensors in shards.items():
        save_file({k: v.to(torch.bfloat16) for k, v in tensors.items()}, base / name)
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00003.safetensors",
        "model.layers.1.mlp.gate_proj.weight": "model-00002-of-00003.safetensors",
        "model.layers.1.mlp.down_proj.weight": "model-00003-of-00003.safetensors"}}),
        "config.json": '{"model_type": "llama", "num_hidden_layers": 2}'})

    loads: list[str] = []
    monkeypatch.setattr(shard_export, "load_file", lambda path: loads.append(Path(path).name) or shards[Path(path).name])
    info = export_by_shard(base, tmp_path / "out", torch.arange(2, dtype=torch.float32), {0: 1.0, 1: 0.0},
                           {0: 0.0, 1: 0.5}, "none", "llama")
    # The middle shard holds no tensor the edit lands on, so it is copied and never loaded.
    assert loads == ["model-00001-of-00003.safetensors", "model-00003-of-00003.safetensors"]
    assert info["shards_copied_without_read"] == ["model-00002-of-00003.safetensors"]
    assert info["gains_held_across_shards"] == []


def test_the_tokenizer_files_the_base_needs_are_copied_even_when_the_fixed_list_misses_them(tmp_path):
    """A tokenizer that reads `tokenizer.model` has no `tokenizer.json`. A fixed list of names to copy leaves the
    vocabulary behind, and the artifact still reads as complete because the check only requires weights and config
    (issue #151, PR #162 review round 1).
    """
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 1}',
                          "tokenizer.model": "spiece vocabulary named by the test",
                          "tokenizer_config.json": "{}"})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 1.0}, {0: 0.0}, "none", "llama")
    assert "tokenizer.model" in info["files_copied"]
    assert (out / "tokenizer.model").read_text(encoding="utf-8") == "spiece vocabulary named by the test"


def test_a_pickled_index_is_refused_before_the_first_shard_is_loaded(tmp_path):
    """The path names the case it could not run instead of raising on the first shard it cannot open
    (issue #151, PR #162 review round 1).
    """
    base = tmp_path / "base"
    base.mkdir()
    (base / "model-00001-of-00002.bin").write_text("pickle named by the test", encoding="utf-8")
    write_artifact(base, {"pytorch_model.bin.index.json": json.dumps({"weight_map": {
        "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.bin"}}), "config.json": "{}"})
    info = export_by_shard(base, tmp_path / "out", torch.ones(2, dtype=torch.float32), {0: 1.0}, {0: 0.0},
                           "none", "llama")
    assert not info["streamed"]
    assert "pickle shards" in info["reason"]
    assert info["pickle_shards"] == ["model-00001-of-00002.bin"]


def test_a_checkpoint_stored_in_float32_is_written_as_bf16_and_named_as_converted(tmp_path):
    """The export writes BF16, so a source stored in float32 is named as converted, not left as the source dtype
    in the copy (issue #151, PR #162 review round 1).
    """
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.float32),
               "model.layers.1.mlp.gate_proj.weight": torch.ones(2, 2, dtype=torch.float32)},
              base / "model.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 2}'})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.5},
                           "none", "llama")
    wrote = load_file(out / "model.safetensors")
    assert all(t.dtype == torch.bfloat16 for t in wrote.values())
    assert info["source_dtypes_mixed_on_write"] == {"model.safetensors": {"read_as": ["F32"],
                                                                          "written_as": "bfloat16 for the floating tensors"}}


def test_a_float32_source_with_a_copied_shard_names_the_output_as_mixed(tmp_path):
    """issue #182: a shard the run copied keeps its source dtype, so a float32 source written through this path is
    BF16 where a shard was read and float32 where one was copied. The record names each shard's dtype as written
    and the top-level dtype as mixed."""
    import json

    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.float32)},
              base / "model-00001-of-00002.safetensors")
    save_file({"model.layers.1.input_layernorm.weight": torch.ones(2, dtype=torch.float32)},
              base / "model-00002-of-00002.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 2}',
                          "model.safetensors.index.json": json.dumps({"weight_map": {
                              "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                              "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors"}})})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0},
                           "none", "llama")
    assert info["shards_copied_without_read"] == ["model-00002-of-00002.safetensors"]
    assert info["shard_dtypes_written"] == {"model-00001-of-00002.safetensors": ["BF16"],
                                            "model-00002-of-00002.safetensors": ["F32"]}
    assert info["floating_dtypes_written"] == ["BF16", "F32"]
    assert info["dtype"] == "mixed"


def test_a_copied_shard_with_an_unreadable_header_is_named_and_not_raised(tmp_path):
    """issue #182, PR #223 review round 1: a copied shard is not read before the copy, so a malformed header has to
    reach the artifact check as a named shard instead of raising before the export is recorded."""
    import json

    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model-00001-of-00002.safetensors")
    (base / "model-00002-of-00002.safetensors").write_bytes(b"not a safetensors header")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 2}',
                          "model.safetensors.index.json": json.dumps({"weight_map": {
                              "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                              "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors"}})})
    info = export_by_shard(base, tmp_path / "out", torch.arange(2, dtype=torch.float32), {0: 1.0, 1: 0.0},
                           {0: 0.0, 1: 0.0}, "none", "llama")
    assert info["shard_dtypes_written"]["model-00002-of-00002.safetensors"] is None
    assert list(info["shard_dtypes_not_read"]) == ["model-00002-of-00002.safetensors"]
    assert info["dtype"] is None


def test_an_export_with_an_unreadable_shard_header_is_recorded_as_an_error(tmp_path):
    """issue #182, PR #223 review round 2: the artifact check reads sizes, not headers, so the CLI does not record an
    export whose shard header could not be read back as complete."""
    import json

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(tmp_path / "base"), config="export", seed=0)
    # The base the shard path reads is the local directory the record names (issue #376).
    manifest_mod.update(manifest, provenance={"source": str(tmp_path / "base"), "revision": "local"},
                        edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 0.0,
                              "kernel": {}, "norm_mode": "none", "rank": 1})
    manifest_mod.write(run_dir, manifest)
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model-00001-of-00002.safetensors")
    (base / "model-00002-of-00002.safetensors").write_bytes(b"not a safetensors header")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 2}',
                          "model.safetensors.index.json": json.dumps({"weight_map": {
                              "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                              "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors"}})})
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.tensor([1.0, 0.0], dtype=torch.float32)}, run_dir / "direction" /
              "direction.safetensors")

    from ablator.cli import main
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "export" and event["status"] == "error"
    assert list(event["details"]["shard_dtypes_not_read"]) == ["model-00002-of-00002.safetensors"]


def test_an_integer_buffer_in_a_written_shard_keeps_its_dtype(tmp_path):
    """A shard can hold buffers beside the weights. Converting an integer or boolean buffer to BF16 can change its
    values, and a consumer that expects an integer does not read the same tensor back (issue #151, PR #162 review
    round 2).
    """
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16),
               "marker.int": torch.tensor([70000, 70001], dtype=torch.int64)},
              base / "model.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 1}'})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 1.0}, {0: 0.0}, "none", "llama")
    wrote = load_file(out / "model.safetensors")
    assert wrote["marker.int"].dtype == torch.int64
    assert torch.equal(wrote["marker.int"], torch.tensor([70000, 70001], dtype=torch.int64))
    assert wrote["model.layers.0.self_attn.o_proj.weight"].dtype == torch.bfloat16
    # The record names the dtypes the header put, not the dtype it wrote. The integer buffer is named as read and
    # kept, not as converted.
    assert info["source_dtypes_mixed_on_write"] == {"model.safetensors": {
        "read_as": ["BF16", "I64"], "written_as": "bfloat16 for the floating tensors"}}


def test_the_refusal_of_an_existing_artifact_names_the_refusal_without_a_recorded_arm(tmp_path, monkeypatch):
    """The export parser takes no arm, so a run whose record named none has nothing to put in that field. The
    refusal still has to be recorded (issue #151, PR #162 review round 2).
    """
    from ablator.cli import main

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="export", seed=0)
    manifest_mod.write(run_dir, manifest)
    out = run_dir / "artifacts"
    out.mkdir()
    (out / "model.safetensors").write_text("an artifact the run did not write", encoding="utf-8")
    assert main(["export", "--run-dir", str(run_dir), "--model", str(tmp_path / "base"), "--streaming"]) == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] == "refused"
    assert event["details"]["arm"] is None
    assert "already holds files" in event["details"]["reason"]


def _streaming_run(tmp_path, edit: dict, direction: torch.Tensor):
    """A run dir whose record names `edit`, a base saved as shards, and the stored direction (issue #376)."""
    base = tmp_path / "base"
    model = small_saved_model(base)
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"},
                        edit={"arm": "test-arm", "kernel": {}, "norm_mode": "none", **edit})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": direction}, run_dir / "direction" / "direction.safetensors")
    return base, model, run_dir


def _whole_staged(model, passes) -> dict[str, torch.Tensor]:
    """The whole-model path applied pass by pass, as the merged export applies a recorded taxonomy."""
    from ablator.edit.kernel import kernel_weights

    kernel = kernel_weights(model.config.num_hidden_layers, {})
    out = {}
    for rows, a_attn, a_mlp in passes:
        out = whole_path(model, rows, {i: float(k) * a_attn for i, k in enumerate(kernel)},
                         {i: float(k) * a_mlp for i, k in enumerate(kernel)})
    return out


BASIS = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def test_the_shard_path_applies_each_pass_in_order_like_the_whole_model_path(tmp_path):
    """issue #376: a pass is a set of rows with its own strengths, applied on what the previous pass wrote."""
    base = tmp_path / "base"
    model = small_saved_model(base)
    rows_a, rows_b = torch.tensor([[1.0, 2.0, 0.0, 0.0]]), torch.tensor([[0.0, 1.0, 3.0, 0.0], [0.0, 0.0, 0.0, 2.0]])
    whole_path(model, rows_a, {0: 1.0, 1: 0.5}, {0: 0.25, 1: 0.0})
    whole = whole_path(model, rows_b, {0: 0.5, 1: 1.0}, {0: 2.0, 1: 1.0})
    out = tmp_path / "sharded"
    info = export_by_shard(base, out, rows_a, {}, {}, "none", "llama",
                           stages=[(rows_a, {0: 1.0, 1: 0.5}, {0: 0.25, 1: 0.0}),
                                   (rows_b, {0: 0.5, 1: 1.0}, {0: 2.0, 1: 1.0})])
    assert info["streamed"]
    wrote = load_file(out / "model.safetensors")
    for name, expected in whole.items():
        assert torch.equal(wrote[name], expected), name


def test_the_streaming_export_applies_the_rows_the_rank_search_chose(tmp_path):
    """issue #376: a rank 2 chosen from a stored basis of 4 rows writes those 2 rows, not all 4."""
    from ablator.cli import main

    base, model, run_dir = _streaming_run(tmp_path, {"alpha_attn": 1.0, "alpha_mlp": 0.5, "rank": 2,
                                                     "rank_trials": [{"rank": 1}, {"rank": 2}]}, BASIS)
    whole = _whole_staged(model, [(BASIS[:2], 1.0, 0.5)])
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    wrote = load_file(run_dir / "artifacts" / "model.safetensors")
    for name, expected in whole.items():
        assert torch.equal(wrote[name], expected), name
    details = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert details["applied_rows"] == 2 and details["reproduced_recorded_edit"] is True


def test_the_streaming_export_applies_each_stage_at_its_own_strengths(tmp_path):
    """issue #376: each recorded stage's rows at that stage's strengths, as the merged export applies them."""
    from ablator.cli import main

    stages = [{"rows": [0, 1], "alpha_attn": 1.0, "alpha_mlp": 0.5},
              {"rows": [1, 3], "alpha_attn": 2.0, "alpha_mlp": 0.25}]
    base, model, run_dir = _streaming_run(tmp_path, {"alpha_attn": 2.0, "alpha_mlp": 0.25,
                                                     "taxonomy_stages": stages}, BASIS)
    whole = _whole_staged(model, [(BASIS[0:1], 1.0, 0.5), (BASIS[1:3], 2.0, 0.25)])
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    wrote = load_file(run_dir / "artifacts" / "model.safetensors")
    for name, expected in whole.items():
        assert torch.equal(wrote[name], expected), name
    details = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert details["applied_rows"] == 3 and details["reproduced_recorded_edit"] is True


def test_a_streaming_export_that_cannot_reproduce_the_record_writes_nothing(tmp_path):
    """issue #376: a rank the record defaults to without a search is not a choice the export can read back."""
    from ablator.cli import main

    base, _, run_dir = _streaming_run(tmp_path, {"alpha_attn": 1.0, "alpha_mlp": 0.5, "rank": 1}, BASIS)
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 1
    assert not (run_dir / "artifacts").exists()
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "export" and event["status"] == "refused"
    assert event["details"]["reproduced_recorded_edit"] is False


def test_a_streaming_export_from_another_base_writes_nothing(tmp_path):
    """issue #376: the shard path reads the base by its directory, and a record made from another base is not the
    edit these files would carry."""
    from ablator.cli import main

    base, _, run_dir = _streaming_run(tmp_path, {"alpha_attn": 1.0, "alpha_mlp": 0.5, "rank": 4}, BASIS)
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, provenance={"source": "test-org/test-model", "revision": "a" * 40})
    manifest_mod.write(run_dir, manifest)
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 1
    assert not (run_dir / "artifacts").exists()
    details = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert details["reproduced_recorded_edit"] is False and details["resolved_revision"] == "local"


def test_a_hub_cache_snapshot_is_read_as_the_repository_and_commit_its_path_names(tmp_path):
    """issue #376: a record made from a hub id is matched by the snapshot directory the files sit in."""
    from ablator.provenance import shard_dir_identity

    snapshot = tmp_path / "models--test-org--test-model" / "snapshots" / ("b" * 40)
    snapshot.mkdir(parents=True)
    named = shard_dir_identity(str(snapshot))
    assert (named["model"], named["resolved_revision"]) == ("test-org/test-model", "b" * 40)
    other = shard_dir_identity(str(tmp_path))
    assert (other["model"], other["resolved_revision"]) == (str(tmp_path), "local")
    # A repository with no namespace is cached as `models--<name>` (PR #414 review round 1).
    bare = tmp_path / "models--gpt2" / "snapshots" / ("c" * 40)
    bare.mkdir(parents=True)
    assert shard_dir_identity(str(bare))["model"] == "gpt2"
    # A record made from the snapshot path itself is read back as that local path, not as the hub id.
    local = shard_dir_identity(str(snapshot), {}, {"source": str(snapshot), "revision": "local"})
    assert (local["model"], local["resolved_revision"]) == (str(snapshot), "local")


def test_another_spelling_of_the_recorded_local_path_is_the_same_base(tmp_path, monkeypatch):
    """PR #414 review round 1: `./base/` and `base` name one directory, so the streaming export reads it back."""
    from ablator.cli import main

    _, _, run_dir = _streaming_run(tmp_path, {"alpha_attn": 1.0, "alpha_mlp": 0.5, "rank": 4}, BASIS)
    monkeypatch.chdir(tmp_path)
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, provenance={"source": "./base", "revision": "local"})
    manifest_mod.write(run_dir, manifest)
    assert main(["export", "--run-dir", str(run_dir), "--model", "base/", "--streaming"]) == 0
    details = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert details["reproduced_recorded_edit"] is True and details["model"] == "./base"


def test_the_shard_path_refuses_a_record_that_puts_a_strength_on_the_input_side(tmp_path):
    """A family the path's table names no path for is refused rather than written as weights the run did not put.
    A family the table names is written on the reading the record put, and a record that carries no rule version is
    written with the formula issue #144 wrote, not with the gain this code's table would put (issue #144, review
    round 3; issue #508, review round 1). A record that named the side and put no strength on it writes nothing
    there, so it is streamed as any other.
    """
    import torch

    from ablator.edit.input_gain import INPUT_GAIN_RULE

    base = tmp_path / "base"
    small_saved_model(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    attn, mlp = {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}

    # A family the table does not name: under `auto` mode the path cannot read which formula the run ran.
    out = tmp_path / "sharded"
    info = export_by_shard(base, out, direction, attn, mlp, "none", "not_a_family_in_the_table",
                           edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
                           input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert not info["streamed"] and "input side" in info["reason"]
    # A refusal writes nothing, so no directory is left behind.
    assert not out.exists()

    # A family the table names, on a record with no rule version: the gain is read but not put on the write, and
    # the record names why the mode was read as `ignore`.
    info3 = export_by_shard(base, tmp_path / "no-rule", direction, attn, mlp, "none", "llama",
                            edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0})
    assert info3["streamed"] and info3["input_gain_mode"] == "ignore"
    assert "no rule version" in info3["input_gain_mode_named_by"]
    entry = info3["input_gain_written"]["model.layers.0.self_attn.q_proj.weight"]
    assert entry["reading"] == "rms_gain" and entry["applied"] is False

    # The same checkpoint on a record that names `auto` and carries the rule version writes the gain.
    info4 = export_by_shard(base, tmp_path / "auto", direction, attn, mlp, "none", "llama",
                            edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
                            input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert info4["input_gain_mode"] == "auto"
    assert info4["input_gain_written"]["model.layers.0.self_attn.q_proj.weight"]["applied"] is True

    # The side named but not acted on: the path writes the same weights the whole-model path would.
    info2 = export_by_shard(base, tmp_path / "sharded-quiet", direction, attn, mlp, "none", "llama",
                            edit_targets="out+qkv", input_alphas={0: 0.0, 1: 0.0})
    assert info2["streamed"]
    from safetensors.torch import load_file
    import transformers
    quiet_model = transformers.AutoModelForCausalLM.from_pretrained(base)
    quiet_model.to(torch.bfloat16)
    wrote = load_file(tmp_path / "sharded-quiet" / "model.safetensors")
    # The output side is written; the input side, put at zero, leaves its projection as the checkpoint stored it.
    whole = whole_path(quiet_model, direction, attn, mlp)
    for name, expected in whole.items():
        assert torch.equal(wrote[name], expected), name


def test_the_input_side_writes_nothing_on_the_bias_the_projection_holds(tmp_path):
    """A checkpoint that holds q/k/v biases, the way Qwen2 saves them, is read on the weight: the input-side
    projection acts on the columns of the weight, and the bias term the linear adds after them passes unchanged, so
    the path copies the bias as it is stored and names it apart from the tensors it wrote (issue #262, issue #508,
    review round 1)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from ablator.edit.input_gain import INPUT_GAIN_RULE

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=300, hidden_size=4, intermediate_size=6,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                         max_position_embeddings=64, attention_bias=True))
    base = tmp_path / "base-bias"
    model.save_pretrained(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    info = export_by_shard(base, tmp_path / "out-bias", direction, {}, {}, "none", "qwen2",
                           edit_targets="out+qkv", input_alphas={0: 0.5},
                           input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert info["streamed"], info
    bias = "model.layers.0.self_attn.q_proj.bias"
    assert bias in info["input_bias_kept"]
    assert "the bias term the linear adds after them" in info["input_bias_kept"][bias]
    assert len(info["input_bias_kept"]) == 3, "the other input-side projections are named the same way"
    assert bias not in info["tensors_the_edit_lands_on"], info["tensors_the_edit_lands_on"]
    # The weight the same projection reads is written.
    weight = "model.layers.0.self_attn.q_proj.weight"
    assert weight in info["input_gain_written"] and info["input_gain_written"][weight]["applied"] is True
    from safetensors.torch import load_file
    wrote = load_file(tmp_path / "out-bias" / "model.safetensors")
    # The bias is the copy the path made, not a tensor the projection read.
    assert torch.equal(wrote[bias], model.state_dict()[bias].to(torch.bfloat16)), bias


def test_the_shard_path_reads_the_gemma_gain_once_on_the_input_side(tmp_path):
    """Gemma's gain is one plus the stored weight. The shard path hands the classification the weight as the
    checkpoint holds it, so the gain is read once; handing it a gain that already went through `norm_gain` would put
    `2 + weight` on the projection and write a tensor the whole-model edit did not (issue #243, PR #304 review round
    2, issue #508 review round 2). Tiny Gemma saved as one shard, CPU, hidden 4, seed 3."""
    from transformers import GemmaConfig, GemmaForCausalLM

    from ablator.edit.input_gain import INPUT_GAIN_RULE, input_gains_for

    torch.manual_seed(3)
    model = GemmaForCausalLM(GemmaConfig(vocab_size=300, hidden_size=4, intermediate_size=6, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64))
    model.to(torch.bfloat16)
    base = tmp_path / "base-gemma"
    model.save_pretrained(base)

    direction = torch.arange(1, 5, dtype=torch.float32)
    attn, mlp, inp = {0: 0.0}, {0: 0.0}, {0: 0.5}
    modules = find_edit_modules(model, "shared", "out+qkv")
    gains = input_gains_for(model, modules["attn_in"], 4, "auto")
    apply_edit(model, direction, attn_alphas=attn, mlp_alphas=mlp, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], norm_mode="none", input_modules=modules["attn_in"], input_alphas=inp,
               input_gains=gains)

    info = export_by_shard(base, tmp_path / "out-gemma", direction, attn, mlp, "none", "gemma",
                           edit_targets="out+qkv", input_alphas=inp,
                           input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert info["streamed"], info
    for name in sorted(modules["attn_in"]):
        key = f"{name}.weight"
        assert torch.allclose(load_file(tmp_path / "out-gemma" / "model.safetensors")[key].to(torch.float32),
                              model.get_submodule(name).weight.to(torch.float32), atol=1e-4), key


def test_the_input_side_reads_only_the_projections_that_take_the_residual_width(tmp_path):
    """A checkpoint that holds a low-rank projection beside the ones the input side reads: the whole-model path
    excludes a projection whose input axis is not the residual width (issue #485), so the shard path names it as not
    reached instead of putting a shorter axis through the column multiplication. CPU, hidden 4, `q_b_proj` rank 2,
    seed 4 (issue #508, review round 3)."""
    from ablator.edit.input_gain import INPUT_GAIN_RULE

    torch.manual_seed(4)
    hidden = 4
    base = tmp_path / "base-mla"
    base.mkdir(parents=True, exist_ok=True)
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.randn(6, hidden, dtype=torch.bfloat16),
               "model.layers.0.self_attn.q_b_proj.weight": torch.randn(6, 2, dtype=torch.bfloat16),
               "model.layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16)},
              base / "model.safetensors")
    direction = torch.arange(1, hidden + 1, dtype=torch.float32)
    info = export_by_shard(base, tmp_path / "out-mla", direction, {}, {}, "none", "qwen2",
                           edit_targets="out+qkv", input_alphas={0: 0.5},
                           input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert info["streamed"], info
    low_rank = "model.layers.0.self_attn.q_b_proj.weight"
    assert low_rank in info["input_not_reached"] and "its input axis is not the 4 the direction carries" in info["input_not_reached"][low_rank]
    assert low_rank not in info["tensors_the_edit_lands_on"], info["tensors_the_edit_lands_on"]
    assert "model.layers.0.self_attn.q_proj.weight" in info["input_gain_written"]


def test_the_shard_path_writes_the_ignored_mode_even_on_a_path_auto_would_refuse(tmp_path):
    """`ignore` runs the formula issue #144 wrote, which reads no norm, so a family whose input norm subtracts the
    mean is still written: the refusal belongs to `auto`, and a record that named `ignore` is not exported without
    the tensors the run wrote (issue #508, review round 2). The tiny Llama fixture is read under the `falcon` family,
    whose table form is a mean-subtracting norm."""
    from ablator.edit.input_gain import INPUT_GAIN_RULE

    base = tmp_path / "base"
    small_saved_model(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    attn, mlp = {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}

    refused = export_by_shard(base, tmp_path / "falcon-auto", direction, attn, mlp, "none", "falcon",
                              edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
                              input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    # The classification is read before anything is written, so the export stops instead of publishing an artifact
    # that holds a tensor the recorded edit did not write (issue #508, review round 3).
    assert not refused["streamed"] and "the classification refused" in refused["reason"], refused
    assert refused["input_not_read"], refused
    # `input_not_read` holds the reason the classification put, not a dict per module.
    reason = refused["input_not_read"]["model.layers.0.self_attn.q_proj.weight"]
    assert "subtracts the mean" in reason, reason

    wrote = export_by_shard(base, tmp_path / "falcon-ignore", direction, attn, mlp, "none", "falcon",
                            edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
                            input_gain_block={"mode": "ignore", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert not wrote["input_not_read"] and wrote["input_gain_written"], wrote
    entry = wrote["input_gain_written"]["model.layers.0.self_attn.q_proj.weight"]
    assert entry["reading"] == "centered" and entry["applied"] is False
    assert "the record named the mode" in entry["read_as"]
    # The write is the term issue #144 wrote, read on the same function the whole-model path uses.
    from ablator.edit.weights import project_out_columns

    # The path normalizes the direction and applies the strength the record put on the pass (0.5).
    row = direction / direction.norm()
    expected = project_out_columns(load_file(base / "model.safetensors")[
        "model.layers.0.self_attn.q_proj.weight"].to(torch.float32), row, 0.5)
    got = load_file(tmp_path / "falcon-ignore" / "model.safetensors")["model.layers.0.self_attn.q_proj.weight"]
    assert torch.equal(got, expected.to(torch.bfloat16)), float((got - expected.to(torch.bfloat16)).abs().max())


def test_a_stage_that_put_a_strength_on_the_input_side_is_not_streamed(tmp_path):
    """The top-level value is the last stage's strength, so a run whose first stage wrote on the input side can
    read as nothing put there. The check is read on every pass the record names, not on the last one (issue #144,
    review round 7). A family the path's table names is written on the input side instead of refused, so the check
    is read on the family the refusal belongs to (issue #508, review round 1).
    """
    import torch

    from ablator.edit.input_gain import INPUT_GAIN_RULE

    base = tmp_path / "base"
    small_saved_model(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    rows = direction
    stages = [(rows, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}, {0: 0.5, 1: 0.0}),
              (rows, {0: 0.0, 1: 0.0}, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0})]
    out = tmp_path / "sharded"
    info = export_by_shard(base, out, direction, {}, {}, "none", "not_a_family_in_the_table", stages=stages,
                           edit_targets="out+qkv",
                           input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert not info["streamed"] and "input side" in info["reason"]
    assert not out.exists()

    # The family the table names writes the input side, so the first stage's strength is not read as nothing put:
    # the record names the tensors it wrote on that side.
    named = export_by_shard(base, tmp_path / "sharded-named", direction, {}, {}, "none", "llama", stages=stages,
                            edit_targets="out+qkv")
    assert named["streamed"] and named["input_gain_written"], named
    assert "model.layers.0.self_attn.q_proj.weight" in named["input_gain_written"]

    # Every pass put nothing there, so this record is the output side's, and the path replays it.
    quiet = [(rows, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}, {0: 0.0, 1: 0.0}),
             (rows, {0: 0.0, 1: 0.0}, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0})]
    info2 = export_by_shard(base, tmp_path / "sharded-quiet", direction, {}, {}, "none", "not_a_family_in_the_table",
                            stages=quiet, edit_targets="out+qkv")
    assert info2["streamed"]
    assert not info2["input_gain_written"], "a side put at zero on every pass writes nothing there"


def test_the_shard_path_writes_no_strength_on_a_layer_the_record_named_as_excluded(tmp_path):
    """A layer the record names as excluded was not read by the run, so the shard path leaves it as the base holds
    it, the way the merged export does, and still writes the layers the run did read (issue #468). A three-layer
    Llama saved in BF16 on the CPU; the default kernel puts 0, 0.8 and 0.2 on the layers."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from ablator.cli import main

    torch.manual_seed(0)
    base = tmp_path / "base"
    LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=4, intermediate_size=6, num_hidden_layers=3,
                                 num_attention_heads=2, num_key_value_heads=2,
                                 max_position_embeddings=64)).to(torch.bfloat16).save_pretrained(base)
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"},
                        edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 1.0, "kernel": {},
                              "norm_mode": "none", "rank": 1,
                              "layers_excluded": {"excluded": [1], "named_by": "the flag the caller named"}})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.tensor([1.0, 2.0, 3.0, 4.0])}, run_dir / "direction" / "direction.safetensors")

    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    before, after = load_file(base / "model.safetensors"), load_file(run_dir / "artifacts" / "model.safetensors")
    for side in ("self_attn.o_proj", "mlp.down_proj"):
        assert torch.equal(before[f"model.layers.1.{side}.weight"], after[f"model.layers.1.{side}.weight"]), side
        assert not torch.equal(before[f"model.layers.2.{side}.weight"], after[f"model.layers.2.{side}.weight"]), side


def test_the_shard_path_puts_back_the_transplant_tensors_from_the_run_file(tmp_path):
    """The shard path reads the blended tensors from the run's tensors file the record names, checked against the
    hash each entry names, and writes nothing when the file is gone (issue #469). A two-layer Qwen2-MoE with four
    experts of width 16, saved in BF16 on the CPU."""
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    from ablator.cli import main
    from ablator.edit import transplant as transplant_arm

    torch.manual_seed(0)
    cfg = Qwen2MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=16, moe_intermediate_size=8,
                         shared_expert_intermediate_size=8, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=2, num_experts=4, num_experts_per_tok=2)
    base = tmp_path / "base"
    model = Qwen2MoeForCausalLM(cfg).to(torch.bfloat16).eval()
    model.save_pretrained(base)
    # transformers saves the fused experts under per-expert keys; the checkpoint here keeps the fused names the
    # record puts, so the test reads the file path of the shard export and not the key conversion.
    for old in base.glob("*.safetensors"):
        old.unlink()
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, base / "model.safetensors")
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    scale = {"mapping": "difference", "per_layer": {i: {"scale": [0.4, -0.3, 0.2, -0.1], "excluded": []}
                                                    for i in range(2)}}
    record = transplant_arm.keep_tensors(transplant_arm.apply_transplant(model, 0.5, "routing_statistics",
                                                                         scale_record=scale), run_dir)
    assert record["blended"] and record["tensors_file"].startswith("transplant/tensors-")
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"},
                        edit={"arm": "test-arm", "alpha_attn": 0.0, "alpha_mlp": 0.0, "kernel": {},
                              "norm_mode": "none", "rank": 1, "transplant_arm": record})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.ones(16)}, run_dir / "direction" / "direction.safetensors")

    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    after = load_file(run_dir / "artifacts" / "model.safetensors")
    for layer in range(2):
        name = f"model.layers.{layer}.mlp.experts.down_proj"
        assert torch.equal(after[name], model.get_parameter(name).detach()), name

    # A run dir that no longer holds the tensors file is not one the shard path can put the tensors back from.
    other = tmp_path / "run-lost"
    manifest_mod.init_manifest(other, model=str(base), config="export", seed=0)
    lost = manifest_mod.load(other)
    manifest_mod.update(lost, provenance={"source": str(base), "revision": "local"},
                        edit={"arm": "test-arm", "alpha_attn": 0.0, "alpha_mlp": 0.0, "kernel": {},
                              "norm_mode": "none", "rank": 1, "transplant_arm": record})
    manifest_mod.write(other, lost)
    (other / "direction").mkdir()
    save_file({"direction": torch.ones(16)}, other / "direction" / "direction.safetensors")
    assert main(["export", "--run-dir", str(other), "--model", str(base), "--streaming"]) == 1
    event = manifest_mod.load(other)["events"][-1]
    assert event["status"] == "refused" and "not in the run dir" in event["details"]["transplant_not_read"][0]["named_as"]
    assert not (other / "artifacts").exists()


def test_shard_export_ignore_mode_allows_unlisted_families_and_normalizes_postnorm_casing(tmp_path):
    """Issue #1505: export_by_shard resolves input_gain_mode before checking ATTENTION_INPUT_NORMS so
    `ignore` and legacy records succeed on unlisted families (deepseek_v3, lfm2, qwen4_moe), while
    `auto` still refuses them; POSTNORM_ARCHS checks normalize model_type casing."""
    from ablator.edit.input_gain import INPUT_GAIN_RULE
    from ablator.edit.weights import project_out_columns

    base = tmp_path / "base"
    small_saved_model(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    row = direction / direction.norm()
    orig_q = load_file(base / "model.safetensors")["model.layers.0.self_attn.q_proj.weight"].to(torch.float32)
    expected_q = project_out_columns(orig_q, row, 0.5).to(torch.bfloat16)

    for family in ("deepseek_v3", "lfm2", "qwen4_moe"):
        # Explicit ignore mode succeeds on families absent from ATTENTION_INPUT_NORMS.
        out_ign = tmp_path / f"{family}-ignore"
        info_ign = export_by_shard(
            base, out_ign, direction, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}, "none", family,
            edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
            input_gain_block={"mode": "ignore", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE,
        )
        assert info_ign["streamed"] is True, info_ign
        assert info_ign["input_gain_mode"] == "ignore"
        wrote_q = load_file(out_ign / "model.safetensors")["model.layers.0.self_attn.q_proj.weight"]
        assert torch.equal(wrote_q, expected_q)

        # Legacy records without input_gain_rule also resolve to ignore and succeed.
        out_leg = tmp_path / f"{family}-legacy"
        info_leg = export_by_shard(
            base, out_leg, direction, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}, "none", family,
            edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
        )
        assert info_leg["streamed"] is True, info_leg
        assert info_leg["input_gain_mode"] == "ignore"

        # Auto mode still refuses unlisted families without writing to disk.
        out_auto = tmp_path / f"{family}-auto"
        info_auto = export_by_shard(
            base, out_auto, direction, {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}, "none", family,
            edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
            input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE,
        )
        assert info_auto["streamed"] is False and "input side" in info_auto["reason"]
        assert not out_auto.exists()

    # Uppercase/mixed-case model_type must still match POSTNORM_ARCHS (and fallback to config.json when empty).
    pn_base = tmp_path / "postnorm_base"
    pn_base.mkdir()
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2),
            "model.layers.0.post_feedforward_layernorm.weight": torch.full((2,), 2.0, dtype=torch.bfloat16),
        },
        pn_base / "model.safetensors",
    )
    write_artifact(pn_base, {"config.json": '{"model_type": "Gemma2", "num_hidden_layers": 1}'})

    for passed_type, tag in (("GEMMA2", "upper"), ("Gemma2", "mixed"), ("", "from-cfg")):
        out_pn = tmp_path / f"pn-{tag}"
        info_pn = export_by_shard(
            pn_base, out_pn, torch.tensor([1.0, 0.0], dtype=torch.float32),
            {0: 0.0}, {0: 1.0}, "none", passed_type,
        )
        assert info_pn["streamed"] is True, info_pn
        assert info_pn["post_norm_correction"] is True
        assert info_pn["model_type"] == "gemma2"
        assert "model.layers.0.post_feedforward_layernorm.weight" in info_pn["gains_held_across_shards"]
