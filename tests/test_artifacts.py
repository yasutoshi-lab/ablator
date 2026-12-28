"""Tests for artifact verification (issue #26).

A save that stops halfway leaves a 0-byte shard and an empty index. The check has to name the file —
at the moment it is written and at the moment something tries to read it — because a partial directory
otherwise surfaces as a JSON parse error inside the tokenizer, which says nothing about which file is
short. The check is a size reconciliation, so it needs no model load and no network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator import manifest as manifest_mod
from ablator.artifacts import check_message, expected_sizes, save_and_verify, verify_artifact
from scripts.compare_arms import artifact_check

WEIGHT_MAP = {"layer.0.weight": "model-00001-of-00002.safetensors",
              "layer.1.weight": "model-00002-of-00002.safetensors"}
INDEX_JSON = json.dumps({"weight_map": WEIGHT_MAP})


def write_artifact(dir: Path, files: dict[str, str]) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (dir / name).write_text(content, encoding="utf-8")
    return dir


def test_a_zero_byte_shard_is_named_as_the_file_that_is_short(tmp_path):
    out = write_artifact(tmp_path, {
        "model.safetensors.index.json": INDEX_JSON,
        "model-00001-of-00002.safetensors": "x" * 10,
        "model-00002-of-00002.safetensors": "",
        "config.json": '{"architectures": ["LlamaForCausalLM"]}',
        "tokenizer_config.json": "",
    })
    info = verify_artifact(out)
    assert not info["ok"]
    assert info["empty"] == ["model-00002-of-00002.safetensors", "tokenizer_config.json"]
    # The size is recorded even for the file that is short, so a later reader can tell a truncated
    # write from one that never happened.
    assert info["sizes"]["model-00001-of-00002.safetensors"] == 10
    assert info["sizes"]["model-00002-of-00002.safetensors"] == 0


def test_a_shard_the_index_declares_but_never_wrote_is_missing(tmp_path):
    out = write_artifact(tmp_path, {"model.safetensors.index.json": INDEX_JSON,
                                    "model-00001-of-00002.safetensors": "x" * 10,
                                    "config.json": "{}"})
    info = verify_artifact(out)
    assert info["missing"] == ["model-00002-of-00002.safetensors"]
    assert not info["ok"]


def test_an_empty_index_declares_nothing_and_is_itself_reported(tmp_path):
    out = write_artifact(tmp_path, {"model.safetensors.index.json": "",
                                    "model-00001-of-00002.safetensors": "x" * 10,
                                    "config.json": "{}"})
    info = verify_artifact(out)
    assert not info["ok"]
    assert info["empty"] == ["model.safetensors.index.json"]
    # Nothing can be reconciled from an empty index, so no shard is claimed as missing.
    assert info["missing"] == []


def test_a_single_shard_save_needs_no_index(tmp_path):
    out = write_artifact(tmp_path, {"model.safetensors": "x" * 10, "config.json": "{}"})
    info = verify_artifact(out)
    assert info["ok"] and info["declared_shards"] == 1


def test_the_message_names_the_files_not_the_parse_error(tmp_path):
    out = write_artifact(tmp_path, {"model.safetensors.index.json": INDEX_JSON,
                                    "model-00002-of-00002.safetensors": "", "config.json": "{}"})
    msg = check_message(out)
    assert "model-00002-of-00002.safetensors" in msg and "Expecting value" not in msg


def test_an_index_that_is_not_parseable_is_reported_as_the_file(tmp_path):
    out = write_artifact(tmp_path, {
        "model.safetensors.index.json": '{"weight_map": {"a": "model-00002-of-00002.safetensors"',
        "model-00001-of-00002.safetensors": "x" * 10,
        "config.json": "{}",
    })
    info = verify_artifact(out)
    assert not info["ok"]
    assert info["malformed"] == ["model.safetensors.index.json"]
    assert "unparseable" in check_message(out)


def test_a_local_model_saved_as_pytorch_weights_is_not_called_incomplete(tmp_path):
    out = write_artifact(tmp_path, {
        "pytorch_model.bin.index.json": json.dumps({"weight_map": {
            "a": "pytorch_model-00001-of-00002.bin", "b": "pytorch_model-00002-of-00002.bin"}}),
        "pytorch_model-00001-of-00002.bin": "x" * 10,
        "pytorch_model-00002-of-00002.bin": "x" * 5,
        "config.json": "{}",
    })
    assert verify_artifact(out)["ok"], verify_artifact(out)


def test_a_file_shorter_than_the_save_recorded_is_the_one_that_was_truncated(tmp_path):
    out = write_artifact(tmp_path, {"model.safetensors": "x" * 5, "config.json": "{}"})
    info = verify_artifact(out, {"model.safetensors": 100, "config.json": 2})
    assert not info["ok"] and info["short"] == ["model.safetensors"]
    # A file the save did not record is not judged against the disk.
    assert verify_artifact(out, {"config.json": 2})["short"] == []


def test_the_read_side_uses_the_sizes_the_save_event_recorded(tmp_path):
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    manifest_mod.append_event(tmp_path, manifest, "save", path="artifacts",
                              sizes={"model.safetensors": 100})
    assert expected_sizes(manifest) == {"model.safetensors": 100}
    # A run that saved before this check existed has no sizes to compare against.
    assert expected_sizes({"events": [{"event": "edit", "details": {}}]}) == {}


class FakeWriter:
    """A save that stopped halfway: it writes what it was given, including a 0-byte file."""

    def __init__(self, files):
        self.files = files

    def save_pretrained(self, out, *args, **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, content in self.files.items():
            (out / name).write_text(content, encoding="utf-8")


def test_the_event_records_the_sizes_the_write_produced(tmp_path):
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    model = FakeWriter({"model.safetensors.index.json": INDEX_JSON,
                        "model-00001-of-00002.safetensors": "x" * 10,
                        "model-00002-of-00002.safetensors": "",
                        "config.json": "{}"})
    info = save_and_verify(model, FakeWriter({"tokenizer_config.json": ""}),
                           tmp_path / "artifacts", tmp_path, manifest, event="save")
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["event"] == "save" and event["status"] == "error"
    assert event["details"]["sizes"]["model-00002-of-00002.safetensors"] == 0
    assert event["details"]["empty"] == info["empty"]
    assert event["details"]["path"].endswith("artifacts")


def test_a_real_save_verifies_clean_and_records_an_ok_event(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    info = save_and_verify(model, tokenizer, tmp_path / "artifacts", tmp_path, manifest)
    assert info["ok"], info
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["status"] == "ok"
    assert event["details"]["sizes"]["model.safetensors"] > 0


def test_the_read_side_names_the_short_file_before_it_loads(tmp_path, monkeypatch):
    """The check runs before any load: a partial artifact is reported as the file that is empty,
    not as the parse error the loader would raise."""
    from ablator import provenance

    out = write_artifact(tmp_path, {"model-00002-of-00002.safetensors": "", "config.json": "{}"})
    monkeypatch.setattr(provenance.AutoTokenizer, "from_pretrained",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("loaded anyway")))
    try:
        provenance.load_model_and_tokenizer(str(out))
    except RuntimeError as exc:
        assert "model-00002-of-00002.safetensors" in str(exc)
    else:
        raise AssertionError("a partial artifact was loaded without a check")


def test_a_hub_model_id_has_nothing_on_disk_to_check():
    assert artifact_check("Qwen/Qwen3.8-27B") is None


class InterruptedWriter(FakeWriter):
    """The write itself fails on a full disk: the files that were written are what needs naming."""

    def save_pretrained(self, out, *args, **kwargs):
        super().save_pretrained(out, *args, **kwargs)
        raise OSError("[Errno 28] No space left on device")


def test_a_write_that_raises_still_records_what_was_written(tmp_path):
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    try:
        save_and_verify(InterruptedWriter({"model-00001-of-00002.safetensors": "x" * 10,
                                           "config.json": "{}"}),
                        FakeWriter({}), tmp_path / "artifacts", tmp_path, manifest)
    except OSError:
        pass
    else:
        raise AssertionError("the write error was swallowed")
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["status"] == "error" and "No space left" in event["details"]["error"]
    assert event["details"]["sizes"]["model-00001-of-00002.safetensors"] == 10


def test_export_fails_on_an_artifact_shorter_than_it_was_saved(tmp_path):
    from ablator.cli import main

    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    out = write_artifact(tmp_path / "artifacts", {"model.safetensors": "x" * 5, "config.json": "{}"})
    manifest_mod.append_event(tmp_path, manifest, "save", path=str(out),
                              sizes={"model.safetensors": 100, "config.json": 2})
    assert main(["export", "--run-dir", str(tmp_path), "--model", "m"]) == 1


def test_a_complete_existing_artifact_still_exits_clean(tmp_path):
    from ablator.cli import main

    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    out = write_artifact(tmp_path / "artifacts", {"model.safetensors": "x" * 10, "config.json": "{}"})
    manifest_mod.append_event(tmp_path, manifest, "save", path=str(out),
                              sizes={"model.safetensors": 10, "config.json": 2})
    assert main(["export", "--run-dir", str(tmp_path), "--model", "m"]) == 0


def test_the_cli_save_fails_when_the_artifact_is_partial(tmp_path, tiny_model_and_tokenizer, monkeypatch):
    """`edit --save` reports the exit status a caller can read: a partial artifact is not a success."""
    from ablator import cli
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "4", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "8", "--probe-budget-tokens", "4"]) == 0

    model, tokenizer = cli.load_model_and_tokenizer(model_dir, device="cpu")

    def truncated(out, *args, **kwargs):
        # The disk fills after the first shard: the index never gets written. Patched onto the
        # instance, so it is called without a bound self.
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text("{}", encoding="utf-8")
        (out / "model.safetensors").write_text("x" * 20, encoding="utf-8")
        (out / "model.safetensors.index.json").write_text("", encoding="utf-8")

    monkeypatch.setattr(model, "save_pretrained", truncated)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *_a, **_k: (model, tokenizer))

    assert main(["edit", *common, "--n-harmless-kl", "4", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "3", "--save"]) == 1
    event = [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "save"][-1]
    assert event["status"] == "error"
    assert event["details"]["empty"] == ["model.safetensors.index.json"]


def test_save_and_verify_replaces_stale_single_file_and_zero_byte_remnants(tmp_path):
    """Issue #1270: re-saving into an existing artifacts dir removes old single-file weights,
    stale extra shards, and 0-byte remnants via clean staging + atomic swap."""
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    out = tmp_path / "artifacts"

    # Seed an old single-file artifact plus a 0-byte remnant from an earlier failed write.
    write_artifact(out, {
        "model.safetensors": "old_single_weights" * 4,
        "stale-0-byte.safetensors": "",
        "config.json": '{"old": true}',
    })

    # Re-save as a 2-shard checkpoint.
    sharded_index = json.dumps({
        "metadata": {},
        "weight_map": {
            "w1": "model-00001-of-00002.safetensors",
            "w2": "model-00002-of-00002.safetensors",
        },
    })
    writer = FakeWriter({
        "model-00001-of-00002.safetensors": "shard1" * 10,
        "model-00002-of-00002.safetensors": "shard2" * 10,
        "model.safetensors.index.json": sharded_index,
        "config.json": '{"new": true}',
    })
    info = save_and_verify(writer, FakeWriter({"tokenizer_config.json": "{}"}), out, tmp_path, manifest)

    assert info["ok"] is True
    present = {p.name for p in out.iterdir()}
    assert "model.safetensors" not in present
    assert "stale-0-byte.safetensors" not in present
    assert {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "tokenizer_config.json",
    } == present
    # No leftover staging/backup directories next to `out`.
    siblings = [p.name for p in tmp_path.iterdir() if p.name.startswith(".artifacts.")]
    assert siblings == []

    # A failed re-save preserves the previously valid artifact intact.
    try:
        save_and_verify(
            InterruptedWriter({"model.safetensors": "partial"}),
            FakeWriter({}),
            out,
            tmp_path,
            manifest,
        )
    except OSError:
        pass
    assert {p.name for p in out.iterdir()} == present
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".artifacts.")] == []


def test_save_and_verify_offloaded_moe_model_saves_and_reloads(tmp_path):
    """Issue #1375: an offloaded MoE model (hf_device_map containing 'cpu') saves cleanly with weight conversion
    reverted and reloads identically."""
    import torch
    from accelerate import dispatch_model
    from transformers import AutoModelForCausalLM, Lfm2MoeConfig, Lfm2MoeForCausalLM

    cfg = Lfm2MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        num_dense_layers=0,
        layer_types=["full_attention", "full_attention"],
    )
    model = Lfm2MoeForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():
        model.model.layers[0].feed_forward.experts.down_proj.fill_(0.25)
    dmap = {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "cpu",
        "model.embedding_norm": "cpu",
        "lm_head": "cpu",
    }
    model = dispatch_model(model, device_map=dmap)
    manifest_mod.init_manifest(tmp_path, model="lfm2_moe", config="c")
    manifest = manifest_mod.load(tmp_path)

    out = tmp_path / "artifacts"
    info = save_and_verify(model, FakeWriter({"tokenizer_config.json": "{}"}), out, tmp_path, manifest)
    assert info["ok"], info
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16)
    diff = (reloaded.model.layers[0].feed_forward.experts.down_proj - 0.25).abs().max().item()
    assert diff == 0.0
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["status"] == "ok"
    assert "save_original_format" not in event["details"]


def test_save_and_verify_retries_shard_size_and_falls_back_to_non_original_format(tmp_path, capsys, monkeypatch):
    """Issue #1375: on weight-conversion revert RuntimeError, save_and_verify cleans staging, retries shard sizes
    while preserving original format (gated by host RAM), and falls back to save_original_format=False only if all
    shard sizes fail."""
    wc_msg = (
        "We could not revert some weight conversions because of offlading, and several weights needed for a single "
        "conversion operation living in different shard files."
    )

    class ShardSensitiveOffloadedWriter:
        hf_device_map = {"model.layers.0": 0, "model.layers.1": "cpu"}

        def __init__(self, succeed_on_shard=None, succeed_on_non_orig=False):
            self.calls = []
            self.succeed_on_shard = succeed_on_shard
            self.succeed_on_non_orig = succeed_on_non_orig

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB", save_original_format=True,
                            state_dict=None):
            self.calls.append((max_shard_size, save_original_format))
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            if save_original_format and max_shard_size != self.succeed_on_shard:
                (out / "partial.safetensors").write_text("", encoding="utf-8")
                raise RuntimeError(wc_msg)
            if not save_original_format and not self.succeed_on_non_orig:
                raise RuntimeError(wc_msg)
            (out / "model.safetensors").write_text("weights" * 4, encoding="utf-8")
            (out / "config.json").write_text("{}", encoding="utf-8")

    # 1. With 25 GiB free RAM (fits 10GB shard, not 50GB): skips 50GB and succeeds on 10GB (keeps original format).
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 25 << 30)
    r1 = tmp_path / "r1"
    manifest_mod.init_manifest(r1, model="m", config="c")
    m1 = manifest_mod.load(r1)
    w1 = ShardSensitiveOffloadedWriter(succeed_on_shard="10GB")
    info1 = save_and_verify(w1, FakeWriter({"tokenizer_config.json": "{}"}), r1 / "artifacts", r1, m1)
    assert info1["ok"], info1
    assert w1.calls == [("5GB", True), ("10GB", True)]
    assert not (r1 / "artifacts" / "partial.safetensors").exists()
    ev1 = manifest_mod.load(r1)["events"][-1]
    assert ev1["status"] == "ok" and "save_original_format" not in ev1["details"]

    # 2. Tight host RAM (14 GiB) on a large offloaded model skips 50GB and 10GB shards, tries 2GB, then falls back
    # to save_original_format=False and records it in manifest.
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 14 << 30)
    r2 = tmp_path / "r2"
    manifest_mod.init_manifest(r2, model="m", config="c")
    m2 = manifest_mod.load(r2)
    w2 = ShardSensitiveOffloadedWriter(succeed_on_shard=None, succeed_on_non_orig=True)
    info2 = save_and_verify(w2, FakeWriter({"tokenizer_config.json": "{}"}), r2 / "artifacts", r2, m2)
    assert info2["ok"], info2
    assert w2.calls == [("5GB", True), ("2GB", True), ("5GB", False)]
    assert not (r2 / "artifacts" / "partial.safetensors").exists()
    assert "save_original_format=False" in capsys.readouterr().err
    ev2 = manifest_mod.load(r2)["events"][-1]
    assert ev2["status"] == "ok" and ev2["details"]["save_original_format"] is False
    assert "save_fallback_reason" in ev2["details"]


def test_save_and_verify_stages_cuda_state_dict_to_cpu_only_when_ram_allows(tmp_path, monkeypatch):
    """Issue #1375: GPU tensors are staged to CPU before save_pretrained when host RAM allows, and skipped
    when staging would exceed host/cgroup RAM."""
    import torch
    from ablator import artifacts as artifacts_mod

    class TinyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4, 4))
            self.seen_kwargs = []

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB",
                            save_original_format=True, state_dict=None):
            self.seen_kwargs.append({"max_shard_size": max_shard_size, "has_state_dict": state_dict is not None})
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.safetensors").write_text("weights" * 4, encoding="utf-8")
            (out / "config.json").write_text("{}", encoding="utf-8")

    # Simulate 10 GiB of CUDA weights with plenty of RAM (40 GiB) -> stages CPU state_dict.
    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: 10 << 30)
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 40 << 30)
    mod1 = TinyModule()
    info1 = save_and_verify(mod1, FakeWriter({}), tmp_path / "a1")
    assert info1["ok"] and mod1.seen_kwargs == [{"max_shard_size": "50GB", "has_state_dict": True}]

    # Simulate 29 GiB of CUDA weights with only 14 GiB free RAM -> does not stage whole state_dict on CPU.
    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: 29 << 30)
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 14 << 30)
    mod2 = TinyModule()
    mod2.hf_device_map = {"w": 0, "other": "cpu"}
    info2 = save_and_verify(mod2, FakeWriter({}), tmp_path / "a2")
    assert info2["ok"] and mod2.seen_kwargs == [{"max_shard_size": "5GB", "has_state_dict": False}]


def test_save_and_verify_retries_on_oom_and_cleans_staging(tmp_path, monkeypatch):
    """Issue #1375: a CUDA OOM (or weight-conversion RuntimeError wrapping a CUDA OOM) retries with bounded
    shards after clearing staging and succeeds without logging a spurious error event."""
    import torch
    from ablator import artifacts as artifacts_mod

    class OomOnceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.calls = 0

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB",
                            save_original_format=True, state_dict=None):
            self.calls += 1
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            if self.calls == 1:
                (out / "junk.safetensors").write_text("", encoding="utf-8")
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 224.00 MiB.")
            (out / "model.safetensors").write_text("weights" * 4, encoding="utf-8")
            (out / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: 20 << 30)
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 10 << 30)
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    mod = OomOnceModel()
    info = save_and_verify(mod, FakeWriter({}), tmp_path / "artifacts", tmp_path, manifest)
    assert info["ok"] and mod.calls == 2
    assert not (tmp_path / "artifacts" / "junk.safetensors").exists()
    events = [e for e in manifest_mod.load(tmp_path)["events"] if e["event"] == "save"]
    assert len(events) == 1 and events[0]["status"] == "ok"


def test_cpu_revert_weight_conversion_context_restores_original():
    """Issue #1375: _cpu_revert_weight_conversion_context wraps transformers.modeling_utils.revert_weight_conversion
    and restores it even if the body raises."""
    from transformers import modeling_utils
    from ablator.artifacts import _cpu_revert_weight_conversion_context

    orig = modeling_utils.revert_weight_conversion
    with _cpu_revert_weight_conversion_context():
        assert modeling_utils.revert_weight_conversion is not orig
    assert modeling_utils.revert_weight_conversion is orig

    try:
        with _cpu_revert_weight_conversion_context():
            assert modeling_utils.revert_weight_conversion is not orig
            raise ValueError("boom")
    except ValueError:
        pass
    assert modeling_utils.revert_weight_conversion is orig


def test_release_runtime_buffers_frees_hot_and_staging_without_unpinning():
    """Issue #1375: release_runtime_buffers releases hot experts and staging pools while keeping pinned CPU
    parameters intact for save_pretrained."""
    import torch
    from ablator.expert_offload import _DeviceStagingPool, _ModuleHotExperts, release_runtime_buffers

    class FakeExpert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.nn.Parameter(torch.ones(4, 2, 2), requires_grad=False)

    mod = FakeExpert()
    pool = _DeviceStagingPool(torch.device("cpu"), 1024)
    assert pool.total_bytes > 0
    mod._ablator_pinned = {"device": torch.device("cpu"), "names": ["down_proj"]}
    mod._ablator_staging = pool
    mod._ablator_hot = _ModuleHotExperts(
        mod,
        torch.device("cpu"),
        ["down_proj"],
        4,
        [0, 1],
    )
    parent = torch.nn.Module()
    parent.expert = mod
    parent._ablator_staging_pools = {torch.device("cpu"): pool}

    rec = release_runtime_buffers(parent)
    assert rec["hot_bytes"] > 0 and rec["staging_bytes"] > 0
    assert mod._ablator_hot is None
    assert pool.total_bytes == 0
    # Pinned metadata and CPU parameter remain intact for saving.
    assert hasattr(mod, "_ablator_pinned")
    assert mod.down_proj.device.type == "cpu" and mod.down_proj.shape == (4, 2, 2)


def test_stage_state_dict_cuda_to_cpu_preserves_tied_weight_aliasing(monkeypatch):
    """PR #1376 Round 1 (agy P1): tied weights sharing storage must share one CPU tensor after staging so
    transformers' `remove_tied_weights_from_state_dict` still detects them."""
    import torch
    from ablator import artifacts as artifacts_mod

    shared = torch.ones(8, 4)
    alias = shared.view_as(shared)
    other = torch.zeros(8, 4)

    class _FakeCudaTensor(torch.Tensor):
        pass

    copy_calls = 0

    class _ProxyTensor:
        def __init__(self, backing: torch.Tensor):
            self._backing = backing
            self.device = type("Dev", (), {"type": "cuda", "index": 0})()
            self.shape = backing.shape
            self.dtype = backing.dtype

        def numel(self):
            return self._backing.numel()

        def element_size(self):
            return self._backing.element_size()

        def data_ptr(self):
            return self._backing.data_ptr()

        def stride(self):
            return self._backing.stride()

        def untyped_storage(self):
            return self._backing.untyped_storage()

        def detach(self):
            return self

        def to(self, device):
            nonlocal copy_calls
            assert device == "cpu"
            copy_calls += 1
            return self._backing.clone()

    # Patch isinstance check for torch.Tensor by using real tensors and overriding _storage_identity + device check via
    # a thin wrapper around _stage_state_dict_cuda_to_cpu's tensor type.
    t1 = _ProxyTensor(shared)
    t2 = _ProxyTensor(alias)
    t3 = _ProxyTensor(other)
    monkeypatch.setattr(torch, "Tensor", (torch.Tensor, _ProxyTensor))
    staged = artifacts_mod._stage_state_dict_cuda_to_cpu(
        {"model.embed_tokens.weight": t1, "lm_head.weight": t2, "other.weight": t3}
    )
    assert copy_calls == 2
    assert staged["model.embed_tokens.weight"] is staged["lm_head.weight"]
    assert staged["model.embed_tokens.weight"].data_ptr() == staged["lm_head.weight"].data_ptr()
    assert staged["other.weight"].data_ptr() != staged["model.embed_tokens.weight"].data_ptr()


def test_cpu_revert_respects_host_ram_and_conversion_presence(monkeypatch):
    """PR #1376 Round 1 (codex P1, agy P1): _cpu_revert skips CPU copying when model has no conversions or
    when the state_dict's CUDA bytes exceed host/cgroup RAM headroom."""
    from types import SimpleNamespace
    from transformers import modeling_utils
    from ablator import artifacts as artifacts_mod

    staged_calls = []

    def fake_stage(sd, *, pop_source=False):
        staged_calls.append(dict(sd))
        return sd

    monkeypatch.setattr(artifacts_mod, "_stage_state_dict_cuda_to_cpu", fake_stage)
    monkeypatch.setattr(artifacts_mod, "_state_dict_cuda_bytes", lambda _sd: 20 << 30)
    monkeypatch.setattr(modeling_utils, "revert_weight_conversion", lambda _m, sd: sd)

    # 1. Model with no weight conversions: never stages to CPU even with ample host RAM.
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 100 << 30)
    dense_model = SimpleNamespace(_weight_conversions=[])
    with artifacts_mod._cpu_revert_weight_conversion_context():
        modeling_utils.revert_weight_conversion(dense_model, {"w": "placeholder"})
    assert staged_calls == []

    # 2. Model with weight conversions but tight host RAM (14 GiB < 20 GiB): must not copy to CPU.
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 14 << 30)
    moe_model = SimpleNamespace(_weight_conversions=["conv"])
    with artifacts_mod._cpu_revert_weight_conversion_context():
        modeling_utils.revert_weight_conversion(moe_model, {"w": "placeholder"})
    assert staged_calls == []

    # 3. Model with weight conversions and sufficient host RAM (60 GiB): stages to CPU.
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 60 << 30)
    with artifacts_mod._cpu_revert_weight_conversion_context():
        modeling_utils.revert_weight_conversion(moe_model, {"w": "placeholder"})
    assert len(staged_calls) == 1


def test_cpu_revert_weight_conversion_context_concurrent_restores_original():
    """PR #1376 Round 1 (codex P2): concurrent context entries capture orig under the lock and restore it cleanly."""
    import threading
    from transformers import modeling_utils
    from ablator.artifacts import _cpu_revert_weight_conversion_context

    orig = modeling_utils.revert_weight_conversion
    entered = threading.Event()
    release = threading.Event()

    def worker1():
        with _cpu_revert_weight_conversion_context():
            entered.set()
            release.wait(timeout=5.0)

    def worker2():
        entered.wait(timeout=5.0)
        with _cpu_revert_weight_conversion_context():
            pass

    t1 = threading.Thread(target=worker1)
    t2 = threading.Thread(target=worker2)
    t1.start()
    t2.start()
    entered.wait(timeout=5.0)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert modeling_utils.revert_weight_conversion is orig


def test_shard_size_retry_gates_by_total_model_size_and_host_ram(monkeypatch):
    """PR #1376 Round 1 (agy P2): shard-size retry candidates account for total offloaded model bytes and host
    RAM rather than `cuda_bytes` alone."""
    from ablator import artifacts as artifacts_mod

    # 60 GiB offloaded model with 4 GiB CUDA and 15 GiB free RAM: 50GB and 10GB shards must be rejected.
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 15 << 30)
    assert not artifacts_mod._shard_size_fits_host_ram("50GB", total_bytes=60 << 30, staged_cpu_bytes=4 << 30)
    assert not artifacts_mod._shard_size_fits_host_ram("10GB", total_bytes=60 << 30, staged_cpu_bytes=4 << 30)
    assert artifacts_mod._shard_size_fits_host_ram("2GB", total_bytes=60 << 30, staged_cpu_bytes=4 << 30)

    # 12 GiB offloaded model with 4 GiB CUDA and 40 GiB free RAM: 50GB single shard fits (effective shard = 12 GiB).
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 40 << 30)
    assert artifacts_mod._shard_size_fits_host_ram("50GB", total_bytes=12 << 30, staged_cpu_bytes=4 << 30)

    # Very tight host RAM (2 GiB): even the 2GB shard candidate must be rejected (PR #1376 codex round 4).
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 2 << 30)
    assert not artifacts_mod._shard_size_fits_host_ram("2GB", total_bytes=60 << 30, staged_cpu_bytes=0)

    calls = []

    class TightRamWriter:
        hf_device_map = {"w": 0, "other": "cpu"}

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB"):
            calls.append(max_shard_size)
            raise RuntimeError("We could not revert some weight conversions because of offlading.")

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        try:
            save_and_verify(TightRamWriter(), FakeWriter({}), Path(td) / "artifacts")
        except RuntimeError:
            pass
    assert calls == ["5GB"]


def test_save_and_verify_clears_failed_traceback_frames_before_retry(tmp_path, monkeypatch):
    """PR #1376 Round 2 (codex P1, agy P1): failed save_pretrained traceback frames are cleared before retrying so
    staged tensors in the failed frame are released before the next attempt."""
    import gc
    import weakref
    import torch
    from ablator import artifacts as artifacts_mod

    class _TrackedBuffer:
        pass

    leaked_ref = None
    seen_alive_on_retry = []

    class FailOnceHoldingRef(torch.nn.Module):
        hf_device_map = {"w": 0, "other": "cpu"}

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.calls = 0

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB",
                            save_original_format=True, state_dict=None):
            nonlocal leaked_ref
            self.calls += 1
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            if self.calls == 1:
                buf = _TrackedBuffer()
                leaked_ref = weakref.ref(buf)
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            gc.collect()
            seen_alive_on_retry.append(leaked_ref is not None and leaked_ref() is not None)
            (out / "model.safetensors").write_text("weights" * 4, encoding="utf-8")
            (out / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: 20 << 30)
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 10 << 30)
    mod = FailOnceHoldingRef()
    info = save_and_verify(mod, FakeWriter({}), tmp_path / "artifacts")
    assert info["ok"] and mod.calls == 2
    assert seen_alive_on_retry == [False]


def test_save_and_verify_recomputes_cuda_bytes_after_prepare_and_unwraps_final_oom(tmp_path, monkeypatch):
    """PR #1376 Round 2 (agy P3, codex P2): cuda_bytes is recomputed after `_prepare_model_for_save`, and when
    every retry fails with a weight-conversion RuntimeError wrapping a genuine CUDA OOM, the underlying
    OutOfMemoryError is raised directly."""
    import torch
    from ablator import artifacts as artifacts_mod

    # 1. Recomputing cuda_bytes after _prepare_model_for_save allows CPU staging once stranded GPU modules drop.
    cuda_readings = iter([30 << 30, 4 << 30])
    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: next(cuda_readings))
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 15 << 30)

    class StrandedModel(torch.nn.Module):
        hf_device_map = {"w": 0, "other": "cpu"}

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.saw_state_dict = None

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB",
                            save_original_format=True, state_dict=None):
            self.saw_state_dict = state_dict is not None
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.safetensors").write_text("weights" * 4, encoding="utf-8")
            (out / "config.json").write_text("{}", encoding="utf-8")

    m = StrandedModel()
    assert save_and_verify(m, FakeWriter({}), tmp_path / "a1")["ok"]
    assert m.saw_state_dict is True

    # 2. All retries fail with weight-conversion RuntimeError wrapping CUDA OOM -> surfaces OutOfMemoryError.
    class AlwaysWrappedOom:
        hf_device_map = {"w": 0, "other": "cpu"}

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB"):
            try:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 224.00 MiB.")
            except Exception:
                raise RuntimeError("We could not revert some weight conversions because of offlading.")

    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: 0)
    try:
        save_and_verify(AlwaysWrappedOom(), FakeWriter({}), tmp_path / "a2")
    except torch.cuda.OutOfMemoryError as exc:
        assert "224.00 MiB" in str(exc)
    else:
        raise AssertionError("expected underlying OutOfMemoryError to be surfaced")


def test_save_and_verify_expands_plan_when_oom_retry_hits_conversion_error(tmp_path, monkeypatch):
    """PR #1376 Round 3 (codex P2): if an initial CUDA OOM falls back to a smaller shard and that retry hits a
    weight-conversion revert RuntimeError, the retry plan expands to conversion remedies (including
    save_original_format=False) and succeeds."""
    import torch
    from ablator import artifacts as artifacts_mod

    wc_msg = "We could not revert some weight conversions because of offlading."

    class OomThenConversionFailModel(torch.nn.Module):
        hf_device_map = {"w": 0, "other": "cpu"}

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.calls = []

        def save_pretrained(self, out, safe_serialization=True, max_shard_size="50GB",
                            save_original_format=True, state_dict=None):
            self.calls.append((max_shard_size, save_original_format))
            out = Path(out)
            out.mkdir(parents=True, exist_ok=True)
            if len(self.calls) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            if save_original_format:
                raise RuntimeError(wc_msg)
            (out / "model.safetensors").write_text("weights" * 4, encoding="utf-8")
            (out / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(artifacts_mod, "_model_cuda_bytes", lambda _m: 20 << 30)
    monkeypatch.setattr(artifacts_mod, "_model_total_bytes", lambda _m: 40 << 30)
    monkeypatch.setattr("ablator.cuda_oom._host_bytes_free", lambda: 14 << 30)
    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    mod = OomThenConversionFailModel()
    info = save_and_verify(mod, FakeWriter({"tokenizer_config.json": "{}"}), tmp_path / "artifacts", tmp_path, manifest)
    assert info["ok"], info
    assert mod.calls == [("5GB", True), ("2GB", True), ("2GB", False)]
    ev = manifest_mod.load(tmp_path)["events"][-1]
    assert ev["status"] == "ok" and ev["details"]["save_original_format"] is False
