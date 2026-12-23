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
                 "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "8"]) == 0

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
