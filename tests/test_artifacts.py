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
from ablator.artifacts import check_message, save_and_verify, verify_artifact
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
