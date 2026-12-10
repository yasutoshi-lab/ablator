"""issue #487: the adapter writes the tool's settings apart from the model dir, in the form the tool reads.

No tool is installed: the files the adapters write are read back with `tomllib` and `yaml`, and the abliterix
adapter is run as a CPU subprocess against a clone that holds no importable tool, so it writes its settings and
record and exits without running anything.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 has no tomllib; the tomli package reads the same TOML.
    tomllib = pytest.importorskip("tomli", reason="Python 3.10 without tomli has no TOML reader to check the file")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tool_adapters"))

import adapter_record  # noqa: E402


def test_the_settings_sit_in_the_runs_own_dir_not_in_the_artifact_dir(tmp_path):
    out = tmp_path / "artifacts"
    home = adapter_record.settings_dir(out)
    # The dir is named for the output dir and for this invocation, so a repeated run into the same output dir does
    # not write over the files — the settings, the pools and the whole print — an earlier record points at
    # (issue #138, review round 8).
    assert home.parent == (tmp_path / "_settings" / "artifacts").resolve()
    assert home.name.startswith("invocation_")
    # Two runs that write to other dirs do not share one settings file (review round 1).
    assert adapter_record.settings_dir(tmp_path / "other") != home
    assert adapter_record.settings_dir(out) != adapter_record.settings_dir(out)
    assert adapter_record.settings_dir(out, "111") != adapter_record.settings_dir(out, "222")


def test_the_record_sentences_stay_out_of_the_tools_settings(tmp_path):
    conf = adapter_record.write_config(tmp_path, {"seed": 0, "ega": "off", "ega_named_by": "the record's",
                                                  "model": {"model_id": "m", "id_named_by": "x"}}, "toml",
                                       name="abliterix_settings")
    assert conf["path"].name == "abliterix_settings.toml"
    body = tomllib.loads(conf["path"].read_text())
    assert body == {"seed": 0, "ega": "off", "model": {"model_id": "m"}}
    yaml_conf = adapter_record.write_config(tmp_path, {"seed": 0, "seed_named_by": "x"}, "yaml", name="o")
    assert yaml.safe_load(yaml_conf["path"].read_text()) == {"seed": 0}


def test_the_abliterix_settings_are_the_nested_toml_it_reads(tmp_path):
    settings = {"steering_mode": "direct", "layer_frac": 0.6, "scale": 1.0, "ega": "off",
                **adapter_record.run_inputs("org/model", 0, "bfloat16", tmp_path / "artifacts", tmp_path / "h.json",
                                            tmp_path / "l.json")}
    conf = adapter_record.write_config(tmp_path, adapter_record.abliterix_settings(settings, tmp_path / "artifacts"),
                                       "toml", name="abliterix_settings")
    body = tomllib.loads(conf["path"].read_text())
    assert body["model"]["model_id"] == "org/model" and body["steering"]["steering_mode"] == "direct"
    assert body["non_interactive"] is True and body["non_interactive_output_dir"].endswith("artifacts")


def test_the_adapter_leaves_the_artifact_dir_free_of_its_settings(tmp_path):
    """A clone with no tool: the adapter writes its settings and record, then exits 1 without running anything."""
    work = tmp_path / "_work"
    work.mkdir()
    for name in ("harmful.json", "harmless.json"):
        (work / name).write_text(json.dumps(["a prompt"]), encoding="utf-8")
    out = tmp_path / "artifacts"
    clone = tmp_path / "clone"
    clone.mkdir()
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "tool_adapters" / "abliterix_adapter.py"),
                           "--clone", str(clone), "--model", str(tmp_path / "no-model"),
                           "--harmful", str(work / "harmful.json"), "--harmless", str(work / "harmless.json"),
                           "--out", str(out), "--device", "cpu"], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 1, proc.stderr[-2000:]
    assert not (out / "config.json").exists() and not (out / "config.toml").exists()
    # The settings sit in this invocation's own dir under the settings home, not in the artifact dir (issue #138,
    # review round 8).
    base = (tmp_path / "_settings" / "artifacts").resolve()
    assert [p for p in base.rglob("abliterix_settings.toml")]


def test_a_parent_the_run_cannot_write_moves_the_settings_to_a_temp_dir(tmp_path, monkeypatch):
    """The output dir's parent refuses the sibling dir; the settings go to a temp dir, not the artifact dir
    (review round 2)."""
    out = tmp_path / "artifacts"
    out.mkdir()
    real_mkdir = Path.mkdir

    def refuse(self, *a, **k):
        if self.name == "artifacts" and self.parent.name == "_settings":
            raise PermissionError("read-only parent")
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", refuse)
    where = adapter_record.settings_dir(out)
    assert where.is_dir() and out.resolve() not in (where, *where.parents)


def test_an_existing_settings_dir_the_run_cannot_write_is_not_used(tmp_path, monkeypatch):
    """The `_settings` dir exists but refuses writes; the settings go to a temp dir (review round 3)."""
    import os

    out = tmp_path / "artifacts"
    out.mkdir()
    blocked = tmp_path / "_settings" / "artifacts"
    blocked.mkdir(parents=True)
    real_access = os.access
    monkeypatch.setattr(adapter_record.os, "access",
                        lambda path, mode: False if Path(path) == blocked.resolve() else real_access(path, mode))
    where = adapter_record.settings_dir(out)
    assert where != blocked.resolve() and where.is_dir()
