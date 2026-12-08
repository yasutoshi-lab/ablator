"""issue #507: the abliterix adapter names EGA from what the call asked for and what the model has, and does not
run EGA on a model with no expert modules.

CPU only: the model is a config written to a temporary dir, the clone is an empty dir, and no tool is imported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "tool_adapters"))

import abliterix_adapter  # noqa: E402


def _args(ega="off", mode="direct"):
    return argparse.Namespace(steering_mode=mode, ega=ega, layer_frac=0.6, scale=1.0)


@pytest.mark.parametrize("args, is_moe, part", [
    (_args(ega="on"), True, "EGA can reach"),
    (_args(mode="ega"), True, "EGA can reach"),
    (_args(ega="on"), False, "did not run the tool"),
    (_args(mode="ega"), False, "did not run the tool"),
    (_args(ega="on"), None, "could not be read"),
    (_args(), True, "left EGA off"),
    (_args(), None, "could not be read"),
    (_args(), False, "no expert modules, so EGA was not used"),
])
def test_ega_is_named_from_the_call_and_the_model(args, is_moe, part):
    assert part in abliterix_adapter.settings_for(args, is_moe)["ega_named_by"]


def test_an_unreadable_config_is_not_read_as_a_dense_model(tmp_path):
    assert abliterix_adapter.is_moe_of(str(tmp_path / "no-such-model")) is None


def test_ega_on_a_dense_model_is_not_run(tmp_path, monkeypatch, capsys):
    from transformers import LlamaConfig

    model_dir = tmp_path / "dense"
    LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2).save_pretrained(model_dir)
    (tmp_path / "harmful.json").write_text("[]", encoding="utf-8")
    (tmp_path / "harmless.json").write_text("[]", encoding="utf-8")
    (tmp_path / "clone").mkdir()
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["abliterix_adapter.py", "--clone", str(tmp_path / "clone"),
                                      "--model", str(model_dir), "--harmful", str(tmp_path / "harmful.json"),
                                      "--harmless", str(tmp_path / "harmless.json"), "--out", str(out),
                                      "--ega", "on"])
    with pytest.raises(SystemExit) as exit_info:
        abliterix_adapter.main()
    assert exit_info.value.code == 1
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["status"] == "not run" and "did not run the tool" in record["read_as"]


def test_the_expert_count_is_read_under_every_key_and_on_the_text_block():
    """review round 1: DeepSeek puts the count as `n_routed_experts`, and a wrapper puts it on its text block."""
    assert abliterix_adapter.is_moe_in({"n_routed_experts": 64})
    assert abliterix_adapter.is_moe_in({"text_config": {"num_experts": 8}})
    assert not abliterix_adapter.is_moe_in({"hidden_size": 8, "text_config": {"hidden_size": 8}})
