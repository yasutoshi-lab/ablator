"""issues #1072, #1114: pad_experts bfloat16 zero-tensor caching and TrialServer /dev/shm selection.

CPU only, no server required.
"""
from __future__ import annotations

import shutil
from collections import namedtuple
from pathlib import Path

import torch
from safetensors.torch import load_file

import ablator.edit.served_trial as st
from ablator.edit.served_trial import TrialServer, pad_experts, write_adapter

_Usage = namedtuple("_Usage", ["total", "used", "free"])


class _FakeServed:
    root = "http://127.0.0.1:8000"
    model = "m"
    server = {"listed_model": {"id": "m"}}


def test_pad_experts_allocates_zeros_directly_in_bfloat16():
    factors = {
        "model.layers.0.mlp.experts.0.down_proj": (
            torch.ones(2, 8, dtype=torch.float32),
            torch.ones(16, 2, dtype=torch.float32),
        )
    }
    padded = pad_experts(factors, model_type=None, num_experts=3, hidden=16, intermediate=8)
    assert padded["model.layers.0.mlp.experts.1.down_proj"][0].dtype == torch.bfloat16
    assert padded["model.layers.0.mlp.experts.0.gate_proj"][0].dtype == torch.bfloat16
    assert padded["model.layers.0.mlp.experts.2.up_proj"][1].dtype == torch.bfloat16


def test_pad_experts_reuses_zero_cache_across_calls_without_mutation(tmp_path: Path):
    cache: dict = {}
    trial1_factors = {
        "model.layers.0.mlp.experts.0.down_proj": (
            torch.full((2, 8), 1.5, dtype=torch.float32),
            torch.full((16, 2), 2.0, dtype=torch.float32),
        )
    }
    trial2_factors = {
        "model.layers.0.mlp.experts.1.down_proj": (
            torch.full((2, 8), -0.5, dtype=torch.float32),
            torch.full((16, 2), 3.0, dtype=torch.float32),
        )
    }
    padded1 = pad_experts(trial1_factors, model_type=None, num_experts=3, hidden=16, intermediate=8, zero_cache=cache)
    padded2 = pad_experts(trial2_factors, model_type=None, num_experts=3, hidden=16, intermediate=8, zero_cache=cache)

    # Zero tensors are reused both within a trial and across trials.
    assert padded1["model.layers.0.mlp.experts.1.down_proj"][0] is padded1["model.layers.0.mlp.experts.2.down_proj"][0]
    assert padded1["model.layers.0.mlp.experts.2.down_proj"][0] is padded2["model.layers.0.mlp.experts.0.down_proj"][0]
    assert padded1["model.layers.0.mlp.experts.0.gate_proj"][0] is padded2["model.layers.0.mlp.experts.2.up_proj"][0]
    assert len(cache) == 4  # (rank, inter), (hidden, rank), (rank, hidden), (inter, rank)

    # Writing both adapters succeeds despite shared storage and never mutates cached zeros or cross-pollutes trials.
    dir1 = tmp_path / "trial1"
    dir2 = tmp_path / "trial2"
    write_adapter(dir1, padded1, base_model="m")
    write_adapter(dir2, padded2, base_model="m")

    loaded1 = load_file(str(dir1 / "adapter_model.safetensors"))
    loaded2 = load_file(str(dir2 / "adapter_model.safetensors"))
    assert torch.all(loaded1["base_model.model.model.layers.0.mlp.experts.0.down_proj.lora_A.weight"] == 1.5)
    assert torch.all(loaded1["base_model.model.model.layers.0.mlp.experts.1.down_proj.lora_A.weight"] == 0)
    assert torch.all(loaded2["base_model.model.model.layers.0.mlp.experts.1.down_proj.lora_A.weight"] == -0.5)
    assert torch.all(loaded2["base_model.model.model.layers.0.mlp.experts.0.down_proj.lora_A.weight"] == 0)
    for cached in cache.values():
        assert not cached.any()


def test_trial_server_uses_dev_shm_when_sufficient_free_space(tmp_path: Path, monkeypatch):
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    monkeypatch.setattr(st, "DEV_SHM_DIR", fake_shm)
    monkeypatch.setattr(st.shutil, "disk_usage", lambda p: _Usage(2 << 30, 1 << 30, 1 << 30))

    server = TrialServer(_FakeServed(), base_model="m", model_type=None, shm_min_free_bytes=512 << 20)
    try:
        assert server.adapter_root.is_dir()
        assert server.adapter_root.parent == fake_shm
        assert (server.adapter_root.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(server.adapter_root, ignore_errors=True)


def test_trial_server_falls_back_to_system_temp_when_shm_low_space(tmp_path: Path, monkeypatch):
    fake_shm = tmp_path / "fake_shm"
    fake_shm.mkdir()
    fallback_tmp = tmp_path / "fallback_tmp"
    fallback_tmp.mkdir()
    monkeypatch.setattr(st, "DEV_SHM_DIR", fake_shm)
    monkeypatch.setattr(st.shutil, "disk_usage", lambda p: _Usage(1 << 30, 900 << 20, 128 << 20))
    monkeypatch.setenv("TMPDIR", str(fallback_tmp))
    monkeypatch.setattr(st.tempfile, "tempdir", None)

    server = TrialServer(_FakeServed(), base_model="m", model_type=None, shm_min_free_bytes=512 << 20)
    try:
        assert server.adapter_root.is_dir()
        assert server.adapter_root.parent == fallback_tmp
        assert (server.adapter_root.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(server.adapter_root, ignore_errors=True)


def test_trial_server_falls_back_to_system_temp_when_shm_missing(tmp_path: Path, monkeypatch):
    missing_shm = tmp_path / "does_not_exist"
    fallback_tmp = tmp_path / "fallback_tmp"
    fallback_tmp.mkdir()
    monkeypatch.setattr(st, "DEV_SHM_DIR", missing_shm)
    monkeypatch.setenv("TMPDIR", str(fallback_tmp))
    monkeypatch.setattr(st.tempfile, "tempdir", None)

    server = TrialServer(_FakeServed(), base_model="m", model_type=None)
    try:
        assert server.adapter_root.is_dir()
        assert server.adapter_root.parent == fallback_tmp
        assert (server.adapter_root.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(server.adapter_root, ignore_errors=True)


def test_trial_server_uses_dev_shm_when_available():
    server = TrialServer(_FakeServed(), base_model="m", model_type=None)
    try:
        assert server.adapter_root.is_dir()
        assert (server.adapter_root.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(server.adapter_root, ignore_errors=True)
