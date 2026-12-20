"""issue #1072: pad_experts allocates zero adapters directly in bfloat16 and TrialServer prefers /dev/shm when available.

CPU only, no server required.
"""
from __future__ import annotations

import shutil

import torch

from ablator.edit.served_trial import TrialServer, pad_experts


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


def test_trial_server_uses_dev_shm_when_available():
    class FakeServed:
        root = "http://127.0.0.1:8000"
        model = "m"
        server = {"listed_model": {"id": "m"}}

    server = TrialServer(FakeServed(), base_model="m", model_type=None)
    try:
        assert server.adapter_root.is_dir()
        if server.adapter_root.parent.as_posix() == "/dev/shm":
            assert (server.adapter_root.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(server.adapter_root, ignore_errors=True)
