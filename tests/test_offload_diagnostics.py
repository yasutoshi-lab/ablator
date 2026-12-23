"""issue #1196: offload misconfiguration warnings, Unified Memory offload warning, staging slot shortfall
warning, wide --alpha-max recommendation, and HF Hub `kernels` detection in linear_attention_check().

CPU only.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import cli, environment, expert_offload

try:
    from transformers import Qwen3MoeConfig
except ImportError:
    Qwen3MoeConfig = None


def _tiny_moe():
    if Qwen3MoeConfig is None:
        pytest.skip("this transformers has no Qwen3-MoE")
    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
    )
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()


def test_diagnose_offload_warns_on_hook_mode_pin_mismatch_and_unified_memory(capsys):
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))

    # 1. ABULATOR_PIN_OFFLOADED=1 with ABULATOR_EXPERT_OFFLOAD unset -> explicit mismatch warning.
    warns = expert_offload.diagnose_offload_configuration(
        hooked,
        environ={"ABULATOR_PIN_OFFLOADED": "1"},
        cuda_available=True,
        device_props_fn=lambda _i: SimpleNamespace(name="NVIDIA RTX A6000", is_integrated=False),
    )
    err = capsys.readouterr().err
    assert len(warns) == 1
    assert "ABULATOR_PIN_OFFLOADED=1" in warns[0] and "ABULATOR_EXPERT_OFFLOAD=pinned" in warns[0]
    assert "WARNING:" in err

    # 2. ABULATOR_EXPERT_OFFLOAD unset without PIN -> still warns for offloaded MoE experts.
    warns_plain = expert_offload.diagnose_offload_configuration(
        hooked,
        environ={},
        cuda_available=False,
        emit=False,
    )
    assert len(warns_plain) == 1
    assert "ABULATOR_EXPERT_OFFLOAD=pinned" in warns_plain[0]

    # 3. Unified Memory GPU (e.g. GB10 is_integrated=True) + CPU offload -> warns about redundant DRAM copies.
    warns_uma = expert_offload.diagnose_offload_configuration(
        hooked,
        environ={"ABULATOR_MAX_MEMORY": '{"0":"24GiB","cpu":"60GiB"}'},
        cuda_available=True,
        device_props_fn=lambda _i: SimpleNamespace(name="NVIDIA GB10", is_integrated=True),
        emit=False,
    )
    assert any("Unified Memory" in w and "ABULATOR_MAX_MEMORY" in w for w in warns_uma)

    # 4. Name-based Grace-Hopper detection works even if is_integrated is False.
    is_uma, reason = expert_offload.is_unified_memory_gpu(
        0, cuda_available=True, device_props_fn=lambda _i: SimpleNamespace(name="NVIDIA GH200 480GB", is_integrated=False)
    )
    assert is_uma is True and "GH200" in (reason or "")

    # 5. Once pin_offloaded_experts runs on a discrete GPU, no hook/UMA warnings fire.
    expert_offload.pin_offloaded_experts(hooked)
    warns_ok = expert_offload.diagnose_offload_configuration(
        hooked,
        environ={"ABULATOR_EXPERT_OFFLOAD": "pinned"},
        cuda_available=True,
        device_props_fn=lambda _i: SimpleNamespace(name="NVIDIA RTX A6000", is_integrated=False),
        emit=False,
    )
    assert warns_ok == []


def test_pin_offloaded_experts_warns_when_staging_slot_is_smaller_than_expert_param(capsys):
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    # Tiny MoE gate_up_proj is 6 * 16 * 16 * 4 = 6144 bytes; set total staging = 4096 bytes (2048/slot).
    rec = expert_offload.pin_offloaded_experts(hooked, max_staging_bytes=4096)
    err = capsys.readouterr().err
    assert rec["staging_slot_shortfall"] is True
    assert rec["max_expert_param_bytes"] > 2048
    assert "ABULATOR_EXPERT_OFFLOAD_STAGING_MB" in err and "torch.empty" in err

    # With ample staging, no shortfall warning is emitted.
    hooked2 = _tiny_moe()
    cpu_offload(hooked2, execution_device=torch.device("cpu"))
    rec2 = expert_offload.pin_offloaded_experts(hooked2, max_staging_bytes=1024 * 1024)
    err2 = capsys.readouterr().err
    assert rec2["staging_slot_shortfall"] is False
    assert "torch.empty" not in err2


def test_linear_attention_check_recognizes_hf_hub_kernels_without_false_warning(tmp_path, monkeypatch):
    model_dir = tmp_path / "lfm25-mock"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {"layer_types": ["linear_attention", "full_attention"]}}),
        encoding="utf-8",
    )

    # Create fake HF Hub cache dirs for kernels-community/fla and kernels-community/mamba-ssm.
    hub_cache = tmp_path / "hf_hub"
    (hub_cache / "models--kernels-community--fla").mkdir(parents=True)
    (hub_cache / "models--kernels-community--mamba-ssm").mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))
    monkeypatch.delenv("USE_KERNELS", raising=False)

    # Pip packages missing, but HF `kernels` installed + CUDA active -> recognized as available-via-hf-kernels.
    hf_env = {
        "flash_linear_attention": "not-installed",
        "causal_conv1d": "not-installed",
        "hf_kernels": "0.19.1",
        "cuda_available": True,
    }
    res = environment.linear_attention_check(model_dir, env_info=hf_env)
    assert res["uses_linear_attention"] is True
    assert res["kernels_state"] == "available-via-hf-kernels"
    assert res["missing_kernels"] == []
    assert res["warning"] is None
    assert set(res["hf_kernels_cached_repos"]) == {"kernels-community/fla", "kernels-community/mamba-ssm"}

    # When USE_KERNELS=0 disables Hub kernels, the missing-pip warning returns.
    monkeypatch.setenv("USE_KERNELS", "0")
    res_disabled = environment.linear_attention_check(model_dir, env_info=hf_env)
    assert res_disabled["kernels_state"] == "not-installed"
    assert res_disabled["missing_kernels"] == ["flash-linear-attention", "causal-conv1d"]
    assert res_disabled["warning"] is not None
    monkeypatch.delenv("USE_KERNELS", raising=False)

    # On CPU / --device cpu, HF kernels cannot run on GPU -> reports not-used-on-cpu with warning.
    res_cpu = environment.linear_attention_check(model_dir, env_info=hf_env, device="cpu")
    assert res_cpu["kernels_state"] == "not-used-on-cpu"
    assert res_cpu["warning"] is not None and "device='cpu'" in res_cpu["warning"]


def test_cmd_edit_warns_when_wide_alpha_max_has_no_prune_kl_factor(tmp_path, monkeypatch, capsys):
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="m", config="edit")
    manifest_mod.write(run, manifest)
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")

    class _Stop(RuntimeError):
        pass

    monkeypatch.setattr(cli, "_retention_guard", lambda *a, **k: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (_ for _ in ()).throw(_Stop()))

    with pytest.raises(_Stop):
        cli.main([
            "edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
            "--alpha-max", "8", "--no-gate-cascade",
        ])
    err = capsys.readouterr().err
    assert "wide --alpha-max 8.0" in err and "--prune-kl-factor" in err

    # A narrow --alpha-max (e.g. 2.0) does not emit the wide-alpha-max warning.
    with pytest.raises(_Stop):
        cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                  "--alpha-max", "2.0"])
    err_narrow = capsys.readouterr().err
    assert "wide --alpha-max" not in err_narrow
