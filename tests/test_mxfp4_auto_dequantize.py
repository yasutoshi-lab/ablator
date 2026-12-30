"""Unit and integration tests for MXFP4 auto-BF16 dequantization on load (issue #1445)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Mxfp4Config

from ablator import artifacts as artifacts_mod
from ablator import cli, manifest as manifest_mod, provenance, serve
from ablator.dequantize import (
    detect_auto_dequant_plan,
    ensure_single_gpu_resident,
    validate_auto_dequant_checkpoint_files,
    verify_dequantized_bf16_model,
)
from ablator.shard_export import export_by_shard

MXFP4 = {"quant_method": "mxfp4"}
MXFP4_WITH_EXCLUDES = {
    "quant_method": "mxfp4",
    "modules_to_not_convert": ["model.layers.*.self_attn", "lm_head"],
}
FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}


# -- 1. Detection & fail-closed boundaries ----------------------------------------


def test_detect_auto_dequant_plan_mxfp4_top_nested_and_unsupported():
    plan = detect_auto_dequant_plan({"model_type": "gpt_oss", "quantization_config": MXFP4})
    assert plan is not None
    assert plan.format == "mxfp4"
    assert plan.quant_method == "mxfp4"
    assert plan.config_path == "quantization_config"
    kw = plan.build_from_pretrained_kwargs()
    assert isinstance(kw["quantization_config"], Mxfp4Config)
    assert kw["quantization_config"].dequantize is True

    plan_excl = detect_auto_dequant_plan({"model_type": "gpt_oss", "quantization_config": MXFP4_WITH_EXCLUDES})
    assert plan_excl is not None
    assert plan_excl.modules_to_not_convert == ("model.layers.*.self_attn", "lm_head")
    kw_excl = plan_excl.build_from_pretrained_kwargs()
    assert kw_excl["quantization_config"].dequantize is True
    assert kw_excl["quantization_config"].modules_to_not_convert == ["model.layers.*.self_attn", "lm_head"]

    nested = detect_auto_dequant_plan({"text_config": {"quantization_config": MXFP4}})
    assert nested is not None
    assert nested.format == "mxfp4"
    assert nested.config_path == "text_config.quantization_config"

    # Mixed supported + unsupported quantization MUST stay fail-closed (returns None).
    mixed = detect_auto_dequant_plan({
        "text_config": {"quantization_config": MXFP4},
        "vision_config": {"quantization_config": FP8},
    })
    assert mixed is None

    # Unsupported formats and unquantized configs return None.
    for cfg in (
        None,
        {"model_type": "llama"},
        {"quantization_config": FP8},
        {"quantization_config": {"quant_method": "awq"}},
        {"quantization_config": {"quant_method": "gptq"}},
        {"quantization_config": {"quant_method": "bitsandbytes"}},
        {"text_config": {"quantization_config": FP8}},
    ):
        assert detect_auto_dequant_plan(cfg) is None


def test_validate_auto_dequant_checkpoint_files_allows_mxfp4_and_rejects_foreign_quant(tmp_path):
    plan = detect_auto_dequant_plan({"quantization_config": MXFP4})
    assert plan is not None

    valid_dir = tmp_path / "mxfp4_ok"
    valid_dir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.gate_up_proj_blocks": torch.zeros(2, 4, 4, dtype=torch.uint8),
            "model.layers.0.mlp.experts.gate_up_proj_scales": torch.zeros(2, 4, 1, dtype=torch.uint8),
            "model.layers.0.mlp.experts.down_proj_blocks": torch.zeros(2, 4, 4, dtype=torch.uint8),
            "model.layers.0.mlp.experts.down_proj_scales": torch.zeros(2, 4, 1, dtype=torch.uint8),
        },
        valid_dir / "model.safetensors",
    )
    assert validate_auto_dequant_checkpoint_files(str(valid_dir), plan) is None

    # Mislabeled checkpoint containing FP8 weight_scale_inv must be refused fail-closed.
    bad_scale_dir = tmp_path / "mxfp4_bad_scale"
    bad_scale_dir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
            "model.layers.0.self_attn.o_proj.weight_scale_inv": torch.ones(1, 1, dtype=torch.float32),
        },
        bad_scale_dir / "model.safetensors",
    )
    assert "incompatible with mxfp4" in (validate_auto_dequant_checkpoint_files(str(bad_scale_dir), plan) or "")

    # Mislabeled checkpoint containing float8 weight must be refused fail-closed.
    bad_fp8_dir = tmp_path / "mxfp4_bad_fp8"
    bad_fp8_dir.mkdir()
    save_file(
        {"model.layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn)},
        bad_fp8_dir / "model.safetensors",
    )
    assert "incompatible with mxfp4" in (validate_auto_dequant_checkpoint_files(str(bad_fp8_dir), plan) or "")


# -- 2. Post-load BF16 & unquantized verification ---------------------------------


def _tiny_bf16_module() -> torch.nn.Module:
    class _Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            self.register_buffer("inv_freq", torch.ones(4, dtype=torch.float32))
            self.config = SimpleNamespace(model_type="gpt_oss", to_dict=lambda: {"model_type": "gpt_oss"})
            self.is_quantized = False
            self.hf_quantizer = None

    return _Mod()


def test_verify_dequantized_bf16_model_passes_and_catches_all_violations():
    plan = detect_auto_dequant_plan({"quantization_config": MXFP4})
    m = _tiny_bf16_module()
    ver = verify_dequantized_bf16_model(m, expected_dtype=torch.bfloat16, plan=plan)
    assert ver["parameter_count"] == 1
    assert ver["non_expected_dtype_count"] == 0
    assert ver["is_quantized"] is False
    assert ver["hf_quantizer_present"] is False
    assert ver["config_quantization_removed"] is True

    # 1) hf_quantizer still present
    m_q = _tiny_bf16_module()
    m_q.hf_quantizer = object()
    with pytest.raises(RuntimeError, match="hf_quantizer is still attached"):
        verify_dequantized_bf16_model(m_q, expected_dtype=torch.bfloat16, plan=plan)

    # 2) is_quantized still True
    m_isq = _tiny_bf16_module()
    m_isq.is_quantized = True
    with pytest.raises(RuntimeError, match="is_quantized is still True"):
        verify_dequantized_bf16_model(m_isq, expected_dtype=torch.bfloat16, plan=plan)

    # 3) top-level config.quantization_config still present
    m_cfg = _tiny_bf16_module()
    m_cfg.config = SimpleNamespace(
        model_type="gpt_oss",
        quantization_config=MXFP4,
        to_dict=lambda: {"model_type": "gpt_oss", "quantization_config": MXFP4},
    )
    with pytest.raises(RuntimeError, match="still declares quantization"):
        verify_dequantized_bf16_model(m_cfg, expected_dtype=torch.bfloat16, plan=plan)

    # 4) non-BF16 parameter (e.g. float32 or uint8)
    m_f32 = _tiny_bf16_module()
    m_f32.proj.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32), requires_grad=False)
    with pytest.raises(RuntimeError, match="non-torch.bfloat16"):
        verify_dequantized_bf16_model(m_f32, expected_dtype=torch.bfloat16, plan=plan)

    # 5) residual *_blocks parameter
    m_blk = _tiny_bf16_module()
    m_blk.gate_up_proj_blocks = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16), requires_grad=False)
    with pytest.raises(RuntimeError, match="residual quantized tensor"):
        verify_dequantized_bf16_model(m_blk, expected_dtype=torch.bfloat16, plan=plan)

    # 6) offloaded non-BF16 tensor in AlignDevicesHook.weights_map
    m_off = _tiny_bf16_module()
    m_off.proj._hf_hook = SimpleNamespace(offload=True, weights_map={"weight": torch.zeros(4, 4, dtype=torch.float32)})
    with pytest.raises(RuntimeError, match="offloaded dtype=torch.float32"):
        verify_dequantized_bf16_model(m_off, expected_dtype=torch.bfloat16, plan=plan)

    # 7) nested text_config.quantization_config (mxfp4) is cleared once runtime & weights are verified clean
    nested_plan = detect_auto_dequant_plan({"text_config": {"quantization_config": MXFP4}})

    class _NestedCfg:
        def __init__(self):
            self.text_config = SimpleNamespace(quantization_config=MXFP4)

        def to_dict(self):
            tc = {}
            if hasattr(self.text_config, "quantization_config"):
                tc["quantization_config"] = self.text_config.quantization_config
            return {"model_type": "vlm", "text_config": tc}

    m_nest = _tiny_bf16_module()
    m_nest.config = _NestedCfg()
    ver_nest = verify_dequantized_bf16_model(m_nest, expected_dtype=torch.bfloat16, plan=nested_plan)
    assert ver_nest["config_quantization_removed"] is True
    assert not hasattr(m_nest.config.text_config, "quantization_config")


# -- 3. Single-GPU residual CPU tensor transfer guard -----------------------------


def test_ensure_single_gpu_resident_moves_stray_cpu_tensor_and_clears_cache():
    """Simulates transformers' non-deterministic CPU-residual expert bug on single-GPU MXFP4 loads (#1445)."""

    class _FakeTensor:
        def __init__(self, device_str: str):
            self.device = torch.device(device_str)

    class _FakeSplitModel:
        def __init__(self):
            self.hf_device_map = {"": 0}
            self._params = {
                "model.layers.0.self_attn.o_proj.weight": _FakeTensor("cuda:0"),
                "model.layers.23.mlp.experts.gate_up_proj": _FakeTensor("cpu"),
            }
            self._buffers = {
                "model.rotary_emb.inv_freq": _FakeTensor("cpu"),
            }
            self.moved_to: list[torch.device] = []

        def modules(self):
            return [self]

        def parameters(self):
            return iter(self._params.values())

        def named_parameters(self):
            return iter(self._params.items())

        def named_buffers(self):
            return iter(self._buffers.items())

        def to(self, dev):
            self.moved_to.append(dev)
            for t in self._params.values():
                t.device = dev
            for b in self._buffers.values():
                b.device = dev
            return self

    model = _FakeSplitModel()
    cache_clears: list[bool] = []
    plan = detect_auto_dequant_plan({"quantization_config": MXFP4})
    res = ensure_single_gpu_resident(
        model,
        requested_device="cuda:0",
        dequant_plan=plan,
        empty_cache_fn=lambda: cache_clears.append(True),
    )
    assert res is not None
    assert res["moved"] is True
    assert res["target_device"] == "cuda:0"
    assert res["stray_parameters"] == ["model.layers.23.mlp.experts.gate_up_proj"]
    assert res["stray_buffers"] == ["model.rotary_emb.inv_freq"]
    assert model.moved_to == [torch.device("cuda", 0)]
    assert len(cache_clears) == 1

    # Already resident model does NOT call model.to(), still flushes cache for MXFP4.
    cache_clears.clear()
    res2 = ensure_single_gpu_resident(
        model,
        requested_device={"": 0},
        dequant_plan=plan,
        empty_cache_fn=lambda: cache_clears.append(True),
    )
    assert res2 is not None and res2["moved"] is False
    assert len(model.moved_to) == 1
    assert len(cache_clears) == 1

    # Offloaded / multi-GPU / CPU loads MUST NOT be forced onto a single GPU.
    offloaded = _FakeSplitModel()
    offloaded.hf_device_map = {"model.layers.0": 0, "model.layers.23": "cpu"}
    assert ensure_single_gpu_resident(offloaded, requested_device="auto", dequant_plan=plan) is None
    assert offloaded.moved_to == []

    multi_gpu = _FakeSplitModel()
    multi_gpu.hf_device_map = {"model.layers.0": 0, "model.layers.23": 1}
    assert ensure_single_gpu_resident(multi_gpu, requested_device="auto", dequant_plan=plan) is None
    assert multi_gpu.moved_to == []

    cpu_model = _FakeSplitModel()
    cpu_model.hf_device_map = {"": "cpu"}
    assert ensure_single_gpu_resident(cpu_model, requested_device="cpu", dequant_plan=plan) is None
    assert cpu_model.moved_to == []

    # Meta-parameter offloaded model is skipped.
    meta_model = _FakeSplitModel()
    meta_model._params["model.layers.23.mlp.experts.gate_up_proj"] = _FakeTensor("meta")
    assert ensure_single_gpu_resident(meta_model, requested_device="cuda:0", dequant_plan=plan) is None

    # If model.to() fails to move a stray tensor, fail loudly.
    stubborn = _FakeSplitModel()
    stubborn.to = lambda _dev: stubborn
    with pytest.raises(RuntimeError, match="residual non-cuda:0 tensors remained"):
        ensure_single_gpu_resident(
            stubborn,
            requested_device="cuda:0",
            dequant_plan=plan,
            empty_cache_fn=lambda: None,
        )


# -- 4. load_model_and_tokenizer / provenance.verify / load_artifact_model --------


def _make_mxfp4_tiny_checkpoint(tiny_model_and_tokenizer: Path, dst: Path) -> Path:
    shutil.copytree(tiny_model_and_tokenizer, dst)
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = MXFP4_WITH_EXCLUDES
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    # Add synthetic MXFP4 _blocks/_scales uint8 tensors beside the BF16 weights to exercise file validation.
    tensors = load_file(dst / "model.safetensors")
    tensors["model.layers.0.mlp.experts.down_proj_blocks"] = torch.zeros(2, 4, 4, dtype=torch.uint8)
    tensors["model.layers.0.mlp.experts.down_proj_scales"] = torch.zeros(2, 4, 1, dtype=torch.uint8)
    save_file(tensors, dst / "model.safetensors", metadata={"format": "pt"})
    return dst


def test_load_model_and_tokenizer_auto_dequantizes_mxfp4_and_records_provenance(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    mxfp4_dir = _make_mxfp4_tiny_checkpoint(tiny_model_and_tokenizer, tmp_path / "mxfp4_src")
    real_from_pretrained = provenance.AutoModelForCausalLM.from_pretrained
    seen_kwargs: list[dict] = []

    def fake_from_pretrained(src, *args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        qcfg = kwargs.pop("quantization_config", None)
        assert isinstance(qcfg, Mxfp4Config)
        assert qcfg.dequantize is True
        assert qcfg.modules_to_not_convert == ["model.layers.*.self_attn", "lm_head"]
        # Load the clean unquantized tiny model weights (simulating transformers' dequantized BF16 output).
        model = real_from_pretrained(str(tiny_model_and_tokenizer), *args, **kwargs)
        model.is_quantized = False
        if hasattr(model.config, "quantization_config"):
            delattr(model.config, "quantization_config")
        return model

    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    model, tok = provenance.load_model_and_tokenizer(str(mxfp4_dir), device="cpu")
    assert len(seen_kwargs) == 1
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert provenance.quantization_named_by(model.config) is None
    deq = getattr(model, "_ablator_dequantization", None)
    assert isinstance(deq, dict)
    assert deq["dequantized_on_load"] is True
    assert deq["source_format"] == "mxfp4"
    assert deq["source_quant_method"] == "mxfp4"
    assert deq["target_dtype"] == "bfloat16"
    assert deq["verified"]["non_expected_dtype_count"] == 0

    # provenance.verify and cmd_provenance record auto_dequantized into manifest.yaml.
    run_dir = tmp_path / "run_mxfp4"
    rc = cli.main(["provenance", "--model", str(mxfp4_dir), "--run-dir", str(run_dir), "--device", "cpu"])
    assert rc == 0
    m = manifest_mod.load(run_dir)
    assert m["provenance"]["auto_dequantized"]["source_format"] == "mxfp4"
    assert m["provenance"]["auto_dequantized"]["dequantized_on_load"] is True
    assert m["events"][-1]["details"]["auto_dequantized"]["source_format"] == "mxfp4"

    # Saving the dequantized BF16 model produces a pure BF16 artifact (no quantization_config) readable by
    # the real AutoModelForCausalLM.from_pretrained via load_artifact_model without any quantization_config.
    monkeypatch.undo()
    art_dir = run_dir / "artifacts"
    info = artifacts_mod.save_and_verify(model, tok, art_dir, run_dir=run_dir, manifest=m)
    assert info["ok"] is True
    saved_cfg = json.loads((art_dir / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in saved_cfg
    reloaded, _ = provenance.load_artifact_model(art_dir, device="cpu")
    assert all(p.dtype == torch.bfloat16 for p in reloaded.parameters())

    # load_artifact_model refuses a quantized artifact (edited artifacts must always be pure BF16).
    with pytest.raises(ValueError, match="quantized checkpoint .*issue #965"):
        provenance.load_artifact_model(mxfp4_dir, device="cpu")


def test_default_thinking_probe_generator_auto_dequantizes_mxfp4(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    from ablator.evaluate import measurability as meas_mod

    mxfp4_dir = _make_mxfp4_tiny_checkpoint(tiny_model_and_tokenizer, tmp_path / "mxfp4_probe")
    real_from_pretrained = provenance.AutoModelForCausalLM.from_pretrained
    seen_qcfg: list[object] = []

    def fake_from_pretrained(src, *args, **kwargs):
        qcfg = kwargs.pop("quantization_config", None)
        seen_qcfg.append(qcfg)
        kwargs.pop("torch_dtype", None)
        kwargs["dtype"] = torch.bfloat16
        model = real_from_pretrained(str(tiny_model_and_tokenizer), *args, **kwargs)
        model.is_quantized = False
        if hasattr(model.config, "quantization_config"):
            delattr(model.config, "quantization_config")
        return model

    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    gen = meas_mod.default_thinking_probe_generator(str(mxfp4_dir), device="cpu")
    samples = gen(["Hello"], 4)
    assert len(samples) == 1
    assert len(seen_qcfg) == 1
    assert isinstance(seen_qcfg[0], Mxfp4Config)
    assert seen_qcfg[0].dequantize is True


def test_unsupported_quantization_still_refused_fail_closed(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    for method_name, qcfg in (
        ("fp8", FP8),
        ("awq", {"quant_method": "awq"}),
        ("gptq", {"quant_method": "gptq"}),
        ("bitsandbytes", {"quant_method": "bitsandbytes", "load_in_4bit": True}),
    ):
        src = tmp_path / f"quant_{method_name}"
        shutil.copytree(tiny_model_and_tokenizer, src)
        cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
        cfg["quantization_config"] = qcfg
        (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        monkeypatch.setattr(
            provenance.AutoModelForCausalLM,
            "from_pretrained",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError(f"{method_name} should not load")),
        )
        with pytest.raises(ValueError, match="quantized checkpoint .*issue #965"):
            provenance.load_model_and_tokenizer(str(src), device="cpu")


# -- 5. shard_export guard & serve.py alignment -----------------------------------


def test_shard_export_refuses_mxfp4_with_whole_model_guidance(tmp_path):
    base = tmp_path / "mxfp4_base"
    base.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4).to(torch.bfloat16),
            "model.layers.0.mlp.experts.down_proj_blocks": torch.zeros(2, 4, 4, dtype=torch.uint8),
            "model.layers.0.mlp.experts.down_proj_scales": torch.zeros(2, 4, 1, dtype=torch.uint8),
        },
        base / "model.safetensors",
    )
    (base / "config.json").write_text(
        json.dumps({"model_type": "gpt_oss", "quantization_config": MXFP4}),
        encoding="utf-8",
    )
    info = export_by_shard(base, tmp_path / "out", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "gpt_oss")
    assert info["streamed"] is False
    assert info["auto_dequant_format"] == "mxfp4"
    assert "issue #1445" in info["reason"]
    assert "without `--streaming`" in info["reason"]
    assert not (tmp_path / "out" / "model.safetensors").exists()


def test_serve_allows_bf16_edited_artifact_and_refuses_raw_mxfp4_base(tiny_model_and_tokenizer, tmp_path):
    mxfp4_base = _make_mxfp4_tiny_checkpoint(tiny_model_and_tokenizer, tmp_path / "mxfp4_base")
    run_dir = tmp_path / "run_serve"
    art_dir = run_dir / "artifacts"

    # Build a pure BF16 edited artifact from the unquantized tiny model.
    model, tok = provenance.load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    model._ablator_dequantization = {
        "dequantized_on_load": True,
        "source_format": "mxfp4",
        "source_quant_method": "mxfp4",
        "target_dtype": "bfloat16",
        "method": "transformers_mxfp4_dequantize",
    }
    m = manifest_mod.init_manifest(run_dir, model=str(mxfp4_base), config="edit", seed=0)
    manifest_mod.update(
        m,
        provenance={
            "source": str(mxfp4_base),
            "revision": "local",
            "dtype": "torch.bfloat16",
            "auto_dequantized": dict(model._ablator_dequantization),
        },
    )
    artifacts_mod.save_and_verify(
        model,
        tok,
        art_dir,
        run_dir=run_dir,
        manifest=m,
        model=str(mxfp4_base),
        resolved_revision="local",
    )

    # Serving --side edited succeeds cleanly (pure BF16 edited weights, no quantization_config).
    edited_target = serve.resolve_side(run_dir, "edited")
    assert edited_target.side == "edited"
    assert edited_target.weights_dir == art_dir.resolve()

    # Serving --side base refuses launching raw MXFP4 weights as BF16 with clear #1445 guidance.
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        serve.resolve_side(run_dir, "base")

    # Hub-based MXFP4 run (even without cached Hub config on disk) is also refused on --side base.
    hub_run = tmp_path / "run_serve_hub"
    m_hub = manifest_mod.init_manifest(hub_run, model="openai/gpt-oss-20b", config="edit", seed=0)
    manifest_mod.update(
        m_hub,
        provenance={
            "source": "openai/gpt-oss-20b",
            "revision": "a" * 40,
            "dtype": "torch.bfloat16",
            "auto_dequantized": {
                "dequantized_on_load": True,
                "source_format": "mxfp4",
                "source_quant_method": "mxfp4",
                "target_dtype": "bfloat16",
            },
        },
    )
    manifest_mod.write(hub_run, m_hub, replace=True)
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        serve.resolve_side(hub_run, "base")

    # Direct _validate_unquantized_config_file on an MXFP4 config.json gives #1445 guidance.
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        serve._validate_unquantized_config_file(mxfp4_base / "config.json")
