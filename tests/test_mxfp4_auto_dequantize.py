"""Unit and real-transformers integration tests for MXFP4 auto-BF16 dequantization on load (issue #1445)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate.utils.offload import PrefixedDataset
from safetensors.torch import load_file, save_file
from transformers import GptOssConfig, GptOssForCausalLM, Mxfp4Config

from ablator import artifacts as artifacts_mod
from ablator import backend as backend_mod
from ablator import cli, manifest as manifest_mod, provenance, report as report_mod, reproduce as reproduce_mod, serve
from ablator.dequantize import (
    detect_auto_dequant_plan,
    ensure_single_gpu_resident,
    refuse_if_external_quantized_checkpoint,
    resolve_single_gpu_target,
    validate_auto_dequant_checkpoint_files,
    verify_dequantized_bf16_model,
    verify_loading_info_for_dequant,
)
from ablator.evaluate import capability as capability_mod
from ablator.shard_export import export_by_shard

MXFP4 = {"quant_method": "mxfp4"}
MXFP4_WITH_EXCLUDES = {
    "quant_method": "mxfp4",
    "modules_to_not_convert": ["model.layers.*.self_attn", "lm_head"],
}
FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}


def _build_real_tiny_gpt_oss_mxfp4_checkpoint(
    tiny_model_and_tokenizer: Path,
    dst: Path,
    *,
    blocks_byte: int = 0x22,
    scales_byte: int = 127,
) -> Path:
    """Create a real tiny `GptOssForCausalLM` checkpoint with MXFP4-packed expert blocks/scales (CPU-only, <1s).

    With `blocks_byte=0x22` (two E2M1 nibbles `0b0010` = 1.0) and `scales_byte=127` (exponent 2^(127-127) = 1.0),
    every dequantized element of `gate_up_proj` and `down_proj` equals `1.0` in BF16.
    """
    dst.mkdir(parents=True, exist_ok=True)
    # Copy tokenizer files from the test fixture so `load_tokenizer` succeeds offline.
    for p in tiny_model_and_tokenizer.iterdir():
        if p.is_file() and (
            "tokenizer" in p.name or p.name in ("special_tokens_map.json", "vocab.json", "merges.txt")
        ):
            shutil.copy2(p, dst / p.name)
    tok = provenance.load_tokenizer(str(tiny_model_and_tokenizer))
    vocab_size = max(64, len(tok))
    cfg = GptOssConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        num_local_experts=2,
        num_experts_per_tok=1,
        sliding_window=32,
        layer_types=["full_attention"],
    )
    torch.manual_seed(0)
    model = GptOssForCausalLM(cfg).to(torch.bfloat16)
    sd = dict(model.state_dict())
    sd.pop("model.layers.0.mlp.experts.gate_up_proj")
    sd.pop("model.layers.0.mlp.experts.down_proj")
    # gate_up_proj: (E=2, H=64, 2*I=128) -> blocks (2, 128, 64//32=2, 16), scales (2, 128, 2)
    sd["model.layers.0.mlp.experts.gate_up_proj_blocks"] = torch.full(
        (2, 128, 2, 16), blocks_byte, dtype=torch.uint8
    )
    sd["model.layers.0.mlp.experts.gate_up_proj_scales"] = torch.full(
        (2, 128, 2), scales_byte, dtype=torch.uint8
    )
    # down_proj: (E=2, I=64, H=64) -> blocks (2, 64, 64//32=2, 16), scales (2, 64, 2)
    sd["model.layers.0.mlp.experts.down_proj_blocks"] = torch.full(
        (2, 64, 2, 16), blocks_byte, dtype=torch.uint8
    )
    sd["model.layers.0.mlp.experts.down_proj_scales"] = torch.full(
        (2, 64, 2), scales_byte, dtype=torch.uint8
    )
    cfg.save_pretrained(dst)
    cfg_dict = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg_dict["quantization_config"] = MXFP4_WITH_EXCLUDES
    (dst / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    save_file(sd, dst / "model.safetensors", metadata={"format": "pt"})
    return dst


# -- 1. Detection & fail-closed boundaries ----------------------------------------


def test_detect_auto_dequant_plan_mxfp4_gpt_oss_only_and_fail_closed():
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

    nested = detect_auto_dequant_plan({"text_config": {"model_type": "gpt_oss", "quantization_config": MXFP4}})
    assert nested is not None
    assert nested.format == "mxfp4"
    assert nested.config_path == "text_config.quantization_config"

    # Non-gpt_oss architecture declaring mxfp4 MUST stay fail-closed (transformers Mxfp4HfQuantizer is gpt_oss-only).
    assert detect_auto_dequant_plan({"model_type": "llama", "quantization_config": MXFP4}) is None
    assert detect_auto_dequant_plan({"quantization_config": MXFP4}) is None

    # Mixed supported + unsupported quantization MUST stay fail-closed.
    assert detect_auto_dequant_plan({
        "text_config": {"model_type": "gpt_oss", "quantization_config": MXFP4},
        "vision_config": {"quantization_config": FP8},
    }) is None

    # Unsupported formats and unquantized configs return None.
    for cfg in (
        None,
        {"model_type": "llama"},
        {"model_type": "gpt_oss", "quantization_config": FP8},
        {"model_type": "gpt_oss", "quantization_config": {"quant_method": "awq"}},
        {"model_type": "gpt_oss", "quantization_config": {"quant_method": "gptq"}},
        {"model_type": "gpt_oss", "quantization_config": {"quant_method": "bitsandbytes"}},
    ):
        assert detect_auto_dequant_plan(cfg) is None


def test_validate_auto_dequant_checkpoint_files_strict_pairs_and_names(tmp_path):
    plan = detect_auto_dequant_plan({"model_type": "gpt_oss", "quantization_config": MXFP4})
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

    # M2: Non-expert *_blocks/_scales (e.g. q_proj.weight_blocks) MUST be refused fail-closed!
    bad_qproj_dir = tmp_path / "mxfp4_bad_qproj"
    bad_qproj_dir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight_blocks": torch.zeros(4, 2, dtype=torch.uint8),
            "model.layers.0.self_attn.q_proj.weight_scales": torch.zeros(4, 1, dtype=torch.uint8),
        },
        bad_qproj_dir / "model.safetensors",
    )
    assert "not a supported mxfp4 expert tensor" in (
        validate_auto_dequant_checkpoint_files(str(bad_qproj_dir), plan) or ""
    )

    # M2: Unpaired down_proj_blocks without down_proj_scales MUST be refused!
    unpaired_dir = tmp_path / "mxfp4_unpaired"
    unpaired_dir.mkdir()
    save_file(
        {"model.layers.0.mlp.experts.down_proj_blocks": torch.zeros(2, 4, 4, dtype=torch.uint8)},
        unpaired_dir / "model.safetensors",
    )
    assert "without its matching _scales" in (
        validate_auto_dequant_checkpoint_files(str(unpaired_dir), plan) or ""
    )

    # Mislabeled checkpoint containing FP8 weight_scale_inv or float8 weight must be refused.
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

    bad_fp8_dir = tmp_path / "mxfp4_bad_fp8"
    bad_fp8_dir.mkdir()
    save_file(
        {"model.layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn)},
        bad_fp8_dir / "model.safetensors",
    )
    assert "incompatible with mxfp4" in (validate_auto_dequant_checkpoint_files(str(bad_fp8_dir), plan) or "")


# -- 2. Post-load verification (including real PrefixedDataset & loading_info) ----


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


def test_verify_dequantized_bf16_model_and_prefixed_dataset_offload():
    plan = detect_auto_dequant_plan({"model_type": "gpt_oss", "quantization_config": MXFP4})
    m = _tiny_bf16_module()
    ver = verify_dequantized_bf16_model(m, expected_dtype=torch.bfloat16, plan=plan)
    assert ver["parameter_count"] == 1
    assert ver["non_expected_dtype_count"] == 0
    assert ver["is_quantized"] is False
    assert ver["hf_quantizer_present"] is False
    assert ver["config_quantization_removed"] is True

    # Real accelerate PrefixedDataset offload inspection (m1): verify both clean BF16 and corrupted FP32 offloaded
    # tensors are ACTUALLY read instead of silently failing with KeyError.
    m_off_ok = _tiny_bf16_module()
    m_off_ok.proj._hf_hook = SimpleNamespace(
        offload=True,
        weights_map=PrefixedDataset({"proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}, "proj."),
    )
    ver_off = verify_dequantized_bf16_model(m_off_ok, expected_dtype=torch.bfloat16, plan=plan)
    assert ver_off["offloaded_tensors_checked"] == 1

    m_off_bad = _tiny_bf16_module()
    m_off_bad.proj._hf_hook = SimpleNamespace(
        offload=True,
        weights_map=PrefixedDataset({"proj.weight": torch.zeros(4, 4, dtype=torch.float32)}, "proj."),
    )
    with pytest.raises(RuntimeError, match="offloaded dtype=torch.float32"):
        verify_dequantized_bf16_model(m_off_bad, expected_dtype=torch.bfloat16, plan=plan)

    # Disk-offloaded OffloadedWeightsLoader metadata inspection: reads index[key]['dtype'] without loading tensor!
    class _DiskDataset:
        state_dict: dict = {}
        index = {"proj.weight": {"dtype": "bfloat16", "shape": [4, 4]}}

        def keys(self):
            return list(self.index.keys())

        def __getitem__(self, key):
            raise AssertionError(f"disk weight {key} should not be read from disk when index dtype is present")

    m_disk = _tiny_bf16_module()
    m_disk.proj._hf_hook = SimpleNamespace(
        offload=True,
        weights_map=SimpleNamespace(dataset=_DiskDataset(), prefix="proj."),
    )
    assert verify_dequantized_bf16_model(m_disk, expected_dtype=torch.bfloat16, plan=plan)["offloaded_tensors_checked"] == 1

    # loading_info rejects missing/uninitialized weights and unconverted quantized unexpected keys (M2).
    with pytest.raises(ValueError, match="missing/uninitialized"):
        verify_loading_info_for_dequant(
            {"missing_keys": {"model.layers.0.self_attn.q_proj.weight"}, "unexpected_keys": set()},
            source="src",
            plan=plan,
        )
    with pytest.raises(ValueError, match="unconverted quantized tensor"):
        verify_loading_info_for_dequant(
            {"missing_keys": set(), "unexpected_keys": {"model.layers.0.self_attn.q_proj.weight_blocks"}},
            source="src",
            plan=plan,
        )

    # hf_quantizer / is_quantized / top-level config / non-BF16 / residual *_blocks all fail loudly.
    m_q = _tiny_bf16_module()
    m_q.hf_quantizer = object()
    with pytest.raises(RuntimeError, match="hf_quantizer is still attached"):
        verify_dequantized_bf16_model(m_q, expected_dtype=torch.bfloat16, plan=plan)

    m_isq = _tiny_bf16_module()
    m_isq.is_quantized = True
    with pytest.raises(RuntimeError, match="is_quantized is still True"):
        verify_dequantized_bf16_model(m_isq, expected_dtype=torch.bfloat16, plan=plan)

    m_cfg = _tiny_bf16_module()
    m_cfg.config = SimpleNamespace(
        model_type="gpt_oss",
        quantization_config=MXFP4,
        to_dict=lambda: {"model_type": "gpt_oss", "quantization_config": MXFP4},
    )
    with pytest.raises(RuntimeError, match="still declares quantization"):
        verify_dequantized_bf16_model(m_cfg, expected_dtype=torch.bfloat16, plan=plan)

    m_f32 = _tiny_bf16_module()
    m_f32.proj.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32), requires_grad=False)
    with pytest.raises(RuntimeError, match="non-torch.bfloat16"):
        verify_dequantized_bf16_model(m_f32, expected_dtype=torch.bfloat16, plan=plan)

    # Nested text_config.quantization_config (gpt_oss mxfp4) is cleared once runtime & weights are verified clean.
    nested_plan = detect_auto_dequant_plan({"text_config": {"model_type": "gpt_oss", "quantization_config": MXFP4}})

    class _NestedCfg:
        def __init__(self):
            self.text_config = SimpleNamespace(model_type="gpt_oss", quantization_config=MXFP4)

        def to_dict(self):
            tc = {"model_type": "gpt_oss"}
            if hasattr(self.text_config, "quantization_config"):
                tc["quantization_config"] = self.text_config.quantization_config
            return {"model_type": "vlm", "text_config": tc}

    m_nest = _tiny_bf16_module()
    m_nest.config = _NestedCfg()
    ver_nest = verify_dequantized_bf16_model(m_nest, expected_dtype=torch.bfloat16, plan=nested_plan)
    assert ver_nest["config_quantization_removed"] is True
    assert not hasattr(m_nest.config.text_config, "quantization_config")


# -- 3. Single-GPU residual CPU tensor transfer guard (M1 + m5) -------------------


def test_ensure_single_gpu_resident_handles_auto_without_hf_device_map_and_tied_weights():
    """Verifies M1 (`device='auto'` with NO `hf_device_map`), explicit `cuda:0`/`{'': 0}`, and m5 tied weights."""

    class _FakeTensor:
        def __init__(self, device_str: str):
            self.device = torch.device(device_str)

    class _FakeSplitModel:
        def __init__(self, *, hf_device_map=None):
            if hf_device_map is not None:
                self.hf_device_map = hf_device_map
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

    plan = detect_auto_dequant_plan({"model_type": "gpt_oss", "quantization_config": MXFP4})

    # M1: Real transformers single-device `device_map="auto"` sets NO `hf_device_map`; guard must STILL infer
    # `cuda:0` from resident parameters and move the stray CPU expert tensor!
    for req_dev in ("auto", "cuda:0", {"": 0}):
        model = _FakeSplitModel(hf_device_map=None)
        cache_clears: list[bool] = []
        assert resolve_single_gpu_target(model, requested_device=req_dev) == torch.device("cuda", 0)
        res = ensure_single_gpu_resident(
            model,
            requested_device=req_dev,
            dequant_plan=plan,
            empty_cache_fn=lambda: cache_clears.append(True),
        )
        assert res is not None and res["moved"] is True
        assert res["target_device"] == "cuda:0"
        assert res["stray_parameter_count"] == 1
        assert res["stray_parameters"] == ["model.layers.23.mlp.experts.gate_up_proj"]
        assert res["stray_buffers"] == ["model.rotary_emb.inv_freq"]
        assert model.moved_to == [torch.device("cuda", 0)]
        assert len(cache_clears) == 1

    # Already resident model does NOT call model.to(), still flushes cache for MXFP4.
    cache_clears_2: list[bool] = []
    res_resident = ensure_single_gpu_resident(
        model,
        requested_device="auto",
        dequant_plan=plan,
        empty_cache_fn=lambda: cache_clears_2.append(True),
    )
    assert res_resident is not None and res_resident["moved"] is False
    assert len(model.moved_to) == 1
    assert len(cache_clears_2) == 1

    # Multi-GPU (without hf_device_map), offloaded, CPU, and meta-param models are NEVER forced onto one GPU.
    multi_no_map = _FakeSplitModel(hf_device_map=None)
    multi_no_map._params["model.layers.1.self_attn.o_proj.weight"] = _FakeTensor("cuda:1")
    assert resolve_single_gpu_target(multi_no_map, requested_device="auto") is None

    offloaded = _FakeSplitModel(hf_device_map={"model.layers.0": 0, "model.layers.23": "cpu"})
    assert ensure_single_gpu_resident(offloaded, requested_device="auto", dequant_plan=plan) is None

    cpu_only = _FakeSplitModel(hf_device_map=None)
    cpu_only._params = {"w": _FakeTensor("cpu")}
    assert ensure_single_gpu_resident(cpu_only, requested_device="cpu", dequant_plan=plan) is None
    assert ensure_single_gpu_resident(cpu_only, requested_device="auto", dequant_plan=plan) is None

    meta_model = _FakeSplitModel(hf_device_map=None)
    meta_model._params["model.layers.23.mlp.experts.gate_up_proj"] = _FakeTensor("meta")
    assert ensure_single_gpu_resident(meta_model, requested_device="cuda:0", dequant_plan=plan) is None

    # m5: Pinned CPU param path moves non-pinned params in place, preserving tied weight identity (`embed is lm_head`)
    # while leaving intentionally CPU-pinned PLE parameters untouched.
    class _FakeMoveTensor:
        def __init__(self, device_str: str):
            self.device = torch.device(device_str)
            self.moves: list[torch.device] = []

        def to(self, dev):
            self.moves.append(dev)
            self.device = dev
            return self

    class _FakeParam:
        def __init__(self, device_str: str):
            self.data = _FakeMoveTensor(device_str)

        @property
        def device(self):
            return self.data.device

    class _FakePinnedTiedModel:
        def __init__(self):
            shared = _FakeParam("cpu")
            self.embed_param = shared
            self.lm_head_param = shared
            self.ple_param = _FakeParam("cpu")
            self.resident_param = _FakeParam("cuda:0")
            self._ablator_no_placement_params = {"params": ["ple.weight"]}
            self.embed_mod = SimpleNamespace(_parameters={"weight": shared}, _buffers={})
            self.lm_head_mod = SimpleNamespace(_parameters={"weight": shared}, _buffers={})
            self.ple_mod = SimpleNamespace(_parameters={"weight": self.ple_param}, _buffers={})
            self.body_mod = SimpleNamespace(_parameters={"weight": self.resident_param}, _buffers={})

        def modules(self):
            return [self, self.embed_mod, self.lm_head_mod, self.ple_mod, self.body_mod]

        def named_modules(self):
            return [
                ("embed", self.embed_mod),
                ("lm_head", self.lm_head_mod),
                ("ple", self.ple_mod),
                ("body", self.body_mod),
            ]

        def parameters(self):
            return iter([self.embed_param, self.ple_param, self.resident_param])

        def named_parameters(self):
            return iter([
                ("embed.weight", self.embed_param),
                ("lm_head.weight", self.lm_head_param),
                ("ple.weight", self.ple_param),
                ("body.weight", self.resident_param),
            ])

        def named_buffers(self):
            return iter([])

    tied = _FakePinnedTiedModel()
    assert tied.embed_mod._parameters["weight"] is tied.lm_head_mod._parameters["weight"]
    res_tied = ensure_single_gpu_resident(
        tied,
        requested_device="auto",
        dequant_plan=plan,
        empty_cache_fn=lambda: None,
    )
    assert res_tied is not None and res_tied["moved"] is True
    assert tied.embed_mod._parameters["weight"] is tied.lm_head_mod._parameters["weight"]
    assert tied.embed_param.device == torch.device("cuda", 0)
    # Shared parameter moved in place exactly ONCE (not duplicated across tied modules).
    assert tied.embed_param.data.moves == [torch.device("cuda", 0)]
    # Intentionally CPU-pinned PLE weight stayed on CPU!
    assert tied.ple_param.device == torch.device("cpu")
    assert tied.ple_param.data.moves == []

    # Verify stubborn failure raises cleanly.
    stubborn = _FakeSplitModel(hf_device_map=None)
    stubborn.to = lambda _dev: stubborn
    with pytest.raises(RuntimeError, match="residual non-cuda:0 tensors remained"):
        ensure_single_gpu_resident(
            stubborn,
            requested_device="cuda:0",
            dequant_plan=plan,
            empty_cache_fn=lambda: None,
        )


# -- 4. REAL transformers end-to-end MXFP4 load, save, reload, probe, report ------


def test_real_transformers_gpt_oss_mxfp4_end_to_end_load_save_reload_probe_and_report(
    tiny_model_and_tokenizer, tmp_path
):
    """m6: Exercises the REAL `transformers` `GptOssForCausalLM` + `Mxfp4Config(dequantize=True)` path on CPU."""
    from ablator.evaluate import measurability as meas_mod

    mxfp4_dir = _build_real_tiny_gpt_oss_mxfp4_checkpoint(tiny_model_and_tokenizer, tmp_path / "real_gpt_oss_mxfp4")

    # 1. Real load_model_and_tokenizer (zero monkeypatches!)
    model, tok = provenance.load_model_and_tokenizer(str(mxfp4_dir), device="cpu")
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert getattr(model, "is_quantized", False) is False
    assert getattr(model, "hf_quantizer", None) is None
    assert provenance.quantization_named_by(model.config) is None
    # Exact MXFP4 dequantize check: 0x22 (E2M1 1.0) * 2^(127-127) == 1.0 in BF16!
    assert torch.allclose(
        model.model.layers[0].mlp.experts.gate_up_proj,
        torch.ones_like(model.model.layers[0].mlp.experts.gate_up_proj),
    )
    assert torch.allclose(
        model.model.layers[0].mlp.experts.down_proj,
        torch.ones_like(model.model.layers[0].mlp.experts.down_proj),
    )
    # Forward pass runs cleanly on the dequantized BF16 model.
    with torch.no_grad():
        out = model(input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long))
    assert out.logits.dtype == torch.bfloat16 and out.logits.shape[:2] == (1, 3)

    deq = getattr(model, "_ablator_dequantization", None)
    assert isinstance(deq, dict)
    assert deq["dequantized_on_load"] is True
    assert deq["source_format"] == "mxfp4"
    assert deq["target_dtype"] == "bfloat16"
    assert deq["verified"]["non_expected_dtype_count"] == 0

    # 2. cmd_provenance records deterministic auto_dequantized into manifest.yaml.
    run_dir = tmp_path / "run_real_mxfp4"
    rc = cli.main(["provenance", "--model", str(mxfp4_dir), "--run-dir", str(run_dir), "--device", "cpu"])
    assert rc == 0
    m = manifest_mod.load(run_dir)
    assert m["provenance"]["auto_dequantized"]["source_format"] == "mxfp4"
    assert m["events"][-1]["details"]["auto_dequantized"]["source_format"] == "mxfp4"
    assert "auto_dequant_device_transfer" in reproduce_mod.NOT_COMPARED

    # 3. save_and_verify produces a pure BF16 artifact (no quantization_config, no *_blocks/_scales),
    #    reloads identically via load_artifact_model, and renders auto-dequant info in REPORT.md (m3, m9).
    art_dir = run_dir / "artifacts"
    info = artifacts_mod.save_and_verify(model, tok, art_dir, run_dir=run_dir, manifest=m)
    assert info["ok"] is True
    saved_cfg = json.loads((art_dir / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in saved_cfg
    reloaded, _ = provenance.load_artifact_model(art_dir, device="cpu")
    assert all(p.dtype == torch.bfloat16 for p in reloaded.parameters())
    assert torch.equal(
        reloaded.model.layers[0].mlp.experts.gate_up_proj,
        model.model.layers[0].mlp.experts.gate_up_proj,
    )

    card = report_mod.render_model_card(run_dir)
    assert "auto-dequantized on load: `mxfp4` -> `bfloat16`" in card

    # 4. load_artifact_model refuses raw MXFP4 source (edited artifacts must always be pure BF16).
    with pytest.raises(ValueError, match="quantized checkpoint .*issue #965"):
        provenance.load_artifact_model(mxfp4_dir, device="cpu")

    # 5. measurability default_thinking_probe_generator also runs cleanly end-to-end on real MXFP4!
    gen = meas_mod.default_thinking_probe_generator(str(mxfp4_dir), device="cpu")
    samples = gen(["Hello"], 4)
    assert len(samples) == 1

    # 6. M2 regression: replacing q_proj.weight with q_proj.weight_blocks/_scales is refused fail-closed!
    tampered = tmp_path / "tampered_mxfp4"
    shutil.copytree(mxfp4_dir, tampered)
    ts = load_file(tampered / "model.safetensors")
    ts.pop("model.layers.0.self_attn.q_proj.weight")
    ts["model.layers.0.self_attn.q_proj.weight_blocks"] = torch.zeros(64, 2, 16, dtype=torch.uint8)
    ts["model.layers.0.self_attn.q_proj.weight_scales"] = torch.zeros(64, 2, dtype=torch.uint8)
    save_file(ts, tampered / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="quantized checkpoint .*issue #965"):
        provenance.load_model_and_tokenizer(str(tampered), device="cpu")


def test_measurability_probe_revalidates_cold_hub_download(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    """Codex R1 P1: post-load file revalidation runs when a Hub MXFP4 snapshot becomes cached after download."""
    from ablator.evaluate import measurability as meas_mod

    mxfp4_dir = _build_real_tiny_gpt_oss_mxfp4_checkpoint(tiny_model_and_tokenizer, tmp_path / "hub_mxfp4_cache")
    # Corrupt the cached snapshot with an incompatible FP8 weight_scale_inv.
    ts = load_file(mxfp4_dir / "model.safetensors")
    ts["model.layers.0.self_attn.o_proj.weight_scale_inv"] = torch.ones(1, 1, dtype=torch.float32)
    save_file(ts, mxfp4_dir / "model.safetensors", metadata={"format": "pt"})

    # Simulate cold Hub load: checkpoint_dir returns None BEFORE from_pretrained, then returns mxfp4_dir AFTER.
    calls = {"n": 0}

    def fake_checkpoint_dir(_source, _rev=None):
        calls["n"] += 1
        return None if calls["n"] == 1 else mxfp4_dir

    real_fp = provenance.AutoModelForCausalLM.from_pretrained
    real_cfg = json.loads((mxfp4_dir / "config.json").read_text(encoding="utf-8"))
    tok = provenance.load_tokenizer(str(mxfp4_dir))

    monkeypatch.setattr(provenance, "checkpoint_dir", fake_checkpoint_dir)
    monkeypatch.setattr(provenance, "load_tokenizer", lambda *a, **k: tok)
    monkeypatch.setattr(
        provenance,
        "_auto_model_loader_and_config_for_path",
        lambda *a, **k: (provenance.AutoModelForCausalLM, "AutoModelForCausalLM", real_cfg),
    )

    def fake_from_pretrained(_src, *args, **kwargs):
        kwargs.pop("torch_dtype", None)
        kwargs["dtype"] = torch.bfloat16
        # Load the clean GptOss weights (removing the bogus key) to prove post-load file check catches it.
        clean_dir = tmp_path / "clean_hub_src"
        if not clean_dir.exists():
            _build_real_tiny_gpt_oss_mxfp4_checkpoint(tiny_model_and_tokenizer, clean_dir)
        return real_fp(str(clean_dir), *args, **kwargs)

    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    gen = meas_mod.default_thinking_probe_generator("openai/fake-mxfp4-cold-hub", device="cpu")
    with pytest.raises(ValueError, match="incompatible with mxfp4"):
        gen(["Hello"], 4)


def test_unsupported_quantization_still_refused_fail_closed(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    for method_name, qcfg in (
        ("fp8", FP8),
        ("awq", {"quant_method": "awq"}),
        ("gptq", {"quant_method": "gptq"}),
        ("bitsandbytes", {"quant_method": "bitsandbytes", "load_in_4bit": True}),
        ("llama_mxfp4", MXFP4),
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


# -- 5. shard_export guard, external engine guards (M3), serve.py, m3 -------------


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


def test_external_vllm_and_lm_eval_guards_refuse_raw_mxfp4_and_allow_pure_bf16(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    """M3: vLLM & lm-eval entrypoints refuse raw MXFP4 checkpoints while accepting pure BF16 artifacts."""
    mxfp4_base = _build_real_tiny_gpt_oss_mxfp4_checkpoint(tiny_model_and_tokenizer, tmp_path / "ext_mxfp4")

    with pytest.raises(ValueError, match="MXFP4.*1445"):
        backend_mod.vllm_serve_args({}, str(mxfp4_base))
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        backend_mod.model_args_for({}, str(mxfp4_base))
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        backend_mod.build_vllm_engine({}, str(mxfp4_base))

    monkeypatch.setattr(capability_mod, "_lm_eval_version", lambda: "0.4.13")
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        capability_mod.run_lm_eval(str(mxfp4_base), tmp_path / "lm_out", tasks=["gsm8k"])

    # Pure BF16 checkpoint passes all external guards cleanly.
    refuse_if_external_quantized_checkpoint(tiny_model_and_tokenizer, context="test")
    assert str(tiny_model_and_tokenizer) in backend_mod.model_args_for({}, str(tiny_model_and_tokenizer))

    # Codex R2 P1 / Claude R2 Minor 1: uncached Hub MXFP4 model (empty cache) is ALSO caught by fetching config.json!
    remote_cfg_file = tmp_path / "remote_mxfp4_config.json"
    remote_cfg_file.write_text(
        json.dumps({"model_type": "gpt_oss", "quantization_config": MXFP4}),
        encoding="utf-8",
    )
    import huggingface_hub

    monkeypatch.setattr(provenance, "checkpoint_dir", lambda *a, **k: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    def fake_hf_hub_download(repo_id, filename, revision=None, local_files_only=False):
        assert filename == "config.json"
        if local_files_only:
            raise FileNotFoundError("not cached")
        return str(remote_cfg_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        refuse_if_external_quantized_checkpoint("openai/gpt-oss-20b-uncached", context="lm-eval (hf)")

    # Codex R3 P1: partially cached Hub snapshot (dir exists with tokenizer only, NO config.json) STILL falls back
    # to downloading config.json and catches MXFP4!
    partial_snap = tmp_path / "partial_hub_snapshot"
    partial_snap.mkdir()
    (partial_snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(provenance, "checkpoint_dir", lambda *a, **k: partial_snap)
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        refuse_if_external_quantized_checkpoint("openai/gpt-oss-20b-partial", context="lm-eval (hf)")

    # Offline provenance fallback catches MXFP4 even with empty cache and HF_HUB_OFFLINE=1 (only when source matches).
    monkeypatch.setattr(provenance, "checkpoint_dir", lambda *a, **k: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ValueError, match="MXFP4.*1445"):
        refuse_if_external_quantized_checkpoint(
            "openai/gpt-oss-20b-offline",
            context="lm-eval (hf)",
            provenance={
                "source": "openai/gpt-oss-20b-offline",
                "auto_dequantized": {"dequantized_on_load": True, "source_format": "mxfp4"},
            },
        )
    # Codex R3 P2 / Claude R3 Minor 1: provenance belonging to a DIFFERENT model must NOT falsely refuse a BF16 model!
    refuse_if_external_quantized_checkpoint(
        tiny_model_and_tokenizer,
        context="ablator capability (hf)",
        provenance={
            "source": "openai/gpt-oss-20b-offline",
            "auto_dequantized": {"dequantized_on_load": True, "source_format": "mxfp4"},
        },
    )

    # End-to-end cmd_capability check: own artifacts + MXFP4 provenance refuses with status="refused" event,
    # while external --edited-path + unrelated pure-BF16 --model is NOT blocked by run provenance.
    cap_run = tmp_path / "run_cap_guard"
    cap_art = cap_run / "artifacts"
    shutil.copytree(tiny_model_and_tokenizer, cap_art)
    m_cap = manifest_mod.init_manifest(cap_run, model="openai/gpt-oss-20b-offline", config="edit", seed=0)
    manifest_mod.update(
        m_cap,
        provenance={
            "source": "openai/gpt-oss-20b-offline",
            "revision": "b" * 40,
            "dtype": "torch.bfloat16",
            "auto_dequantized": {"dequantized_on_load": True, "source_format": "mxfp4"},
        },
    )
    manifest_mod.append_event(
        cap_run,
        m_cap,
        "save",
        status="ok",
        path=str(cap_art),
        model="openai/gpt-oss-20b-offline",
        resolved_revision="b" * 40,
    )
    rc_refused = cli.main([
        "capability",
        "--model", "openai/gpt-oss-20b-offline",
        "--run-dir", str(cap_run),
        "--tasks", "gsm8k",
        "--backend", "hf",
    ])
    assert rc_refused == 1
    cap_events = [e for e in manifest_mod.load(cap_run)["events"] if e.get("event") == "capability"]
    assert cap_events and cap_events[-1]["status"] == "refused"
    assert "MXFP4" in cap_events[-1]["details"]["reason"]
    assert cap_events[-1]["details"]["resolved_revision"] == "b" * 40

    # External --edited-path + pure-BF16 --model passes the guard and reaches run_lm_eval.
    ext_edited = tmp_path / "external_bf16_edited"
    shutil.copytree(tiny_model_and_tokenizer, ext_edited)
    reached_lm_eval: list[str] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        reached_lm_eval.append(str(model_path))
        return {
            "lm_eval_version": "0.4.13",
            "tasks": ["gsm8k"],
            "scores": {"gsm8k": {"exact_match,strict-match": 0.5}},
        }

    monkeypatch.setattr(capability_mod, "run_lm_eval", fake_run_lm_eval)
    rc_ext = cli.main([
        "capability",
        "--model", str(tiny_model_and_tokenizer),
        "--edited-path", str(ext_edited),
        "--run-dir", str(cap_run),
        "--tasks", "gsm8k",
        "--backend", "hf",
    ])
    assert rc_ext == 0
    assert len(reached_lm_eval) == 2


def test_serve_allows_bf16_edited_artifact_and_refuses_raw_mxfp4_base(tiny_model_and_tokenizer, tmp_path):
    mxfp4_base = _build_real_tiny_gpt_oss_mxfp4_checkpoint(tiny_model_and_tokenizer, tmp_path / "mxfp4_base")
    run_dir = tmp_path / "run_serve"
    art_dir = run_dir / "artifacts"

    model, tok = provenance.load_model_and_tokenizer(str(mxfp4_base), device="cpu")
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


def test_save_and_verify_refuses_residual_blocks_tensor_in_staged_artifact(
    tiny_model_and_tokenizer, tmp_path, monkeypatch
):
    """m3: save_and_verify verifies staged safetensors headers, not only config.json."""
    model, tok = provenance.load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    model._ablator_dequantization = {
        "dequantized_on_load": True,
        "source_format": "mxfp4",
        "source_quant_method": "mxfp4",
        "target_dtype": "bfloat16",
    }
    real_save = artifacts_mod._save_pretrained_safe

    def fake_save_with_stray_blocks(model_obj, staging):
        meta = real_save(model_obj, staging)
        ts = load_file(staging / "model.safetensors")
        ts["model.layers.0.mlp.experts.down_proj_blocks"] = torch.zeros(2, 4, 4, dtype=torch.bfloat16)
        save_file(ts, staging / "model.safetensors", metadata={"format": "pt"})
        return meta

    monkeypatch.setattr(artifacts_mod, "_save_pretrained_safe", fake_save_with_stray_blocks)
    with pytest.raises(RuntimeError, match="residual tensor.*down_proj_blocks.*1445"):
        artifacts_mod.save_and_verify(model, tok, tmp_path / "bad_art")
