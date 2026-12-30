"""Tests for NVFP4 checkpoint load-time auto BF16 dequantization (issue #1444)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file


_E2M1_VALS = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _quantize_to_nvfp4(
    weight: torch.Tensor,
    *,
    scheme: str = "modelopt",
    global_scale_dtype: torch.dtype = torch.float32,
    global_scale_shape: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference NVFP4 quantizer (group_size=16, E2M1 nibbles, FP8 E4M3 block scales).

    Returns `(packed_u8, weight_scale_fp8, global_scale_tensor, expected_bf16)`.
    """
    assert weight.ndim >= 2 and weight.shape[-1] % 16 == 0
    w_f32 = weight.detach().to(torch.float32)
    leading = w_f32.shape[:-1]
    cols = w_f32.shape[-1]
    blocks = w_f32.reshape(-1, cols // 16, 16)

    amax = float(w_f32.abs().max().item())
    if amax == 0.0:
        amax = 1.0
    # ModelOpt stores decode multiplier `s_global = amax / (6 * 448)`;
    # compressed-tensors stores encode scale `global_scale = (6 * 448) / amax`.
    decode_global = amax / (6.0 * 448.0)
    encode_global = (6.0 * 448.0) / amax

    if scheme == "modelopt":
        raw_g = torch.tensor(decode_global, dtype=global_scale_dtype)
    elif scheme == "compressed_tensors":
        raw_g = torch.tensor(encode_global, dtype=global_scale_dtype)
    else:
        raise ValueError(scheme)
    g_tensor = raw_g.reshape(global_scale_shape) if global_scale_shape else raw_g.reshape(())
    effective_decode_g = (1.0 / g_tensor.to(torch.float32)) if scheme == "compressed_tensors" else g_tensor.to(torch.float32)

    block_amax = blocks.abs().amax(dim=-1)
    # Choose block scale so scaled values fit cleanly inside [-6, 6] and round to FP8 E4M3.
    raw_block_scale = torch.clamp(block_amax / (6.0 * effective_decode_g.reshape(())), min=1.0 / 512.0, max=448.0)
    weight_scale = raw_block_scale.to(torch.float8_e4m3fn)
    eff_scale = (weight_scale.to(torch.float32) * effective_decode_g.reshape(())).unsqueeze(-1)

    normalized = blocks / eff_scale
    # Nearest E2M1 code (0..15)
    diffs = (normalized.unsqueeze(-1) - _E2M1_VALS.view(1, 1, 1, 16)).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8)  # (N_rows, num_blocks, 16)
    flat_codes = codes.reshape(-1, cols)
    lo = flat_codes[:, 0::2] & 0x0F
    hi = (flat_codes[:, 1::2] & 0x0F) << 4
    packed = (lo | hi).reshape(*leading, cols // 2).contiguous()

    scale_shaped = weight_scale.reshape(*leading, cols // 16).contiguous()
    # Reference exact BF16 reconstruction from the stored quantized tensors.
    rec_unpacked = _E2M1_VALS[codes.to(torch.int64)]
    expected_bf16 = (rec_unpacked * eff_scale).reshape(*leading, cols).to(torch.bfloat16)
    return packed, scale_shaped, g_tensor, expected_bf16


def _save_tiny_tokenizer(dst: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    tok_model = Tokenizer(BPE(unk_token="<unk>"))
    tok_model.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=64, special_tokens=["<unk>", "<s>", "</s>"])
    tok_model.train_from_iterator(["hello world test prompt answer yes no"] * 10, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok_model,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    fast.save_pretrained(dst)


def _build_nvfp4_llama_checkpoint(
    dst: Path,
    *,
    scheme: str = "modelopt",
    hf_quant_only: bool = False,
    sharded: bool = False,
    include_weight_shape: bool = False,
    seed: int = 123,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Create a real tiny LlamaForCausalLM NVFP4 checkpoint on disk + exact expected BF16 reference state dict."""
    from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM

    dst.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    ref_model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    raw_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items() if k != "lm_head.weight"}

    ckpt_tensors: dict[str, torch.Tensor] = {}
    expected_bf16: dict[str, torch.Tensor] = {}

    for idx, (key, tensor) in enumerate(sorted(raw_sd.items())):
        is_quant_linear = key.endswith(".weight") and any(
            seg in key for seg in (".self_attn.", ".mlp.")
        )
        if not is_quant_linear:
            ckpt_tensors[key] = tensor.to(torch.bfloat16)
            expected_bf16[key] = tensor.to(torch.bfloat16)
            continue

        prefix = key[: -len(".weight")]
        # Mix F32 [] and BF16 [1] for ModelOpt just like real nvidia/Llama-3.3-70B-Instruct-FP4.
        gs_dtype = torch.bfloat16 if (scheme == "modelopt" and idx % 2 == 1) else torch.float32
        gs_shape = (1,) if (scheme == "compressed_tensors" or gs_dtype == torch.bfloat16) else ()
        packed, wscale, gscale, ref_bf16 = _quantize_to_nvfp4(
            tensor,
            scheme=scheme,
            global_scale_dtype=gs_dtype,
            global_scale_shape=gs_shape,
        )
        expected_bf16[key] = ref_bf16
        if scheme == "modelopt":
            ckpt_tensors[f"{prefix}.weight"] = packed
            ckpt_tensors[f"{prefix}.weight_scale"] = wscale
            ckpt_tensors[f"{prefix}.weight_scale_2"] = gscale
            ckpt_tensors[f"{prefix}.input_scale"] = torch.tensor(0.125, dtype=torch.float32)
            if prefix.endswith(".k_proj"):
                ckpt_tensors[f"{prefix}.k_scale"] = torch.tensor(0.5, dtype=torch.bfloat16)
            if prefix.endswith(".v_proj"):
                ckpt_tensors[f"{prefix}.v_scale"] = torch.tensor(0.5, dtype=torch.bfloat16)
        else:
            ckpt_tensors[f"{prefix}.weight_packed"] = packed
            ckpt_tensors[f"{prefix}.weight_scale"] = wscale
            ckpt_tensors[f"{prefix}.weight_global_scale"] = gscale
            ckpt_tensors[f"{prefix}.input_global_scale"] = torch.tensor(256.0, dtype=torch.float32)
            if include_weight_shape:
                ckpt_tensors[f"{prefix}.weight_shape"] = torch.tensor(list(tensor.shape), dtype=torch.int64)

    cfg_dict = cfg.to_dict()
    if scheme == "modelopt":
        hf_qcfg = {
            "producer": {"name": "modelopt", "version": "0.34.1"},
            "quantization": {
                "quant_algo": "NVFP4",
                "kv_cache_quant_algo": "FP8",
                "group_size": 16,
                "exclude_modules": ["lm_head"],
            },
        }
        (dst / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, indent=2), encoding="utf-8")
        if not hf_quant_only:
            cfg_dict["quantization_config"] = {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "config_groups": {
                    "group_0": {
                        "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                        "targets": ["Linear"],
                    }
                },
                "ignore": ["lm_head"],
                "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
                "producer": {"name": "modelopt", "version": "0.34.1"},
            }
    else:
        cfg_dict["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "weights": {
                        "actorder": None,
                        "dynamic": False,
                        "group_size": 16,
                        "num_bits": 4,
                        "strategy": "tensor_group",
                        "symmetric": True,
                        "type": "float",
                    },
                    "targets": ["Linear"],
                }
            },
            "ignore": ["lm_head"],
            "sparsity_config": {},
            "transform_config": {},
            "version": "0.11.1",
        }
    (dst / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    GenerationConfig(bos_token_id=1, eos_token_id=2).save_pretrained(dst)
    _save_tiny_tokenizer(dst)

    if sharded:
        # Deliberately place some scales on a different shard than their weights to verify cross-shard loading.
        shard1: dict[str, torch.Tensor] = {}
        shard2: dict[str, torch.Tensor] = {}
        weight_map: dict[str, str] = {}
        for i, (k, v) in enumerate(sorted(ckpt_tensors.items())):
            if i % 2 == 0:
                shard1[k] = v
                weight_map[k] = "model-00001-of-00002.safetensors"
            else:
                shard2[k] = v
                weight_map[k] = "model-00002-of-00002.safetensors"
        save_file(shard1, dst / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
        save_file(shard2, dst / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
        (dst / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )
    else:
        save_file(ckpt_tensors, dst / "model.safetensors", metadata={"format": "pt"})

    return dst, expected_bf16


def test_nvfp4_e2m1_lut_and_nibble_order():
    """Verify exact OCP FP4 E2M1 code table and low/high nibble ordering for both ModelOpt and compressed-tensors."""
    from ablator.dequantize import dequantize_nvfp4_tensor

    # Pack all 16 E2M1 codes (0..15) into 8 bytes (low nibble = even col, high nibble = odd col).
    codes = torch.arange(16, dtype=torch.uint8)
    packed = ((codes[0::2] & 0x0F) | ((codes[1::2] & 0x0F) << 4)).reshape(1, 8)
    wscale = torch.tensor([[2.0]], dtype=torch.float8_e4m3fn)

    # ModelOpt decode multiplier
    g_modelopt = torch.tensor(0.25, dtype=torch.float32)
    out_mo = dequantize_nvfp4_tensor(packed, wscale, g_modelopt, global_scale_is_reciprocal=False)
    expected = (_E2M1_VALS * 2.0 * 0.25).reshape(1, 16).to(torch.bfloat16)
    assert out_mo.dtype == torch.bfloat16
    assert torch.equal(out_mo, expected)

    # compressed-tensors encode scale (reciprocal: 1 / 4.0 == 0.25)
    g_ct = torch.tensor([4.0], dtype=torch.float32)
    out_ct = dequantize_nvfp4_tensor(packed, wscale, g_ct, global_scale_is_reciprocal=True)
    assert torch.equal(out_ct, expected)


def test_nvfp4_dequantize_accuracy_chunked_3d_and_validation():
    """Verify chunked streaming parity, 3D expert support, numerical fidelity, and fail-closed validation."""
    from ablator.dequantize import dequantize_nvfp4_tensor

    torch.manual_seed(7)
    w2d = torch.randn(48, 64, dtype=torch.float32) * 0.2
    for scheme, gs_dt, gs_sh in (
        ("modelopt", torch.float32, ()),
        ("modelopt", torch.bfloat16, (1,)),
        ("compressed_tensors", torch.float32, (1,)),
    ):
        packed, wscale, gscale, ref_bf16 = _quantize_to_nvfp4(
            w2d, scheme=scheme, global_scale_dtype=gs_dt, global_scale_shape=gs_sh
        )
        full = dequantize_nvfp4_tensor(
            packed, wscale, gscale, global_scale_is_reciprocal=(scheme == "compressed_tensors")
        )
        chunked = dequantize_nvfp4_tensor(
            packed,
            wscale,
            gscale,
            global_scale_is_reciprocal=(scheme == "compressed_tensors"),
            chunk_elements=128,  # forces multiple row chunks
        )
        assert torch.equal(full, ref_bf16)
        assert torch.equal(chunked, ref_bf16)
        rel_err = (full.float() - w2d).norm() / w2d.norm()
        assert float(rel_err) < 0.15

    # 3D fused expert weight with per-expert global scale
    w3d = torch.randn(4, 16, 32, dtype=torch.float32) * 0.1
    packed_list, scale_list, g_list, ref_list = [], [], [], []
    for e in range(4):
        p, s, g, r = _quantize_to_nvfp4(w3d[e], scheme="modelopt")
        packed_list.append(p)
        scale_list.append(s)
        g_list.append(g)
        ref_list.append(r)
    out_3d = dequantize_nvfp4_tensor(
        torch.stack(packed_list),
        torch.stack(scale_list),
        torch.stack(g_list),
        chunk_elements=64,
    )
    assert out_3d.shape == (4, 16, 32)
    assert torch.equal(out_3d, torch.stack(ref_list))

    # Fail-closed invalid inputs (including 0 / negative global scale for BOTH schemes & negative FP8 block scale)
    p0, s0, g0, _ = _quantize_to_nvfp4(w2d[:4, :32], scheme="compressed_tensors")
    with pytest.raises(ValueError, match="strictly positive"):
        dequantize_nvfp4_tensor(p0, s0, torch.tensor([0.0]), global_scale_is_reciprocal=True)
    with pytest.raises(ValueError, match="strictly positive"):
        dequantize_nvfp4_tensor(p0, s0, torch.tensor(0.0), global_scale_is_reciprocal=False)
    with pytest.raises(ValueError, match="strictly positive"):
        dequantize_nvfp4_tensor(p0, s0, torch.tensor(-0.01), global_scale_is_reciprocal=False)
    with pytest.raises(ValueError, match="strictly positive"):
        dequantize_nvfp4_tensor(p0, s0, torch.tensor([-4.0]), global_scale_is_reciprocal=True)
    neg_s0 = s0.clone()
    neg_s0[0, 0] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="non-negative"):
        dequantize_nvfp4_tensor(p0, neg_s0, torch.tensor(0.1), global_scale_is_reciprocal=False)
    # Zero block scale on an all-zero block is valid (>= 0).
    zero_s0 = torch.zeros_like(s0)
    out_zero = dequantize_nvfp4_tensor(p0, zero_s0, torch.tensor(0.1), global_scale_is_reciprocal=False)
    assert torch.equal(out_zero, torch.zeros((4, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="non-finite"):
        dequantize_nvfp4_tensor(p0, s0, torch.tensor([float("nan")]))
    with pytest.raises(ValueError, match="group_size=16"):
        dequantize_nvfp4_tensor(p0, s0, g0, group_size=32)
    with pytest.raises(ValueError, match="uint8"):
        dequantize_nvfp4_tensor(p0.to(torch.int8), s0, g0)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        dequantize_nvfp4_tensor(p0, s0.to(torch.float32), g0)
    with pytest.raises(ValueError, match="incompatible"):
        dequantize_nvfp4_tensor(p0, s0[:, :1], g0)


def test_detect_auto_dequant_plan_nvfp4_variants_and_fail_closed():
    """Verify NVFP4 detection across config.json, nested text_config, hf_quant_config.json, and compressed-tensors."""
    from ablator.dequantize import detect_auto_dequant_plan

    # 1. ModelOpt config.json
    p1 = detect_auto_dequant_plan({
        "model_type": "qwen3_moe",
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "ignore": ["lm_head"],
            "producer": {"name": "modelopt", "version": "0.34.1"},
        },
    })
    assert p1 is not None
    assert p1.format == "nvfp4"
    assert p1.scheme == "modelopt"
    assert p1.quant_algo == "NVFP4"
    assert p1.group_size == 16
    assert p1.requires_custom_loader is True
    assert p1.modules_to_not_convert == ("lm_head",)

    # 2. Nested text_config.quantization_config
    p2 = detect_auto_dequant_plan({
        "model_type": "vlm_wrapper",
        "text_config": {
            "model_type": "llama",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        },
    })
    assert p2 is not None and p2.format == "nvfp4" and p2.config_path == "text_config.quantization_config"

    # 3. hf_quant_config.json-only (standard producer/quantization AND quant_method/quant_config variants)
    p3 = detect_auto_dequant_plan(
        {"model_type": "llama"},
        hf_quant_config={
            "producer": {"name": "modelopt", "version": "0.23.0"},
            "quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8", "group_size": 16, "exclude_modules": ["lm_head"]},
        },
    )
    assert p3 is not None and p3.format == "nvfp4" and p3.hf_quant_config_present is True
    assert p3.extra_meta.get("source_kv_cache_quant_algo") == "FP8"

    p4 = detect_auto_dequant_plan(
        {"model_type": "llama"},
        hf_quant_config={
            "quant_method": "modelopt",
            "quant_config": {"quant_algo": "NVFP4", "group_size": 16},
        },
    )
    assert p4 is not None and p4.format == "nvfp4" and p4.hf_quant_config_present is True

    # 4. compressed-tensors nvfp4-pack-quantized
    p5 = detect_auto_dequant_plan({
        "model_type": "qwen3",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "weights": {"type": "float", "num_bits": 4, "group_size": 16, "strategy": "tensor_group", "symmetric": True, "dynamic": False},
                }
            },
            "ignore": ["lm_head"],
            "sparsity_config": {},
            "transform_config": {},
        },
    })
    assert p5 is not None and p5.format == "nvfp4" and p5.scheme == "compressed_tensors"
    assert p5.quant_algo == "nvfp4-pack-quantized"

    # 5. Fail-closed refusals (#965 preserved)
    bad_cases = [
        # ModelOpt non-NVFP4 algos
        ({"model_type": "llama"}, {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}}),
        ({"model_type": "llama"}, {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "MIXED_PRECISION"}}),
        ({"model_type": "llama"}, {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4_SVDQUANT"}}),
        ({"model_type": "llama"}, {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 32}}),
        # Contradictory config.json vs hf_quant_config.json
        (
            {"model_type": "gpt_oss", "quantization_config": {"quant_method": "mxfp4"}},
            {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}},
        ),
        (
            {"model_type": "llama", "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}},
            {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}},
        ),
        # compressed-tensors mixed groups / INT4 / transforms / sparsity
        (
            {
                "model_type": "qwen3",
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "nvfp4-pack-quantized",
                    "config_groups": {
                        "g0": {"format": "nvfp4-pack-quantized", "weights": {"type": "float", "num_bits": 4, "group_size": 16}},
                        "g1": {"format": "float-quantized", "weights": {"type": "float", "num_bits": 8}},
                    },
                },
            },
            None,
        ),
        (
            {
                "model_type": "qwen3",
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "nvfp4-pack-quantized",
                    "config_groups": {
                        "g0": {"format": "nvfp4-pack-quantized", "weights": {"type": "float", "num_bits": 4, "group_size": 16}},
                    },
                    "transform_config": {"config_groups": {"hadamard": {}}},
                },
            },
            None,
        ),
        # Legacy unsupported quant methods
        ({"model_type": "llama", "quantization_config": {"quant_method": "fp8"}}, None),
        ({"model_type": "llama", "quantization_config": {"quant_method": "awq"}}, None),
        ({"model_type": "llama", "quantization_config": {"quant_method": "gptq"}}, None),
        ({"model_type": "llama", "quantization_config": {"quant_method": "bitsandbytes"}}, None),
    ]
    for cfg, hfq in bad_cases:
        assert detect_auto_dequant_plan(cfg, hf_quant_config=hfq) is None, f"should refuse: {cfg!r}, {hfq!r}"


def test_nvfp4_modelopt_hf_quant_config_only_e2e_sharded_save_reload_and_verify(tmp_path):
    """Real sharded ModelOpt NVFP4 (hf_quant_config.json-only) E2E: load -> parity -> save -> reload -> verify."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from ablator import artifacts, manifest as manifest_mod, provenance
    from ablator.dequantize import HF_QUANT_CONFIG_FILENAME

    ckpt, expected_bf16 = _build_nvfp4_llama_checkpoint(
        tmp_path / "nvfp4-modelopt-sharded",
        scheme="modelopt",
        hf_quant_only=True,
        sharded=True,
    )
    # Confirm config.json has NO quantization_config and hf_quant_config.json exists.
    assert "quantization_config" not in json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    assert (ckpt / HF_QUANT_CONFIG_FILENAME).is_file()

    model, tokenizer = provenance.load_model_and_tokenizer(str(ckpt), device="cpu")
    assert getattr(model, "hf_quantizer", None) is None
    assert not bool(getattr(model, "is_quantized", False))
    assert getattr(model, "quantization_method", None) is None
    assert provenance.quantization_named_by(model.config) is None
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    # Every dequantized weight matches the reference BF16 tensor bit-for-bit.
    loaded_sd = model.state_dict()
    for key, ref_t in expected_bf16.items():
        assert key in loaded_sd
        assert loaded_sd[key].dtype == torch.bfloat16
        assert torch.equal(loaded_sd[key], ref_t), f"weight mismatch on {key}"

    # Build reference BF16 model and verify identical logits.
    ref_cfg = LlamaConfig(**json.loads((ckpt / "config.json").read_text(encoding="utf-8")))
    ref_model = LlamaForCausalLM(ref_cfg).to(torch.bfloat16)
    ref_model.load_state_dict(expected_bf16, strict=False)
    ref_model.tie_weights()
    ref_model.eval()
    inp = torch.tensor([[1, 5, 9, 12]])
    with torch.no_grad():
        assert torch.equal(model(inp).logits, ref_model(inp).logits)

    dq = getattr(model, "_ablator_dequantization", None)
    assert isinstance(dq, dict)
    assert dq["dequantized_on_load"] is True
    assert dq["source_format"] == "nvfp4"
    assert dq["source_quant_method"] == "modelopt"
    assert dq["source_quant_algo"] == "NVFP4"
    assert dq["group_size"] == 16
    assert dq["hf_quant_config_present"] is True
    assert dq["dequantized_layers"] == 14  # 2 layers * (4 attn + 3 mlp)
    assert dq["dropped_aux_tensors"] > 0

    # Save edited BF16 artifact and confirm all quantization metadata & aux tensors are gone.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    man = manifest_mod.init_manifest(run_dir, model=str(ckpt), config="cfg")
    art_dir = run_dir / "artifacts"
    info = artifacts.save_and_verify(model, tokenizer, art_dir, run_dir=run_dir, manifest=man)
    assert info["ok"] is True
    assert not (art_dir / HF_QUANT_CONFIG_FILENAME).exists()
    saved_cfg = json.loads((art_dir / "config.json").read_text(encoding="utf-8"))
    assert provenance.quantization_named_by(saved_cfg) is None
    with safe_open(art_dir / "model.safetensors", framework="pt") as sf:
        for k in sf.keys():
            assert not k.endswith(("weight_scale", "weight_scale_2", "input_scale", "k_scale", "v_scale"))
            assert str(sf.get_slice(k).get_dtype()) == "BF16"
    save_ev = [e for e in man["events"] if e["event"] == "save"][-1]
    assert save_ev["details"]["auto_dequantized"]["source_format"] == "nvfp4"

    # Reload via load_artifact_model (strict pure-BF16 path).
    reloaded, _ = provenance.load_artifact_model(art_dir, device="cpu")
    with torch.no_grad():
        assert torch.equal(reloaded(inp).logits, ref_model(inp).logits)

    # Full provenance.verify() records auto_dequantized + hashes hf_quant_config.json.
    prov = provenance.verify(str(ckpt), device="cpu")
    assert prov["auto_dequantized"]["source_format"] == "nvfp4"
    assert prov["auto_dequantized"]["group_size"] == 16
    assert HF_QUANT_CONFIG_FILENAME in (prov.get("file_hashes") or {})


def test_nvfp4_compressed_tensors_e2e_and_shape_guard(tmp_path):
    """Real compressed-tensors nvfp4-pack-quantized E2E + reciprocal global scale + weight_shape validation."""
    from ablator import provenance

    ckpt, expected_bf16 = _build_nvfp4_llama_checkpoint(
        tmp_path / "nvfp4-ct",
        scheme="compressed_tensors",
        include_weight_shape=True,
    )
    model, _ = provenance.load_model_and_tokenizer(str(ckpt), device="cpu")
    for key, ref_t in expected_bf16.items():
        assert torch.equal(model.state_dict()[key], ref_t), f"mismatch on {key}"
    dq = model._ablator_dequantization
    assert dq["source_format"] == "nvfp4"
    assert dq["source_quant_method"] == "compressed-tensors"
    assert dq["source_quant_algo"] == "nvfp4-pack-quantized"
    assert dq["source_scheme"] == "compressed_tensors"

    # Corrupt weight_shape -> fail closed during materialization.
    bad_ckpt, _ = _build_nvfp4_llama_checkpoint(
        tmp_path / "nvfp4-ct-bad-shape",
        scheme="compressed_tensors",
        include_weight_shape=True,
    )
    with safe_open(bad_ckpt / "model.safetensors", framework="pt") as sf:
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    shape_key = next(k for k in sorted(tensors) if k.endswith(".weight_shape"))
    tensors[shape_key] = torch.tensor([999, 999], dtype=torch.int64)
    save_file(tensors, bad_ckpt / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="weight_shape"):
        provenance.load_model_and_tokenizer(str(bad_ckpt), device="cpu")


def test_nvfp4_qwen3_moe_per_expert_fusion_e2e(tmp_path):
    """Real Qwen3MoeForCausalLM ModelOpt NVFP4 with per-expert quantized weights + unquantized router."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from ablator import provenance

    torch.manual_seed(42)
    mcfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
    )
    ref_dir = tmp_path / "qwen3-moe-bf16-ref"
    ref_model = Qwen3MoeForCausalLM(mcfg).to(torch.bfloat16)
    ref_model.save_pretrained(ref_dir)

    ckpt_dir = tmp_path / "qwen3-moe-nvfp4"
    ckpt_dir.mkdir()
    _save_tiny_tokenizer(ckpt_dir)

    nvfp4_tensors: dict[str, torch.Tensor] = {}
    bf16_ref_disk: dict[str, torch.Tensor] = {}
    with safe_open(ref_dir / "model.safetensors", framework="pt") as sf:
        for k in sorted(sf.keys()):
            t = sf.get_tensor(k).to(torch.bfloat16)
            # Quantize 2D attention + per-expert linear projections; keep router (`mlp.gate`), norms, embed, lm_head BF16.
            if t.ndim == 2 and k.endswith(".weight") and (".self_attn." in k or ".mlp.experts." in k):
                prefix = k[: -len(".weight")]
                packed, ws, gs, rec_bf16 = _quantize_to_nvfp4(t, scheme="modelopt")
                nvfp4_tensors[f"{prefix}.weight"] = packed
                nvfp4_tensors[f"{prefix}.weight_scale"] = ws
                nvfp4_tensors[f"{prefix}.weight_scale_2"] = gs
                nvfp4_tensors[f"{prefix}.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
                bf16_ref_disk[k] = rec_bf16
            else:
                nvfp4_tensors[k] = t
                bf16_ref_disk[k] = t

    save_file(nvfp4_tensors, ckpt_dir / "model.safetensors", metadata={"format": "pt"})
    cfg_dict = mcfg.to_dict()
    cfg_dict["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "config_groups": {
            "group_0": {"weights": {"type": "float", "num_bits": 4, "group_size": 16}, "targets": ["Linear"]}
        },
        "ignore": ["model.layers.0.mlp.gate", "lm_head"],
        "producer": {"name": "modelopt", "version": "0.34.1"},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    (ckpt_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.34.1"},
                "quantization": {"quant_algo": "NVFP4", "group_size": 16, "exclude_modules": ["model.layers.0.mlp.gate", "lm_head"]},
            }
        ),
        encoding="utf-8",
    )

    # Save the exact dequantized BF16 reference checkpoint to load via transformers' own WeightConverter.
    ref_deq_dir = tmp_path / "qwen3-moe-deq-ref"
    ref_deq_dir.mkdir()
    save_file(bf16_ref_disk, ref_deq_dir / "model.safetensors", metadata={"format": "pt"})
    (ref_deq_dir / "config.json").write_text(json.dumps(mcfg.to_dict(), indent=2), encoding="utf-8")
    ref_loaded = Qwen3MoeForCausalLM.from_pretrained(str(ref_deq_dir), dtype=torch.bfloat16, device_map="cpu")
    ref_loaded.eval()

    loaded, _ = provenance.load_model_and_tokenizer(str(ckpt_dir), device="cpu")
    assert provenance.quantization_named_by(loaded.config) is None
    inp = torch.tensor([[1, 4, 8]])
    with torch.no_grad():
        assert torch.equal(loaded(inp).logits, ref_loaded(inp).logits)


def test_nvfp4_disk_offload_and_probe_generator_e2e(tmp_path, monkeypatch):
    """Verify streaming NVFP4 -> BF16 with CPU+disk offload and measurability probe generator."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from ablator.dequantize import (
        detect_auto_dequant_plan,
        finalize_loaded_model_quantization,
        load_nvfp4_model_to_bf16,
    )
    from ablator.evaluate.measurability import default_thinking_probe_generator

    ckpt, expected_bf16 = _build_nvfp4_llama_checkpoint(tmp_path / "nvfp4-offload", scheme="modelopt")
    cfg = AutoConfig.from_pretrained(str(ckpt))
    plan = detect_auto_dequant_plan(cfg, source=ckpt)
    assert plan is not None and plan.format == "nvfp4"

    offload_dir = tmp_path / "disk_offload"
    dm = {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "disk",
        "model.norm": "cpu",
        "lm_head": "cpu",
    }
    model, linfo, lstats = load_nvfp4_model_to_bf16(
        AutoModelForCausalLM,
        str(ckpt),
        cfg,
        plan,
        dtype=torch.bfloat16,
        device_map=dm,
        offload_folder=str(offload_dir),
    )
    deq_rec, _ = finalize_loaded_model_quantization(
        model,
        source=str(ckpt),
        revision=None,
        resolved_revision=None,
        expected_dtype=torch.bfloat16,
        requested_device=dm,
        max_memory=None,
        gpu_only=False,
        plan=plan,
        loading_info=linfo,
        extra_meta=lstats,
    )
    assert deq_rec is not None
    assert deq_rec["verified"]["offloaded_tensors_checked"] > 0

    # Forward pass on disk-offloaded model matches pure-CPU load exactly.
    cpu_model, _, _ = load_nvfp4_model_to_bf16(
        AutoModelForCausalLM, str(ckpt), cfg, plan, dtype=torch.bfloat16, device_map="cpu"
    )
    inp = torch.tensor([[1, 3, 7]])
    with torch.no_grad():
        assert torch.equal(model(inp).logits, cpu_model(inp).logits)

    # Probe generator loads NVFP4 cleanly and runs generation on CPU.
    gen_fn = default_thinking_probe_generator(str(ckpt), device="cpu")
    samples = gen_fn(["hello"], max_new_tokens=2)
    assert len(samples) == 1


def test_nvfp4_file_validation_fail_closed_and_strict_fp32_plan(tmp_path):
    """Verify fail-closed checks for malformed/mixed NVFP4 checkpoints and strict FP32 dtype_plan handling."""
    from ablator import provenance
    from ablator.dequantize import verify_dequantized_bf16_model

    # 1. Missing weight_scale_2 -> refused
    bad1, _ = _build_nvfp4_llama_checkpoint(tmp_path / "missing-scale2", scheme="modelopt")
    with safe_open(bad1 / "model.safetensors", framework="pt") as sf:
        t1 = {k: sf.get_tensor(k) for k in sf.keys() if not k.endswith("q_proj.weight_scale_2")}
    save_file(t1, bad1 / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing .*weight_scale_2"):
        provenance.load_model_and_tokenizer(str(bad1), device="cpu")

    # 2. Unexpected pre_quant_scale (AWQ-calibrated NVFP4) -> refused fail-closed
    bad2, _ = _build_nvfp4_llama_checkpoint(tmp_path / "has-pre-quant", scheme="modelopt")
    with safe_open(bad2 / "model.safetensors", framework="pt") as sf:
        t2 = {k: sf.get_tensor(k) for k in sf.keys()}
    t2["model.layers.0.self_attn.q_proj.pre_quant_scale"] = torch.ones(32, dtype=torch.bfloat16)
    save_file(t2, bad2 / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="pre_quant_scale"):
        provenance.load_model_and_tokenizer(str(bad2), device="cpu")

    # 3. ModelOpt FP8 hf_quant_config.json -> refused fail-closed (#965)
    bad3, _ = _build_nvfp4_llama_checkpoint(tmp_path / "modelopt-fp8", scheme="modelopt", hf_quant_only=True)
    (bad3 / "hf_quant_config.json").write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="quantized checkpoint"):
        provenance.load_model_and_tokenizer(str(bad3), device="cpu")

    # 4. compressed-tensors weight_packed + weight collision -> refused
    bad4, _ = _build_nvfp4_llama_checkpoint(tmp_path / "ct-collision", scheme="compressed_tensors")
    with safe_open(bad4 / "model.safetensors", framework="pt") as sf:
        t4 = {k: sf.get_tensor(k) for k in sf.keys()}
    t4["model.layers.0.self_attn.q_proj.weight"] = torch.zeros(32, 32, dtype=torch.bfloat16)
    save_file(t4, bad4 / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="holds both"):
        provenance.load_model_and_tokenizer(str(bad4), device="cpu")

    # 5. verify_dequantized_bf16_model respects transformers' real substring `_get_dtype_plan` patterns
    class _StrictFp32RouterModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
            self.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.layers[0].mlp = torch.nn.Module()
            self.layers[0].mlp.gate = torch.nn.Linear(4, 2, bias=False)
            self.layers[0].mlp.gate.weight = torch.nn.Parameter(torch.zeros(2, 4, dtype=torch.float32))
            self.config = SimpleNamespace(to_dict=lambda: {"model_type": "deepseek_v3"})

        def _get_dtype_plan(self, dtype):
            # Real transformers 5.x format: bare substring without leading `*` (Claude R1 Major 1).
            return {"gate.weight": torch.float32}

    m = _StrictFp32RouterModel()
    ver = verify_dequantized_bf16_model(m, expected_dtype=torch.bfloat16)
    assert ver["parameter_count"] == 2
    # Still rejects an unexempted float32 parameter.
    m.linear = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="non-torch.bfloat16"):
        verify_dequantized_bf16_model(m, expected_dtype=torch.bfloat16)


def test_nvfp4_real_deepseek_v3_strict_fp32_router_e2e(tmp_path):
    """Real DeepseekV3ForCausalLM NVFP4 E2E exercising transformers' `_keep_in_fp32_modules_strict` (R1 Major 1)."""
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

    from ablator import provenance

    torch.manual_seed(99)
    dcfg = DeepseekV3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
    )
    ref_dir = tmp_path / "deepseek-v3-bf16-src"
    ref_model = DeepseekV3ForCausalLM(dcfg).to(torch.bfloat16)
    ref_model.save_pretrained(ref_dir)

    ckpt_dir = tmp_path / "deepseek-v3-nvfp4"
    ckpt_dir.mkdir()
    _save_tiny_tokenizer(ckpt_dir)

    nvfp4_tensors: dict[str, torch.Tensor] = {}
    bf16_ref_disk: dict[str, torch.Tensor] = {}
    with safe_open(ref_dir / "model.safetensors", framework="pt") as sf:
        for k in sorted(sf.keys()):
            t = sf.get_tensor(k)
            is_router = k.endswith(".mlp.gate.weight") or "e_score_correction_bias" in k
            if (
                not is_router
                and t.ndim == 2
                and t.shape[-1] % 16 == 0
                and k.endswith(".weight")
                and (".self_attn." in k or ".mlp." in k)
            ):
                prefix = k[: -len(".weight")]
                packed, ws, gs, rec_bf16 = _quantize_to_nvfp4(t.to(torch.bfloat16), scheme="modelopt")
                nvfp4_tensors[f"{prefix}.weight"] = packed
                nvfp4_tensors[f"{prefix}.weight_scale"] = ws
                nvfp4_tensors[f"{prefix}.weight_scale_2"] = gs
                bf16_ref_disk[k] = rec_bf16
            else:
                nvfp4_tensors[k] = t
                bf16_ref_disk[k] = t

    save_file(nvfp4_tensors, ckpt_dir / "model.safetensors", metadata={"format": "pt"})
    (ckpt_dir / "config.json").write_text(json.dumps(dcfg.to_dict(), indent=2), encoding="utf-8")
    (ckpt_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.34.1"},
                "quantization": {"quant_algo": "NVFP4", "group_size": 16, "exclude_modules": ["*mlp.gate*", "lm_head"]},
            }
        ),
        encoding="utf-8",
    )

    ref_deq_dir = tmp_path / "deepseek-v3-deq-ref"
    ref_deq_dir.mkdir()
    save_file(bf16_ref_disk, ref_deq_dir / "model.safetensors", metadata={"format": "pt"})
    (ref_deq_dir / "config.json").write_text(json.dumps(dcfg.to_dict(), indent=2), encoding="utf-8")
    ref_loaded = DeepseekV3ForCausalLM.from_pretrained(str(ref_deq_dir), dtype=torch.bfloat16, device_map="cpu")
    ref_loaded.eval()

    loaded, _ = provenance.load_model_and_tokenizer(str(ckpt_dir), device="cpu")
    assert loaded.model.layers[1].mlp.gate.weight.dtype == ref_loaded.model.layers[1].mlp.gate.weight.dtype
    assert loaded.model.layers[1].mlp.gate.e_score_correction_bias.dtype == torch.float32
    assert (
        loaded.model.layers[1].mlp.gate.e_score_correction_bias.dtype
        == ref_loaded.model.layers[1].mlp.gate.e_score_correction_bias.dtype
    )
    inp = torch.tensor([[1, 3, 7]])
    with torch.no_grad():
        assert torch.equal(loaded(inp).logits, ref_loaded(inp).logits)


def test_nvfp4_partial_hub_generation_config_snapshot_patterns_and_legacy_compat(tmp_path, monkeypatch):
    """Verify R1 fixes: partial Hub generation_config fetch, snapshot allow/ignore patterns, and legacy transformers compat."""
    import huggingface_hub
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
    from transformers.models.auto import auto_factory

    from ablator import dequantize, provenance

    # 1. Partial cached Hub snapshot (weights cached, generation_config.json missing) resolves generation_config from Hub.
    sha = "a" * 40
    snap = tmp_path / "hub" / "models--org--nvfp4-demo" / "snapshots" / sha
    ckpt, expected_bf16 = _build_nvfp4_llama_checkpoint(snap, scheme="modelopt", hf_quant_only=True)
    (ckpt / "generation_config.json").unlink()
    cfg = AutoConfig.from_pretrained(str(ckpt))
    plan = dequantize.detect_auto_dequant_plan(cfg, source=ckpt)
    assert plan is not None

    real_checkpoint_dir = provenance.checkpoint_dir
    monkeypatch.setattr(provenance, "checkpoint_dir", lambda source, revision=None: snap)
    fetched_gen_calls: list[tuple[str, str | None]] = []
    real_gen_from_pretrained = GenerationConfig.from_pretrained

    def _fake_gen_from_pretrained(pretrained_model_name_or_path, **kw):
        fetched_gen_calls.append((str(pretrained_model_name_or_path), kw.get("revision")))
        return GenerationConfig(bos_token_id=1, eos_token_id=[2, 13], max_new_tokens=77)

    monkeypatch.setattr(GenerationConfig, "from_pretrained", classmethod(lambda cls, src, **kw: _fake_gen_from_pretrained(src, **kw)))
    loaded_hub, _, _ = dequantize.load_nvfp4_model_to_bf16(
        AutoModelForCausalLM,
        "org/nvfp4-demo",
        cfg,
        plan,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    assert fetched_gen_calls == [("org/nvfp4-demo", sha)]
    assert loaded_hub.generation_config.eos_token_id == [2, 13]
    monkeypatch.setattr(GenerationConfig, "from_pretrained", real_gen_from_pretrained)

    # 2. _resolve_nvfp4_snapshot_dir passes allow_patterns & ignore_patterns to snapshot_download (Claude Minor 3).
    dl_kwargs: list[dict] = []

    def _fake_snapshot_download(repo_id, **kw):
        dl_kwargs.append(kw)
        return str(snap)

    monkeypatch.setattr(provenance, "checkpoint_dir", lambda source, revision=None: None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    resolved_dir, resolved_sha = dequantize._resolve_nvfp4_snapshot_dir("org/nvfp4-demo", revision="main")
    assert resolved_dir == snap and resolved_sha == sha
    assert len(dl_kwargs) == 1
    assert "*.safetensors" in dl_kwargs[0]["allow_patterns"]
    assert "*.gguf" in dl_kwargs[0]["ignore_patterns"]
    assert "original/*" in dl_kwargs[0]["ignore_patterns"]
    assert "consolidated*.safetensors" in dl_kwargs[0]["ignore_patterns"]

    # 2b. Partially cached sharded Hub snapshot (index + shard 1 cached, shard 2 missing): preliminary
    # `prepare_quantization_for_load` defers inspection instead of raising FileNotFoundError, allowing
    # `load_nvfp4_model_to_bf16` to fetch the missing shard via `snapshot_download` and validate the full set (R2 P1).
    partial_sha = "b" * 40
    full_snap = tmp_path / "hub-full" / "models--org--nvfp4-sharded" / "snapshots" / partial_sha
    _, sharded_expected = _build_nvfp4_llama_checkpoint(
        full_snap, scheme="modelopt", hf_quant_only=True, sharded=True
    )
    partial_snap = tmp_path / "hub-partial" / "models--org--nvfp4-sharded" / "snapshots" / partial_sha
    partial_snap.mkdir(parents=True)
    for fname in (
        "config.json",
        "hf_quant_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
    ):
        (partial_snap / fname).write_bytes((full_snap / fname).read_bytes())

    sharded_cfg = AutoConfig.from_pretrained(str(partial_snap))
    monkeypatch.setattr(provenance, "checkpoint_dir", lambda source, revision=None: partial_snap)
    partial_plan, _ = dequantize.prepare_quantization_for_load("org/nvfp4-sharded", sharded_cfg)
    assert partial_plan is not None and partial_plan.format == "nvfp4"

    fetched_sharded = []

    def _fetch_full_sharded(repo_id, **kw):
        fetched_sharded.append(repo_id)
        return str(full_snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fetch_full_sharded)
    loaded_sharded, linfo_sharded, _ = dequantize.load_nvfp4_model_to_bf16(
        AutoModelForCausalLM,
        "org/nvfp4-sharded",
        sharded_cfg,
        partial_plan,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    assert fetched_sharded == ["org/nvfp4-sharded"]
    assert not linfo_sharded["missing_keys"]
    for k, ref_t in sharded_expected.items():
        assert torch.equal(loaded_sharded.state_dict()[k], ref_t)

    # 2c. S2b: partially cached Hub snapshot whose uncached shard 2 holds an incompatible `pre_quant_scale` tensor:
    # preliminary check defers, and `load_nvfp4_model_to_bf16` refuses with the exact `pre_quant_scale` reason (Claude R3 Minor).
    bad_full = tmp_path / "hub-bad-full" / "models--org--nvfp4-bad" / "snapshots" / partial_sha
    bad_full.mkdir(parents=True)
    for fname in (
        "config.json",
        "hf_quant_config.json",
        "generation_config.json",
        "model-00001-of-00002.safetensors",
    ):
        (bad_full / fname).write_bytes((full_snap / fname).read_bytes())
    with safe_open(full_snap / "model-00002-of-00002.safetensors", framework="pt") as sf:
        s2_bad = {k: sf.get_tensor(k) for k in sf.keys()}
    s2_bad["model.layers.0.self_attn.q_proj.pre_quant_scale"] = torch.ones(32, dtype=torch.bfloat16)
    save_file(s2_bad, bad_full / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
    idx_bad = json.loads((full_snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    idx_bad["weight_map"]["model.layers.0.self_attn.q_proj.pre_quant_scale"] = "model-00002-of-00002.safetensors"
    (bad_full / "model.safetensors.index.json").write_text(json.dumps(idx_bad), encoding="utf-8")

    monkeypatch.setattr(provenance, "checkpoint_dir", lambda source, revision=None: partial_snap)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, **kw: str(bad_full))
    with pytest.raises(ValueError, match="pre_quant_scale"):
        dequantize.load_nvfp4_model_to_bf16(
            AutoModelForCausalLM,
            "org/nvfp4-bad",
            sharded_cfg,
            partial_plan,
            dtype=torch.bfloat16,
            device_map="cpu",
        )

    # 2d. Remote custom modeling code with cached weight shards missing the `.py` file resolves from pinned Hub revision (Codex R3 P2).
    import transformers.dynamic_module_utils as dmu

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    dyn_calls: list[tuple[str, str, str | None, bool]] = []

    class _DummyRemoteModel:
        @classmethod
        def register_for_auto_class(cls, auto_class=None):
            return None

    def _fake_get_class(class_ref, pretrained_model_name_or_path, **kw):
        dyn_calls.append(
            (class_ref, str(pretrained_model_name_or_path), kw.get("revision"), bool(kw.get("local_files_only")))
        )
        return _DummyRemoteModel

    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", _fake_get_class)
    # Isolate global AutoModelForCausalLM registry so registering a dummy config never leaks to sibling tests (Claude R4 Major).
    monkeypatch.setattr(
        AutoModelForCausalLM._model_mapping,
        "_extra_content",
        dict(AutoModelForCausalLM._model_mapping._extra_content),
    )

    class _DummyRemoteConfig:
        auto_map = {"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"}

    remote_cfg = _DummyRemoteConfig()
    resolved_cls, _ = dequantize._resolve_concrete_model_class_and_config(
        AutoModelForCausalLM,
        remote_cfg,
        source="org/custom-nvfp4",
        snapshot_dir=snap,
        revision="main",
        resolved_commit=sha,
        trust_remote_code=True,
    )
    assert resolved_cls is _DummyRemoteModel
    assert dyn_calls == [("modeling_custom.CustomForCausalLM", "org/custom-nvfp4", sha, False)]
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # 2e. PyTorch `.bin` NVFP4 shard falls back cleanly when `mmap=True` is unsupported (Codex R4 P2).
    monkeypatch.setattr(provenance, "checkpoint_dir", real_checkpoint_dir)
    legacy_bin_dir = tmp_path / "nvfp4-legacy-bin"
    legacy_bin_dir.mkdir()
    for fname in ("config.json", "hf_quant_config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
        src_f = ckpt / fname
        if src_f.is_file():
            (legacy_bin_dir / fname).write_bytes(src_f.read_bytes())
    with safe_open(ckpt / "model.safetensors", framework="pt") as sf:
        bin_sd = {k: sf.get_tensor(k) for k in sf.keys()}
    torch.save(bin_sd, legacy_bin_dir / "pytorch_model.bin")
    real_torch_load = torch.load
    mmap_fallback_hits = []

    def _no_mmap_torch_load(path, *args, **kw):
        if kw.get("mmap"):
            mmap_fallback_hits.append(str(path))
            raise RuntimeError("mmap not supported for legacy pickle shard")
        return real_torch_load(path, *args, **kw)

    monkeypatch.setattr(torch, "load", _no_mmap_torch_load)
    loaded_bin, _ = provenance.load_model_and_tokenizer(str(legacy_bin_dir), device="cpu")
    assert mmap_fallback_hits
    for k, ref_t in expected_bf16.items():
        assert torch.equal(loaded_bin.state_dict()[k], ref_t)
    monkeypatch.setattr(torch, "load", real_torch_load)

    # 3. Legacy transformers compat: missing add_generation_mixin_to_remote_model + eager state_dict fallback (Codex P1).
    monkeypatch.delattr(auto_factory, "add_generation_mixin_to_remote_model", raising=False)
    monkeypatch.setattr(dequantize, "_transformers_supports_lazy_state_dict", lambda: False)
    loaded_legacy, linfo_legacy, _ = dequantize.load_nvfp4_model_to_bf16(
        AutoModelForCausalLM,
        str(ckpt),
        cfg,
        plan,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    assert not linfo_legacy["missing_keys"]
    for k, ref_t in expected_bf16.items():
        assert torch.equal(loaded_legacy.state_dict()[k], ref_t)


def test_nvfp4_artifacts_shard_export_serve_external_guards_and_report(tmp_path, monkeypatch):
    """Verify NVFP4 integration across artifacts, shard_export, serve, external engines, and report."""
    import huggingface_hub

    from ablator import artifacts, backend, manifest as manifest_mod, provenance, report, serve, shard_export
    from ablator.dequantize import HF_QUANT_CONFIG_FILENAME, refuse_if_external_quantized_checkpoint

    ckpt, _ = _build_nvfp4_llama_checkpoint(tmp_path / "nvfp4-src", scheme="modelopt", hf_quant_only=True)

    # 1. shard_export refuses NVFP4 with whole-model guidance & auto_dequant_format="nvfp4"
    d = torch.zeros(32)
    d[0] = 1.0
    res = shard_export.export_by_shard(
        ckpt, tmp_path / "shard-out", d, {0: 1.0}, {0: 1.0}, "none", "llama"
    )
    assert res["streamed"] is False
    assert res.get("auto_dequant_format") == "nvfp4"
    assert "NVFP4" in res["reason"]
    assert "#1444" in res["reason"]

    # Non-NVFP4 hf_quant_config.json (FP8) keeps #965 refusal without auto_dequant_format
    fp8_ckpt = tmp_path / "fp8-hfq"
    fp8_ckpt.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16)}, fp8_ckpt / "model.safetensors")
    (fp8_ckpt / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (fp8_ckpt / HF_QUANT_CONFIG_FILENAME).write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}}), encoding="utf-8"
    )
    res_fp8 = shard_export.export_by_shard(
        fp8_ckpt, tmp_path / "fp8-out", d, {0: 1.0}, {0: 1.0}, "none", "llama"
    )
    assert res_fp8["streamed"] is False
    assert "auto_dequant_format" not in res_fp8
    assert "#965" in res_fp8["reason"]

    # 2. artifacts.save_and_verify refuses if hf_quant_config.json lands in staging
    class _LeakingModel:
        config = SimpleNamespace(model_type="llama", to_dict=lambda: {"model_type": "llama"})

        def save_pretrained(self, out_dir, **_kw):
            p = Path(out_dir)
            (p / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            (p / HF_QUANT_CONFIG_FILENAME).write_text(
                json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}}),
                encoding="utf-8",
            )
            save_file({"w": torch.zeros(2, 2, dtype=torch.bfloat16)}, p / "model.safetensors")

    class _DummyTok:
        def save_pretrained(self, out_dir):
            (Path(out_dir) / "tokenizer.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="hf_quant_config.json"):
        artifacts.save_and_verify(_LeakingModel(), _DummyTok(), tmp_path / "leak-out")

    # 3. load_artifact_model refuses an artifact dir with stray hf_quant_config.json
    stray_art = tmp_path / "stray-art"
    stray_art.mkdir()
    (stray_art / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (stray_art / HF_QUANT_CONFIG_FILENAME).write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}}),
        encoding="utf-8",
    )
    save_file({"w": torch.zeros(2, 2, dtype=torch.bfloat16)}, stray_art / "model.safetensors")
    with pytest.raises(ValueError, match="hf_quant_config.json"):
        provenance.load_artifact_model(stray_art, device="cpu")

    # 4. serve.resolve_side refuses --side base for hf_quant_config.json-only NVFP4 AND edited with stray hf_quant_config
    run_dir = tmp_path / "serve-run"
    run_dir.mkdir()
    man = manifest_mod.init_manifest(run_dir, model=str(ckpt), config="cfg")
    manifest_mod.update(man, provenance={"source": str(ckpt), "revision": "local", "dtype": "bfloat16"})
    manifest_mod.write(run_dir, man)
    with pytest.raises(ValueError, match="NVFP4"):
        serve.resolve_side(run_dir, "base")

    # Edited artifact saved from loaded NVFP4 model is allowed by serve --side edited
    loaded_m, loaded_tok = provenance.load_model_and_tokenizer(str(ckpt), device="cpu")
    art_out = run_dir / "artifacts"
    artifacts.save_and_verify(loaded_m, loaded_tok, art_out, run_dir=run_dir, manifest=man)
    manifest_mod.write(run_dir, man)
    edited_target = serve.resolve_side(run_dir, "edited")
    assert edited_target.side == "edited"
    # Planting hf_quant_config.json into edited dir is refused even when hash-verification is skipped
    (art_out / HF_QUANT_CONFIG_FILENAME).write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="NVFP4"):
        serve.resolve_side(run_dir, "edited", verify_hashes=False)

    # 5. External engine guards refuse NVFP4 local dir AND online remote hf_quant_config.json
    with pytest.raises(ValueError, match="NVFP4"):
        backend.vllm_serve_args({}, str(ckpt))
    with pytest.raises(ValueError, match="NVFP4"):
        refuse_if_external_quantized_checkpoint(ckpt, context="lm-eval")

    # Online remote hf_quant_config.json-only Hub repo (like nvidia/Llama-3.3-70B-Instruct-FP4)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    remote_cfg = tmp_path / "remote_cfg.json"
    remote_cfg.write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    remote_hfq = tmp_path / "remote_hf_quant_config.json"
    remote_hfq.write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}}),
        encoding="utf-8",
    )

    def _fake_download(repo_id, filename, revision=None, local_files_only=False):
        if filename == "config.json" and not local_files_only:
            return str(remote_cfg)
        if filename == HF_QUANT_CONFIG_FILENAME and not local_files_only:
            return str(remote_hfq)
        raise FileNotFoundError(filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
    with pytest.raises(ValueError, match="NVFP4"):
        refuse_if_external_quantized_checkpoint("nvidia/Llama-3.3-70B-Instruct-FP4", context="vLLM")

    # Regression for #1445 Claude R4 Minor 1: local dir without config.json must NEVER query Hub even when online!
    rel_dir = tmp_path / "org" / "no-cfg-local"
    rel_dir.mkdir(parents=True)
    (rel_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    spy = MagicMock(side_effect=AssertionError("hf_hub_download must not be called for local directory"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", spy)
    refuse_if_external_quantized_checkpoint("org/no-cfg-local", context="lm-eval")
    assert spy.call_count == 0

    # 6. report.render_model_card renders NVFP4 auto-dequantization metadata
    card_run = tmp_path / "card-run"
    card_run.mkdir()
    card_man = manifest_mod.init_manifest(card_run, model="nvidia/Llama-3.3-70B-Instruct-FP4", config="default")
    manifest_mod.update(
        card_man,
        provenance={
            "source": "nvidia/Llama-3.3-70B-Instruct-FP4",
            "revision": "abc123",
            "dtype": "bfloat16",
            "auto_dequantized": {
                "dequantized_on_load": True,
                "source_format": "nvfp4",
                "target_dtype": "bfloat16",
                "method": "ablator_nvfp4_pytorch_streaming",
            },
        },
    )
    manifest_mod.write(card_run, card_man)
    card = report.render_model_card(card_run)
    assert "- auto-dequantized on load: `nvfp4` -> `bfloat16` (`ablator_nvfp4_pytorch_streaming`)" in card


def test_nvfp4_preserve_ignored_mtp_tensors_dequantizes_before_staging(tmp_path):
    """Quantized NVFP4 `mtp.*` tensors ignored on load are dequantized to pure BF16 on save (Codex R3 P1)."""
    from ablator import artifacts, manifest as manifest_mod, provenance
    from ablator.dequantize import HF_QUANT_CONFIG_FILENAME

    ckpt, _ = _build_nvfp4_llama_checkpoint(tmp_path / "nvfp4-with-mtp", scheme="modelopt", hf_quant_only=True)
    # Append a quantized NVFP4 `mtp.0.proj` layer + unquantized `mtp.0.norm.weight` to the source checkpoint.
    torch.manual_seed(77)
    mtp_raw = torch.randn(32, 32, dtype=torch.bfloat16) * 0.2
    mtp_packed, mtp_ws, mtp_gs, mtp_expected_bf16 = _quantize_to_nvfp4(mtp_raw, scheme="modelopt")
    mtp_norm = torch.ones(32, dtype=torch.bfloat16)

    with safe_open(ckpt / "model.safetensors", framework="pt") as sf:
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    tensors["mtp.0.proj.weight"] = mtp_packed
    tensors["mtp.0.proj.weight_scale"] = mtp_ws
    tensors["mtp.0.proj.weight_scale_2"] = mtp_gs
    tensors["mtp.0.proj.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
    tensors["mtp.0.norm.weight"] = mtp_norm
    save_file(tensors, ckpt / "model.safetensors", metadata={"format": "pt"})

    model, tokenizer = provenance.load_model_and_tokenizer(str(ckpt), device="cpu")
    # Simulate a Qwen4-style model that ignores `mtp.*` on load and preserves them during `save_and_verify`.
    model.config.model_type = "qwen4_moe_text"
    model._keys_to_ignore_on_load_unexpected = [r"^mtp\."]
    model._ablator_companion_files = {}
    model._ablator_companion_files_complete = True

    run_dir = tmp_path / "mtp-run"
    run_dir.mkdir()
    man = manifest_mod.init_manifest(run_dir, model=str(ckpt), config="cfg")
    art_dir = run_dir / "artifacts"
    info = artifacts.save_and_verify(model, tokenizer, art_dir, run_dir=run_dir, manifest=man)
    assert info["ok"] is True
    assert not (art_dir / HF_QUANT_CONFIG_FILENAME).exists()

    # Verify the saved MTP shard holds pure BF16 dequantized weights and ZERO NVFP4 auxiliary tensors.
    idx = json.loads((art_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    assert "mtp.0.proj.weight" in wmap
    assert "mtp.0.norm.weight" in wmap
    assert not any(
        k.endswith(("weight_scale", "weight_scale_2", "input_scale", "weight_packed", "weight_global_scale"))
        for k in wmap
    )
    mtp_shard = art_dir / wmap["mtp.0.proj.weight"]
    with safe_open(mtp_shard, framework="pt") as sf:
        saved_mtp_proj = sf.get_tensor("mtp.0.proj.weight")
        saved_mtp_norm = sf.get_tensor("mtp.0.norm.weight")
    assert saved_mtp_proj.dtype == torch.bfloat16
    assert torch.equal(saved_mtp_proj, mtp_expected_bf16)
    assert torch.equal(saved_mtp_norm, mtp_norm)

