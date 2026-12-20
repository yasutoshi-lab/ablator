"""Unit tests for explicit prefix caching control, hybrid-state model guard, LoRA safety, and llama-server
`cache_prompt` payload handling (issue #1113).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ablator import backend
from ablator.served import ServedGeneration


GIB = 2 ** 30


def _snap(free_gib: int = 40, total_gib: int = 48, ram_gib: int = 64) -> dict:
    return {
        "gpus": [{
            "index": 0,
            "free_bytes": free_gib * GIB,
            "total_bytes": total_gib * GIB,
            "headroom_bytes": backend.headroom_bytes(total_gib * GIB),
        }],
        "ram_available_bytes": ram_gib * GIB,
        "read_at": 1000.0,
        "clock": "monotonic",
        "device_count": 1,
    }


def _write_config(tmp_path: Path, name: str, config: dict) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return d


# --- Hybrid / recurrent-state architecture detection (TwinCore §6.3) ---


@pytest.mark.parametrize("config", [
    {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 32},
    {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]},
    {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]},
    {"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"],
     "layer_types": ["full_attention", "sliding_attention"]},
    {"model_type": "mistral", "architectures": ["MistralForCausalLM"], "full_attention_interval": 1},
])
def test_dense_and_sliding_window_models_are_not_flagged_hybrid(config):
    is_hybrid, _ = backend.is_hybrid_state_config(config)
    assert is_hybrid is False


@pytest.mark.parametrize("config,expected_marker", [
    ({"model_type": "mamba", "architectures": ["MambaForCausalLM"]}, "model_type"),
    ({"model_type": "mamba2", "architectures": ["Mamba2ForCausalLM"]}, "model_type"),
    ({"model_type": "jamba", "architectures": ["JambaForCausalLM"]}, "model_type"),
    ({"model_type": "qwen3_next", "architectures": ["Qwen3NextForCausalLM"]}, "model_type"),
    ({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}, "model_type"),
    ({"model_type": "custom", "architectures": ["Qwen3NextForCausalLM"]}, "architecture"),
    ({"model_type": "custom", "architectures": ["GDNHybridForCausalLM"]}, "architecture"),
    ({"model_type": "custom", "layer_types": ["linear_attention", "linear_attention", "full_attention"]},
     "layer_types"),
    ({"model_type": "custom", "layer_types": ["linear_attn", "full_attention"]}, "layer_types"),
    ({"model_type": "custom", "layer_types": ["gdn", "full_attention"]}, "layer_types"),
    ({"model_type": "custom", "text_config": {"layer_types": ["mamba", "full_attention"]}}, "layer_types"),
    ({"model_type": "custom", "mamba_d_state": 128}, "mamba_d_state"),
    ({"model_type": "custom", "linear_num_key_heads": 16}, "linear_num_key_heads"),
    ({"model_type": "custom", "ssm_cfg": {"d_state": 64}}, "ssm_cfg"),
    ({"model_type": "custom", "hybrid_override_pattern": "M-M-M-*-"}, "hybrid_override_pattern"),
    ({"model_type": "custom", "full_attention_interval": 4}, "full_attention_interval"),
])
def test_hybrid_state_models_are_detected(config, expected_marker):
    is_hybrid, reason = backend.is_hybrid_state_config(config)
    assert is_hybrid is True
    assert expected_marker in reason


def test_is_hybrid_state_model_reads_cached_config(tmp_path):
    hybrid_dir = _write_config(tmp_path, "qwen3-next", {
        "model_type": "qwen3_next",
        "architectures": ["Qwen3NextForCausalLM"],
    })
    dense_dir = _write_config(tmp_path, "qwen3-dense", {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
    })
    assert backend.is_hybrid_state_model(hybrid_dir)[0] is True
    assert backend.is_hybrid_state_model(dense_dir)[0] is False
    assert backend.is_hybrid_state_model(tmp_path / "missing")[0] is False


# --- Prefix caching policy resolution & vLLM launch args ---


def test_resolve_prefix_caching_modes_for_dense_and_hybrid(tmp_path):
    dense_dir = _write_config(tmp_path, "dense", {"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    hybrid_dir = _write_config(tmp_path, "hybrid", {
        "model_type": "qwen3_next",
        "layer_types": ["linear_attention", "full_attention"],
    })

    # "auto": enabled on dense, disabled on hybrid for short/unspecified prompts
    assert backend.resolve_prefix_caching("auto", model=dense_dir)[0] is True
    enabled, reason = backend.resolve_prefix_caching("auto", model=hybrid_dir)
    assert enabled is False
    assert "TwinCore" in reason

    # "auto" on hybrid with short shared prefix stays disabled; long shared prefix enables it
    assert backend.resolve_prefix_caching("auto", model=hybrid_dir, shared_prefix_tokens=512)[0] is False
    assert backend.resolve_prefix_caching(
        "auto", model=hybrid_dir, shared_prefix_tokens=backend.HYBRID_PREFIX_CACHE_MIN_SHARED_TOKENS
    )[0] is True

    # Explicit opt-in / opt-out overrides architecture heuristic
    assert backend.resolve_prefix_caching(True, model=hybrid_dir)[0] is True
    assert backend.resolve_prefix_caching(False, model=dense_dir)[0] is False


@pytest.mark.parametrize("bad", ["yes", "on", 1, 0, None])
def test_resolve_prefix_caching_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        backend.resolve_prefix_caching(bad)


def test_resolve_prefix_caching_lora_safety_guard():
    # Auto mode disables prefix caching when LoRA hot-swap is enabled
    enabled, reason = backend.resolve_prefix_caching("auto", enable_lora=True)
    assert enabled is False
    assert "LoRA" in reason

    # Explicit False works cleanly
    assert backend.resolve_prefix_caching(False, enable_lora=True)[0] is False

    # Explicit True with enable_lora=True is guarded unless caller explicitly opts in
    with pytest.raises(ValueError, match="allow_lora_prefix_caching"):
        backend.resolve_prefix_caching(True, enable_lora=True)

    enabled, reason = backend.resolve_prefix_caching(True, enable_lora=True, allow_lora_prefix_caching=True)
    assert enabled is True
    assert "allow_lora_prefix_caching=True" in reason


def test_vllm_serve_args_emits_explicit_prefix_caching_flags(tmp_path):
    dense_dir = _write_config(tmp_path, "dense", {"model_type": "qwen3"})
    hybrid_dir = _write_config(tmp_path, "hybrid", {"model_type": "mamba2"})
    settings = {"tensor_parallel_size": 2, "max_model_len": 4096, "gpu_memory_utilization": 0.9}

    auto_dense = backend.vllm_serve_args(settings, str(dense_dir), enable_prefix_caching="auto")
    assert "--enable-prefix-caching" in auto_dense
    assert "--no-enable-prefix-caching" not in auto_dense

    auto_hybrid = backend.vllm_serve_args(settings, str(hybrid_dir), enable_prefix_caching="auto")
    assert "--no-enable-prefix-caching" in auto_hybrid
    assert "--enable-prefix-caching" not in auto_hybrid

    forced_on = backend.vllm_serve_args(settings, str(hybrid_dir), enable_prefix_caching=True)
    assert "--enable-prefix-caching" in forced_on

    forced_off = backend.vllm_serve_args(settings, str(dense_dir), enable_prefix_caching=False)
    assert "--no-enable-prefix-caching" in forced_off

    lora_auto = backend.vllm_serve_args(settings, str(dense_dir), enable_prefix_caching="auto", enable_lora=True)
    assert "--enable-lora" in lora_auto
    assert "--no-enable-prefix-caching" in lora_auto

    with pytest.raises(ValueError, match="allow_lora_prefix_caching"):
        backend.vllm_serve_args(settings, str(dense_dir), enable_prefix_caching=True, enable_lora=True)


def test_build_vllm_engine_model_args_and_record_forward_prefix_caching(monkeypatch, tmp_path):
    captured = {}

    fake_vllm = ModuleType("vllm")

    def fake_llm(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    fake_vllm.LLM = fake_llm
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    settings = {"max_model_len": 2048, "enable_prefix_caching": False}
    backend.build_vllm_engine(settings, "org/model", revision="abc123")
    assert captured["enable_prefix_caching"] is False

    args = backend.model_args_for(settings, "org/model", revision="abc123").split(",")
    assert "enable_prefix_caching=False" in args

    # decide_backend and derive_settings propagate auto-resolved prefix caching into candidates & record
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    hybrid_dir = _write_config(tmp_path, "hybrid", {
        "model_type": "qwen3_next",
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    })
    decision = backend.derive_settings("vllm", str(hybrid_dir), 256, snapshot=_snap(), size=8 * GIB)
    assert decision["chosen"]["enable_prefix_caching"] is False
    rec = backend.backend_record(decision)
    assert rec["model_loading"]["enable_prefix_caching"] is False


# --- ServedGeneration: llama-server `cache_prompt` vs vLLM / OpenAI cleanliness ---


def test_served_generation_sends_cache_prompt_only_to_llama_server():
    seen_bodies: list[dict] = []

    def fake_post(url, body, timeout, headers):
        seen_bodies.append(dict(body))
        return {"choices": [{"tokens": [42], "finish_reason": "stop"}]}

    # 1. llama-server (identified by /props) with cache_prompt=None defers to server default
    llama_default = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=1, post=fake_post)
    llama_default.server = {"listed_model": {"id": "m"}, "reported": {"/props": {"total_slots": 4}}}
    llama_default.complete([[1, 2, 3]], 4, None)
    assert "cache_prompt" not in seen_bodies[-1]
    assert "cache_prompt" not in llama_default.record()["request"]

    # 1b. llama-server with explicit cache_prompt=True
    llama_on = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=1, cache_prompt=True, post=fake_post)
    llama_on.server = {"listed_model": {"id": "m"}, "reported": {"/props": {"total_slots": 4}}}
    llama_on.complete([[1, 2, 3]], 4, None)
    assert seen_bodies[-1]["cache_prompt"] is True
    assert llama_on.record()["request"]["cache_prompt"] is True
    assert llama_on.request_body({"model": "m", "messages": []})["cache_prompt"] is True

    # 2. llama-server with explicit cache_prompt=False
    llama_off = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=1, cache_prompt=False, post=fake_post)
    llama_off.server = {"listed_model": {"id": "m"}, "reported": {"/props": {"total_slots": 4}}}
    llama_off.complete([[1, 2, 3]], 4, None)
    assert seen_bodies[-1]["cache_prompt"] is False
    assert llama_off.record()["request"]["cache_prompt"] is False
    assert llama_off.request_body({"model": "m", "messages": []})["cache_prompt"] is False

    # 2b. llama-server reporting cache_prompt=False on /props is honored when caller left cache_prompt=None
    llama_props_off = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=1, post=fake_post)
    llama_props_off.server = {
        "listed_model": {"id": "m"},
        "reported": {"/props": {"default_generation_settings": {"params": {"cache_prompt": False}}}},
    }
    llama_props_off.complete([[1, 2, 3]], 4, None)
    assert seen_bodies[-1]["cache_prompt"] is False

    # 3. vLLM server (identified by /version, no /props): never sends cache_prompt
    vllm_served = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=1, cache_prompt=True, post=fake_post)
    vllm_served.server = {"listed_model": {"id": "m"}, "reported": {"/version": {"version": "0.8.0"}}}
    vllm_served.complete([[1, 2, 3]], 4, None)
    assert "cache_prompt" not in seen_bodies[-1]
    assert "cache_prompt" not in vllm_served.record()["request"]
    assert "cache_prompt" not in vllm_served.request_body({"model": "m", "messages": []})

    # 4. Strict OpenAI endpoint (no /props): never sends cache_prompt
    strict_openai = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=1, cache_prompt=False,
                                     post=fake_post)
    strict_openai.server = {"listed_model": {"id": "m"}, "reported": "the server answered none of /version, /props and /v1/telemetry"}
    strict_openai.complete([[1, 2, 3]], 4, None)
    assert "cache_prompt" not in seen_bodies[-1]
    assert "cache_prompt" not in strict_openai.record()["request"]


def test_served_generation_rejects_non_bool_cache_prompt():
    with pytest.raises(TypeError, match="cache_prompt"):
        ServedGeneration("http://127.0.0.1:8000", model="m", cache_prompt="true")  # type: ignore[arg-type]


# --- llama_cpp plugin: request_payload & Plan prefix_caching ---


def test_llama_cpp_request_payload_and_plan_prefix_caching(tmp_path):
    from ablator_plugin.llama_cpp import cli as llama_cli
    from ablator_plugin.llama_cpp import fit as fit_mod
    from ablator_plugin.llama_cpp import serve as serve_mod
    from ablator_plugin.llama_cpp.engine import LlamaCpp

    base = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    out_on = serve_mod.request_payload(base, prefix_caching=True)
    out_off = serve_mod.request_payload(base, prefix_caching=False)
    out_override = serve_mod.request_payload(base, cache_prompt=False, prefix_caching=True)
    assert "cache_prompt" not in base  # input not mutated
    assert out_on["cache_prompt"] is True
    assert out_off["cache_prompt"] is False
    assert out_override["cache_prompt"] is False

    with pytest.raises(TypeError, match="cache_prompt"):
        serve_mod.request_payload(base, cache_prompt="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="prefix_caching"):
        serve_mod.request_payload(base, prefix_caching="yes")  # type: ignore[arg-type]

    p = serve_mod.Plan(
        argv=["llama-server"],
        server_args=["--fit", "off"],
        fit=fit_mod.Fit(ctx=4096, n_gpu_layers=99, overrides=[], host_bytes=0),
        ram_budget=8 * fit_mod.GIB,
        prefix_caching=False,
    )
    assert p.request_payload({"prompt": "hi"})["cache_prompt"] is False
    assert p.request_payload({"prompt": "hi"}, cache_prompt=True)["cache_prompt"] is True
    eng = LlamaCpp(root=tmp_path / "llama.cpp", commit="a" * 40, gpu_archs="86")
    rec = p.record(eng, tmp_path / "m.gguf")
    assert rec["prefix_caching"] is False
    assert rec["default_cache_prompt"] is False

    # server_args enforces --no-cache-prompt --cache-ram 0 --cache-reuse 0 when prefix_caching=False
    placed = fit_mod.Fit(ctx=4096, n_gpu_layers=99, overrides=[], host_bytes=0)
    args_on = serve_mod.server_args(placed, alias="m", slots=2, threads=4, host="127.0.0.1", port=8000,
                                    prefix_caching=True)
    args_off = serve_mod.server_args(placed, alias="m", slots=2, threads=4, host="127.0.0.1", port=8000,
                                     prefix_caching=False)
    assert "--no-cache-prompt" not in args_on and "--cache-ram" not in args_on and "--cache-reuse" not in args_on
    assert "--no-cache-prompt" in args_off
    assert args_off[args_off.index("--cache-ram") + 1] == "0"
    assert args_off[args_off.index("--cache-reuse") + 1] == "0"

    # CLI flag parsing
    parser = llama_cli.build_parser()
    ns_default = parser.parse_args(["serve", "--gguf", "m.gguf", "--ctx", "4096"])
    ns_disabled = parser.parse_args(["serve", "--gguf", "m.gguf", "--ctx", "4096", "--no-prefix-caching"])
    assert ns_default.prefix_caching is True
    assert ns_disabled.prefix_caching is False
