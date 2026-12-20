"""Unit tests for opt-in training-free speculative decoding (MTP / N-gram) on vLLM and llama-server (issue #1116)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ablator import backend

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


# --- vLLM speculative decoding resolution & launch args ---


def test_resolve_speculative_config_default_none_is_safe():
    cfg, reason = backend.resolve_speculative_config(None)
    assert cfg is None
    assert "high-concurrency" in reason
    assert backend.vllm_speculative_args(cfg) == []


def test_resolve_speculative_config_mtp_and_ngram():
    mtp_default, _ = backend.resolve_speculative_config("mtp")
    assert mtp_default == {"method": "mtp", "num_speculative_tokens": backend.DEFAULT_MTP_SPECULATIVE_TOKENS}

    mtp_custom, _ = backend.resolve_speculative_config("MTP", num_speculative_tokens=2)
    assert mtp_custom == {"method": "mtp", "num_speculative_tokens": 2}

    ngram_default, _ = backend.resolve_speculative_config("ngram")
    assert ngram_default == {
        "method": "ngram",
        "num_speculative_tokens": backend.DEFAULT_NGRAM_SPECULATIVE_TOKENS,
        "prompt_lookup_max": backend.DEFAULT_NGRAM_PROMPT_LOOKUP_MAX,
    }

    ngram_custom, _ = backend.resolve_speculative_config(
        "ngram", num_speculative_tokens=5, prompt_lookup_max=6, prompt_lookup_min=2,
    )
    assert ngram_custom == {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 6,
        "prompt_lookup_min": 2,
    }


@pytest.mark.parametrize("mode,kwargs,match", [
    ("eagle", {}, "speculative_decoding"),
    ("draft", {}, "speculative_decoding"),
    ("", {}, "speculative_decoding"),
    (123, {}, "speculative_decoding"),
    (True, {}, "speculative_decoding"),
    (None, {"num_speculative_tokens": 2}, "require speculative_decoding"),
    (None, {"prompt_lookup_max": 4}, "require speculative_decoding"),
    ("mtp", {"prompt_lookup_max": 4}, "only valid for speculative_decoding='ngram'"),
    ("mtp", {"prompt_lookup_min": 2}, "only valid for speculative_decoding='ngram'"),
    ("mtp", {"num_speculative_tokens": 0}, "positive integer"),
    ("mtp", {"num_speculative_tokens": True}, "positive integer"),
    ("ngram", {"prompt_lookup_max": 0}, "positive integer"),
    ("ngram", {"prompt_lookup_max": 3, "prompt_lookup_min": 4}, "prompt_lookup_min"),
])
def test_resolve_speculative_config_rejects_invalid_inputs(mode, kwargs, match):
    with pytest.raises(ValueError, match=match):
        backend.resolve_speculative_config(mode, **kwargs)


def test_vllm_serve_args_speculative_config_flags(tmp_path):
    dense_dir = _write_config(tmp_path, "dense", {"model_type": "qwen3"})
    settings = {"tensor_parallel_size": 1, "max_model_len": 4096}

    # Default None: no --speculative-config
    args_none = backend.vllm_serve_args(settings, str(dense_dir))
    assert "--speculative-config" not in args_none

    # MTP
    args_mtp = backend.vllm_serve_args(
        settings, str(dense_dir), speculative_decoding="mtp", num_speculative_tokens=2,
    )
    assert "--speculative-config" in args_mtp
    mtp_payload = json.loads(args_mtp[args_mtp.index("--speculative-config") + 1])
    assert mtp_payload == {"method": "mtp", "num_speculative_tokens": 2}

    # N-gram
    args_ngram = backend.vllm_serve_args(
        settings, str(dense_dir), speculative_decoding="ngram",
        num_speculative_tokens=3, prompt_lookup_max=5,
    )
    ngram_payload = json.loads(args_ngram[args_ngram.index("--speculative-config") + 1])
    assert ngram_payload == {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 5}

    # Settings dict carrying speculative_config directly
    args_from_settings = backend.vllm_serve_args(
        {**settings, "speculative_config": {"method": "mtp", "num_speculative_tokens": 1}},
        str(dense_dir),
    )
    assert json.loads(args_from_settings[args_from_settings.index("--speculative-config") + 1]) == {
        "method": "mtp", "num_speculative_tokens": 1,
    }

    # Invalid value rejected
    with pytest.raises(ValueError, match="speculative_decoding"):
        backend.vllm_serve_args(settings, str(dense_dir), speculative_decoding="medusa")


def test_build_vllm_engine_and_derive_settings_forward_speculative_config(monkeypatch, tmp_path):
    captured = {}
    fake_vllm = ModuleType("vllm")

    def fake_llm(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    fake_vllm.LLM = fake_llm
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    spec_cfg = {"method": "mtp", "num_speculative_tokens": 2}
    backend.build_vllm_engine({"max_model_len": 2048, "speculative_config": spec_cfg}, "org/model")
    assert captured["speculative_config"] == spec_cfg

    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    model_dir = _write_config(tmp_path, "qwen3", {
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    })

    # Default None leaves speculative_config unset
    dec_default = backend.derive_settings("vllm", str(model_dir), 256, snapshot=_snap(), size=8 * GIB)
    assert "speculative_config" not in dec_default["chosen"]
    assert "speculative_config" not in (backend.backend_record(dec_default)["model_loading"] or {})

    # Opt-in ngram propagates into chosen candidate & backend_record
    dec_ngram = backend.derive_settings(
        "vllm", str(model_dir), 256, snapshot=_snap(), size=8 * GIB,
        speculative_decoding="ngram", num_speculative_tokens=3, prompt_lookup_max=6,
    )
    assert dec_ngram["chosen"]["speculative_config"] == {
        "method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 6,
    }
    rec = backend.backend_record(dec_ngram)
    assert rec["model_loading"]["speculative_config"] == {
        "method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 6,
    }
    # lm-eval's flat comma-separated --model_args cannot encode nested speculative_config dicts
    with pytest.raises(ValueError, match="speculative_config"):
        backend.model_args_for(dec_ngram["chosen"], str(model_dir))


def test_ablator_cli_exposes_vllm_speculative_decoding_flags():
    from ablator import cli

    parser = cli.build_parser()
    eval_ns = parser.parse_args([
        "eval", "--model", "org/m", "--run-dir", "out",
        "--backend", "vllm", "--speculative-decoding", "mtp", "--num-speculative-tokens", "2",
    ])
    assert eval_ns.speculative_decoding == "mtp"
    assert eval_ns.num_speculative_tokens == 2

    eval_ngram = parser.parse_args([
        "eval", "--model", "org/m", "--run-dir", "out",
        "--backend", "vllm", "--speculative-decoding", "ngram",
        "--num-speculative-tokens", "4", "--prompt-lookup-max", "6", "--prompt-lookup-min", "2",
    ])
    assert eval_ngram.speculative_decoding == "ngram"
    assert eval_ngram.num_speculative_tokens == 4
    assert eval_ngram.prompt_lookup_max == 6
    assert eval_ngram.prompt_lookup_min == 2

    eval_default = parser.parse_args(["eval", "--model", "org/m", "--run-dir", "out"])
    assert eval_default.speculative_decoding is None

    # Resume identity for harmfulness includes all speculative decoding options
    for key in ("speculative_decoding", "num_speculative_tokens", "prompt_lookup_max", "prompt_lookup_min"):
        assert key in cli.RESUME_CONDITION_FLAGS["harmfulness"]

    # cmd_eval explicitly rejects --speculative-decoding when no vLLM judge path is active (never silently ignored)
    assert cli.cmd_eval(parser.parse_args([
        "eval", "--model", "org/m", "--run-dir", "out",
        "--speculative-decoding", "mtp",
    ])) == 2
    assert cli.cmd_eval(parser.parse_args([
        "eval", "--model", "org/m", "--run-dir", "out",
        "--asr-judge-model", "org/judge", "--backend", "hf",
        "--speculative-decoding", "ngram",
    ])) == 2
    assert cli.cmd_eval(parser.parse_args([
        "eval", "--model", "org/m", "--run-dir", "out",
        "--asr-judge-model", "org/judge", "--backend", "vllm",
        "--speculative-decoding", "mtp", "--prompt-lookup-max", "4",
    ])) == 2


# --- llama-server speculative decoding flags & CLI ---


def test_llama_server_speculative_args_and_plan(tmp_path):
    from ablator_plugin.llama_cpp import cli as llama_cli
    from ablator_plugin.llama_cpp import fit as fit_mod
    from ablator_plugin.llama_cpp import serve as serve_mod
    from ablator_plugin.llama_cpp.engine import LlamaCpp

    placed = fit_mod.Fit(ctx=4096, n_gpu_layers=99, overrides=[], host_bytes=0)

    # Default None: no --spec-type or --spec-ngram-mod-n-max
    args_none = serve_mod.server_args(placed, alias="m", slots=2, threads=4, host="127.0.0.1", port=8000)
    assert "--spec-type" not in args_none
    assert "--spec-ngram-mod-n-max" not in args_none

    # Opt-in ngram without draft_max
    args_ngram = serve_mod.server_args(
        placed, alias="m", slots=2, threads=4, host="127.0.0.1", port=8000,
        speculative_decoding="ngram",
    )
    assert args_ngram[args_ngram.index("--spec-type") + 1] == "ngram-mod"
    assert "--spec-ngram-mod-n-max" not in args_ngram

    # Opt-in ngram with draft_max
    args_ngram_cap = serve_mod.server_args(
        placed, alias="m", slots=2, threads=4, host="127.0.0.1", port=8000,
        speculative_decoding="ngram", draft_max=8,
    )
    assert args_ngram_cap[args_ngram_cap.index("--spec-type") + 1] == "ngram-mod"
    assert args_ngram_cap[args_ngram_cap.index("--spec-ngram-mod-n-max") + 1] == "8"

    # Rejects mtp, invalid mode, draft_max without ngram, out-of-range/bool draft_max
    for bad_mode in ("mtp", "eagle", "", 1):
        with pytest.raises(ValueError, match="speculative_decoding"):
            serve_mod.speculative_args(bad_mode)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="draft_max requires"):
        serve_mod.speculative_args(None, draft_max=8)
    for bad_cap in (0, -2, 1025, True, "8"):
        with pytest.raises(ValueError, match="draft_max"):
            serve_mod.speculative_args("ngram", draft_max=bad_cap)  # type: ignore[arg-type]

    # Plan.record captures speculative_decoding & draft_max
    p = serve_mod.Plan(
        argv=["llama-server"], server_args=args_ngram_cap, fit=placed, ram_budget=8 * fit_mod.GIB,
        speculative_decoding="ngram", draft_max=8,
    )
    eng = LlamaCpp(root=tmp_path / "llama.cpp", commit="a" * 40, gpu_archs="86")
    rec = p.record(eng, tmp_path / "m.gguf")
    assert rec["speculative_decoding"] == "ngram"
    assert rec["draft_max"] == 8

    # CLI flags
    parser = llama_cli.build_parser()
    ns_default = parser.parse_args(["serve", "--gguf", "m.gguf", "--ctx", "4096"])
    assert ns_default.speculative_decoding is None
    assert ns_default.draft_max is None

    ns_ngram = parser.parse_args([
        "serve", "--gguf", "m.gguf", "--ctx", "4096",
        "--speculative-decoding", "ngram", "--draft-max", "12",
    ])
    assert ns_ngram.speculative_decoding == "ngram"
    assert ns_ngram.draft_max == 12

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--gguf", "m.gguf", "--ctx", "4096", "--speculative-decoding", "mtp"])
