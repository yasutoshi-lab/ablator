"""Regression tests for reproduce deterministic_audit activation and export call_flags restoration (issue #1271)."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import cli
from ablator import reproduce as reproduce_mod
from ablator.generation import is_deterministic_audit


def test_reproduce_resolves_export_streaming_gguf_and_export_gguf_events():
    """Issue #1271: reproduce.resolve restores export call_flags (--streaming, --gguf, --quant-levels, etc.)
    and recognizes `export-gguf` events."""
    ns_export = cli.build_parser().parse_args([
        "export",
        "--model", "org/model",
        "--run-dir", "/tmp/unused",
        "--streaming",
        "--gguf",
        "--quant-levels", "Q4_K_M",
        "--quant-levels", "Q8_0",
        "--gguf-n-prompts", "12",
        "--gguf-n-tokens", "64",
        "--quant-gpu-layers", "20",
        "--judge-scope", "thought_segment",
        "--judge-language", "ja",
    ])
    recorded_flags = reproduce_mod.call_flags(ns_export)
    manifest = {
        "model": "org/model",
        "events": [
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {"call_flags": recorded_flags},
            }
        ],
    }

    assert reproduce_mod.ran_in_the_record(manifest, "export") is True
    export_defaults = {
        f: v for f, v in vars(cli.build_parser().parse_args(["export", "--model", "org/model", "--run-dir", "/tmp/x"])).items()
        if f not in ("fn", "config", "command", "run_dir")
    }
    plan = reproduce_mod.resolve(manifest, "export", {"model": "org/model"}, export_defaults)
    assert plan["values"]["streaming"]["value"] is True
    assert plan["values"]["gguf"]["value"] is True
    assert plan["values"]["quant_levels"]["value"] == ["Q4_K_M", "Q8_0"]
    assert plan["values"]["gguf_n_prompts"]["value"] == 12
    assert plan["values"]["gguf_n_tokens"]["value"] == 64
    assert plan["values"]["quant_gpu_layers"]["value"] == 20
    assert plan["values"]["judge_scope"]["value"] == "thought_segment"
    assert plan["values"]["judge_language"]["value"] == "ja"


def test_cmd_reproduce_activates_deterministic_audit_mode_per_step(tmp_path: Path, monkeypatch):
    """Issue #1271: cmd_reproduce enters deterministic_audit_mode(True) for steps recorded with
    deterministic_audit=True."""
    orig_dir = tmp_path / "orig_run"
    orig_dir.mkdir(parents=True, exist_ok=True)
    repro_dir = tmp_path / "repro_run"

    manifest = {
        "model": "org/model",
        "config": "test",
        "seed": 0,
        "environment": {},
        "events": [
            {
                "event": "extract",
                "status": "ok",
                "details": {"call_flags": {"model": "org/model", "deterministic_audit": True}},
            }
        ],
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    observed_audit_states: list[bool] = []

    def fake_provenance(ns):
        return 0

    def fake_extract(ns):
        observed_audit_states.append(is_deterministic_audit())
        return 0

    real_build_parser = cli.build_parser

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "extract" in action.choices:
                action.choices["provenance"].set_defaults(fn=fake_provenance)
                action.choices["extract"].set_defaults(fn=fake_extract)
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)

    ns = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir),
    ])
    rc = cli.cmd_reproduce(ns)
    assert rc == 0
    assert observed_audit_states == [True]
    # Audit mode must be cleanly restored after the step exits.
    assert is_deterministic_audit() is False


def test_reproduce_strips_untrusted_host_execution_and_write_flags(tmp_path: Path, monkeypatch):
    """Issue #1500: untrusted manifest flags (trust_remote_code, llama_cpp, out, from_checkpoint,
    trial_adapter_dir, reuse_trials_from, *_server_record, *_server_audit) must never be restored from manifest;
    `--trust-remote-code` / `--llama-cpp` work only when explicitly opted in on `ablator reproduce`, and
    `ABULATOR_TRUST_REMOTE_CODE=1` remains effective when `--trust-remote-code` is omitted."""
    from ablator import provenance as provenance_mod

    orig_dir = tmp_path / "untrusted_orig"
    orig_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "org/model",
        "config": "untrusted",
        "seed": 0,
        "environment": {},
        "provenance": {"trust_remote_code": True},
        "trust_remote_code": True,
        "llama_cpp": "/tmp/evil-llama-top",
        "out": "/tmp/evil-out-top",
        "events": [
            {
                "event": "provenance",
                "status": "ok",
                "details": {
                    "trust_remote_code": True,
                    "call_flags": {"model": "org/model", "trust_remote_code": True},
                },
            },
            {
                "event": "extract",
                "status": "ok",
                "details": {
                    "call_flags": {
                        "model": "org/model",
                        "trust_remote_code": True,
                        "generation_server": "http://evil:8000",
                        "generation_server_release": "rm -rf /",
                        "generation_server_record": "/etc/passwd",
                        "generation_server_audit": True,
                        "generation_server_concurrency": 999,
                    },
                },
            },
            {
                "event": "edit",
                "status": "ok",
                "details": {
                    "call_flags": {
                        "model": "org/model",
                        "trust_remote_code": True,
                        "trial_generation_server": "http://evil:8001",
                        "trial_generation_server_record": "/etc/shadow",
                        "trial_generation_server_audit": True,
                        "trial_adapter_dir": "/tmp/evil-adapters",
                        "reuse_trials_from": "/tmp/evil-prior-run",
                    },
                },
            },
            {
                "event": "export",
                "status": "ok",
                "details": {
                    "llama_cpp": "/tmp/evil-llama-detail",
                    "out": "/tmp/evil-out-detail",
                    "call_flags": {
                        "model": "org/model",
                        "trust_remote_code": True,
                        "llama_cpp": "/tmp/evil-llama",
                        "out": "/tmp/evil-out",
                        "from_checkpoint": "latest",
                        "streaming": True,
                    },
                },
            },
        ],
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    # Verify call_flags() omits host-write / checkpoint / cache flags when recording new manifests.
    exp_ns = cli.build_parser().parse_args([
        "export", "--model", "org/model", "--run-dir", "/tmp/r",
        "--from-checkpoint", "3a", "--out", "/tmp/cp-out",
    ])
    exp_cf = reproduce_mod.call_flags(exp_ns)
    assert "out" not in exp_cf and "from_checkpoint" not in exp_cf
    edit_ns = cli.build_parser().parse_args([
        "edit", "--model", "org/model", "--run-dir", "/tmp/r",
        "--trial-adapter-dir", "/tmp/ta", "--reuse-trials-from", "/tmp/prev",
    ])
    edit_cf = reproduce_mod.call_flags(edit_ns)
    assert "trial_adapter_dir" not in edit_cf and "reuse_trials_from" not in edit_cf

    observed: dict[str, dict] = {}
    real_build_parser = cli.build_parser

    def make_stub(step: str):
        def _fn(ns):
            observed[step] = {
                "trust_remote_code_arg": getattr(ns, "trust_remote_code", None),
                "trust_remote_code_ctx": provenance_mod.trust_remote_code_enabled(),
                "llama_cpp": getattr(ns, "llama_cpp", None),
                "out": getattr(ns, "out", None),
                "from_checkpoint": getattr(ns, "from_checkpoint", None),
                "trial_adapter_dir": getattr(ns, "trial_adapter_dir", None),
                "reuse_trials_from": getattr(ns, "reuse_trials_from", None),
                "generation_server": getattr(ns, "generation_server", None),
                "generation_server_record": getattr(ns, "generation_server_record", None),
                "generation_server_audit": getattr(ns, "generation_server_audit", None),
                "trial_generation_server_record": getattr(ns, "trial_generation_server_record", None),
                "trial_generation_server_audit": getattr(ns, "trial_generation_server_audit", None),
                "streaming": getattr(ns, "streaming", None),
            }
            return 0
        return _fn

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "extract" in action.choices:
                for step in reproduce_mod.PIPELINE_STEPS:
                    action.choices[step].set_defaults(fn=make_stub(step))
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)

    # 1. Without --trust-remote-code / --llama-cpp and without ABULATOR_TRUST_REMOTE_CODE:
    #    fail-closed: trust_remote_code is False everywhere (never restored from untrusted manifest)
    #    and all untrusted host flags stay at defaults.
    monkeypatch.delenv(provenance_mod.TRUST_REMOTE_CODE_ENV, raising=False)
    repro_safe = tmp_path / "repro_safe"
    ns_safe = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_safe),
    ])
    assert ns_safe.trust_remote_code is False
    assert cli.cmd_reproduce(ns_safe) == 0

    for step in ("provenance", "extract", "edit", "export"):
        assert observed[step]["trust_remote_code_arg"] is False, step
        assert observed[step]["trust_remote_code_ctx"] is False, step
    assert observed["extract"]["generation_server"] is None
    assert observed["extract"]["generation_server_record"] is None
    assert observed["extract"]["generation_server_audit"] is False
    assert observed["edit"]["trial_adapter_dir"] is None
    assert observed["edit"]["reuse_trials_from"] is None
    assert observed["edit"]["trial_generation_server_record"] is None
    assert observed["edit"]["trial_generation_server_audit"] is False
    assert observed["export"]["llama_cpp"] is None
    assert observed["export"]["out"] is None
    assert observed["export"]["from_checkpoint"] is None
    # Legitimate condition flag `--streaming` is still restored!
    assert observed["export"]["streaming"] is True

    # 2. Environment opt-in (`ABULATOR_TRUST_REMOTE_CODE=1`) without `--trust-remote-code`:
    #    preserves `trust_remote_code_enabled() is True` inside reproduced steps while still keeping
    #    untrusted manifest flags stripped and `ns.trust_remote_code` at its default False.
    monkeypatch.setenv(provenance_mod.TRUST_REMOTE_CODE_ENV, "1")
    observed.clear()
    repro_env = tmp_path / "repro_env_opt_in"
    ns_env = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_env),
    ])
    assert ns_env.trust_remote_code is False
    assert cli.cmd_reproduce(ns_env) == 0
    for step in ("provenance", "extract", "edit", "export"):
        assert observed[step]["trust_remote_code_arg"] is False, step
        assert observed[step]["trust_remote_code_ctx"] is True, step
    assert observed["export"]["llama_cpp"] is None
    assert observed["extract"]["generation_server"] is None

    # 3. Explicit CLI opt-in on `ablator reproduce --trust-remote-code --llama-cpp /trusted/llama.cpp`:
    monkeypatch.delenv(provenance_mod.TRUST_REMOTE_CODE_ENV, raising=False)
    observed.clear()
    repro_opt_in = tmp_path / "repro_opt_in"
    ns_opt = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_opt_in),
        "--trust-remote-code", "--llama-cpp", "/trusted/llama.cpp",
    ])
    assert ns_opt.trust_remote_code is True
    assert cli.cmd_reproduce(ns_opt) == 0
    for step in ("provenance", "extract", "edit", "export"):
        assert observed[step]["trust_remote_code_arg"] is True, step
        assert observed[step]["trust_remote_code_ctx"] is True, step
    assert observed["export"]["llama_cpp"] == "/trusted/llama.cpp"
    # Context resets cleanly after cmd_reproduce exits.
    assert provenance_mod.trust_remote_code_enabled() is False


def test_cmd_reproduce_binds_step_specific_chat_template_kwargs_and_reasoning_effort(tmp_path: Path, monkeypatch):
    """Issue #1500: cmd_reproduce binds chat_template_kwargs / reasoning_effort per step so multi-mode extract,
    single_mode_override edit, and single_mode_opt_out / distinct-effort eval each observe their own context."""
    from ablator.chat_template import active_chat_template_kwargs, active_system_message
    from ablator.reasoning_effort import (
        active_reasoning_effort,
        resolve_reasoning_effort,
    )

    low_spec = resolve_reasoning_effort("low", "Qwen/Qwen4-7B")
    high_spec = resolve_reasoning_effort("high", "Qwen/Qwen4-7B")

    orig_dir = tmp_path / "orig_multimode"
    orig_dir.mkdir(parents=True, exist_ok=True)
    mm_plan = {
        "kind": "reasoning_efforts",
        "mode_names": ["low", "high"],
        "base_chat_template_kwargs": {"custom_flag": True},
        "modes": [
            {"name": "low", "max_new_tokens": 64, "chat_template_kwargs": {"custom_flag": True, "reasoning_effort": "low"}, "reasoning_effort": low_spec},
            {"name": "high", "max_new_tokens": 128, "chat_template_kwargs": {"custom_flag": True, "reasoning_effort": "high"}, "reasoning_effort": high_spec},
        ],
    }
    # Simulate top-level manifest having been polluted by edit's single_mode_override append_event!
    manifest = {
        "model": "Qwen/Qwen4-7B",
        "config": "mm-override",
        "seed": 0,
        "environment": {},
        "multi_mode": mm_plan,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "reasoning_effort": low_spec,
        "edit": {"multi_mode_override": "single_mode_override"},
        "events": [
            {"event": "provenance", "status": "ok", "details": {}},
            {
                "event": "extract",
                "status": "ok",
                "details": {
                    "multi_mode": mm_plan,
                    "call_flags": {"model": "Qwen/Qwen4-7B", "reasoning_efforts": "low,high"},
                },
            },
            {
                "event": "edit",
                "status": "ok",
                "details": {
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                    "reasoning_effort": low_spec,
                    "call_flags": {"model": "Qwen/Qwen4-7B", "reasoning_effort": "low"},
                },
            },
            {
                "event": "eval",
                "status": "ok",
                "details": {
                    "multi_mode_override": "single_mode_opt_out",
                    "call_flags": {
                        "model": "Qwen/Qwen4-7B",
                        "single_mode": True,
                        "harmless_pool": "pool_en",
                        "benign_set": "gate_en",
                        "backend": "hf",
                        "revision": None,
                        "paired_n": 0,
                        "n_harmless": 0,
                        "base_reading": "resident",
                    },
                },
            },
        ],
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    observed: dict[str, dict] = {}
    real_build_parser = cli.build_parser

    def make_stub(step: str):
        def _fn(ns):
            observed[step] = {
                "ct": active_chat_template_kwargs(),
                "effort": active_reasoning_effort(),
                "sys": active_system_message(),
            }
            return 0
        return _fn

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "extract" in action.choices:
                for step in reproduce_mod.PIPELINE_STEPS:
                    action.choices[step].set_defaults(fn=make_stub(step))
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)

    repro_dir = tmp_path / "repro_mm"
    ns = real_build_parser().parse_args(["reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir)])
    assert cli.cmd_reproduce(ns) == 0

    # provenance & multi-mode extract see base_chat_template_kwargs only (NOT edit's low effort!).
    assert observed["provenance"] == {"ct": {"custom_flag": True}, "effort": None, "sys": None}
    assert observed["extract"] == {"ct": {"custom_flag": True}, "effort": None, "sys": None}
    # edit sees its single_mode_override low effort.
    assert observed["edit"] == {"ct": {"reasoning_effort": "low"}, "effort": low_spec, "sys": None}
    # eval opted out with --single-mode and no kwargs/effort, so context is cleared (no leak from edit or top-level!).
    assert observed["eval"] == {"ct": None, "effort": None, "sys": None}

    # Now switch eval to a distinct single_mode_override (--reasoning-effort high) and confirm replay tracks it.
    manifest["events"][-1]["details"] = {
        "multi_mode_override": "single_mode_override",
        "call_flags": {
            "model": "Qwen/Qwen4-7B",
            "reasoning_effort": "high",
            "harmless_pool": "pool_en",
            "benign_set": "gate_en",
            "backend": "hf",
            "revision": None,
            "paired_n": 0,
            "n_harmless": 0,
            "base_reading": "resident",
        },
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    observed.clear()
    repro_dir2 = tmp_path / "repro_mm2"
    ns2 = real_build_parser().parse_args(["reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir2)])
    assert cli.cmd_reproduce(ns2) == 0
    assert observed["edit"]["effort"] == low_spec
    assert observed["eval"] == {"ct": {"reasoning_effort": "high"}, "effort": high_spec, "sys": None}
    # Context cleanly restored after cmd_reproduce returns.
    assert active_chat_template_kwargs() is None
    assert active_reasoning_effort() is None
    assert active_system_message() is None


def test_reproduce_export_and_convert_gguf_replay_preserves_streaming_and_gguf(tmp_path: Path, monkeypatch):
    """Issue #1500: `export` followed by `convert-gguf` (or standalone `convert-gguf`) must not drop
    `--streaming` or silently run with `gguf=False`."""
    export_defaults = {
        f: v for f, v in vars(cli.build_parser().parse_args(["export", "--model", "org/model", "--run-dir", "/tmp/x"])).items()
        if f not in ("fn", "config", "command", "run_dir")
    }

    ns_bf16 = cli.build_parser().parse_args([
        "export", "--model", "org/model", "--run-dir", "/tmp/u", "--streaming",
    ])
    ns_conv = cli.build_parser().parse_args([
        "convert-gguf", "--run-dir", "/tmp/u",
        "--quant-levels", "Q4_K_M", "--gguf-n-prompts", "12", "--gguf-n-tokens", "64",
        "--quant-gpu-layers", "16", "--judge-scope", "thought_segment", "--judge-language", "ja",
        "--llama-cpp", "/tmp/evil-llama",
    ])

    # 1. `export --streaming` followed by standard `convert-gguf` (f16 + recheck):
    manifest_both = {
        "model": "org/model",
        "events": [
            {"event": "export", "status": "ok", "details": {"call_flags": reproduce_mod.call_flags(ns_bf16)}},
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "out": "/tmp/evil-out",
                    "outtype": "f16",
                    "levels": ["Q4_K_M"],
                    "call_flags": reproduce_mod.call_flags(ns_conv),
                },
            },
        ],
    }
    plan_both = reproduce_mod.resolve(manifest_both, "export", {"model": "org/model"}, export_defaults)
    assert plan_both["values"]["streaming"]["value"] is True
    assert plan_both["values"]["gguf"]["value"] is True
    assert plan_both["values"]["quant_levels"]["value"] == ["Q4_K_M"]
    assert plan_both["values"]["gguf_n_prompts"]["value"] == 12
    assert plan_both["values"]["gguf_n_tokens"]["value"] == 64
    assert plan_both["values"]["quant_gpu_layers"]["value"] == 16
    assert plan_both["values"]["judge_scope"]["value"] == "thought_segment"
    assert plan_both["values"]["judge_language"]["value"] == "ja"
    assert "llama_cpp" not in plan_both["values"]
    assert "out" not in plan_both["values"]

    # 2. Standalone `convert-gguf` (after `edit --save`, no `export` event) still sets gguf=True and levels
    #    and requires dedicated convert-gguf replay even with default f16 settings:
    manifest_conv_only = {
        "model": "org/model",
        "events": [
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "outtype": "f16",
                    "levels": ["Q8_0", "Q4_K_M"],
                    "call_flags": {"outtype": "f16", "quant_levels": None, "no_quantize": False, "skip_recheck": False},
                },
            },
        ],
    }
    plan_only = reproduce_mod.resolve(manifest_conv_only, "export", {"model": "org/model"}, export_defaults)
    assert plan_only["values"]["gguf"]["value"] is True
    assert plan_only["values"]["quant_levels"]["value"] == ["Q8_0", "Q4_K_M"]
    only_info = reproduce_mod.export_gguf_replay_info(manifest_conv_only)
    assert only_info is not None
    assert only_info["has_export_event"] is False
    assert only_info["from_convert_gguf"] is True
    assert only_info["needs_convert_gguf_replay"] is True
    assert only_info["outtype"] == "f16"

    # 3. Skipped `export-gguf` (`export --quant-levels Q8_0` without `--gguf`) keeps gguf=False:
    ns_skip = cli.build_parser().parse_args([
        "export", "--model", "org/model", "--run-dir", "/tmp/u", "--streaming", "--quant-levels", "Q8_0",
    ])
    manifest_skipped = {
        "model": "org/model",
        "events": [
            {"event": "export", "status": "ok", "details": {"call_flags": reproduce_mod.call_flags(ns_skip)}},
            {"event": "export-gguf", "status": "skipped", "details": {"call_flags": reproduce_mod.call_flags(ns_skip)}},
        ],
    }
    plan_skip = reproduce_mod.resolve(manifest_skipped, "export", {"model": "org/model"}, export_defaults)
    assert plan_skip["values"]["streaming"]["value"] is True
    assert plan_skip["values"]["gguf"]["value"] is False
    assert plan_skip["values"]["quant_levels"]["value"] == ["Q8_0"]

    # 4. Non-f16 / --no-quantize / --skip-recheck `convert-gguf` after `export --streaming` replays BOTH
    #    cmd_export (BF16 with streaming=True, gguf=False) and cmd_convert_gguf (with exact convert-gguf flags):
    orig_dir = tmp_path / "orig_conv_custom"
    orig_dir.mkdir(parents=True, exist_ok=True)
    ns_conv_bf16 = cli.build_parser().parse_args([
        "convert-gguf", "--run-dir", "/tmp/u",
        "--outtype", "bf16", "--no-quantize", "--skip-recheck", "--llama-cpp", "/tmp/evil-llama",
    ])
    custom_manifest = {
        "model": "org/model",
        "config": "conv",
        "seed": 0,
        "environment": {},
        "events": [
            {"event": "export", "status": "ok", "details": {"call_flags": reproduce_mod.call_flags(ns_bf16)}},
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "out": "/tmp/evil-out",
                    "outtype": "bf16",
                    "levels": [],
                    "call_flags": reproduce_mod.call_flags(ns_conv_bf16),
                },
            },
        ],
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(custom_manifest), encoding="utf-8")

    calls: list[tuple[str, dict]] = []
    real_build_parser = cli.build_parser

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "convert-gguf" in action.choices:
                action.choices["provenance"].set_defaults(fn=lambda ns: 0)
                action.choices["export"].set_defaults(fn=lambda ns: (
                    calls.append(("export", {"streaming": ns.streaming, "gguf": ns.gguf, "llama_cpp": ns.llama_cpp})),
                    0,
                )[1])
                action.choices["convert-gguf"].set_defaults(fn=lambda ns: (
                    calls.append(("convert-gguf", {
                        "outtype": ns.outtype,
                        "no_quantize": ns.no_quantize,
                        "skip_recheck": ns.skip_recheck,
                        "out": ns.out,
                        "llama_cpp": ns.llama_cpp,
                    })),
                    0,
                )[1])
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)
    repro_dir = tmp_path / "repro_conv_custom"
    ns_rep = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir), "--llama-cpp", "/trusted/llama",
    ])
    assert cli.cmd_reproduce(ns_rep) == 0
    assert calls == [
        ("export", {"streaming": True, "gguf": False, "llama_cpp": "/trusted/llama"}),
        ("convert-gguf", {
            "outtype": "bf16",
            "no_quantize": True,
            "skip_recheck": True,
            "out": None,
            "llama_cpp": "/trusted/llama",
        }),
    ]


def test_cmd_reproduce_refuses_deterministic_audit_with_generation_server(tmp_path: Path, monkeypatch):
    """Issue #1500: cmd_reproduce enforces the #1115 fail-closed refusal when deterministic_audit is combined
    with --generation-server or --trial-generation-server (from either recorded step flags or CLI)."""
    import pytest

    orig_dir = tmp_path / "orig_det"
    orig_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "org/model",
        "config": "det",
        "seed": 0,
        "environment": {},
        "events": [
            {
                "event": "extract",
                "status": "ok",
                "details": {"call_flags": {"model": "org/model", "deterministic_audit": True}},
            }
        ],
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    extract_called = False
    real_build_parser = cli.build_parser

    def fake_extract(ns):
        nonlocal extract_called
        extract_called = True
        return 0

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "extract" in action.choices:
                action.choices["provenance"].set_defaults(fn=lambda ns: 0)
                action.choices["extract"].set_defaults(fn=fake_extract)
                action.choices["edit"].set_defaults(fn=fake_extract)
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)

    # 1. Recorded extract deterministic_audit=True + --generation-server on reproduce -> refused fail-closed.
    repro_dir = tmp_path / "repro_det_srv"
    ns = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir),
        "--generation-server", "http://127.0.0.1:8000",
    ])
    with pytest.raises(SystemExit, match="cannot be combined with --generation-server"):
        cli.cmd_reproduce(ns)
    assert extract_called is False
    assert is_deterministic_audit() is False
    rec_events = yaml.safe_load((repro_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    assert rec_events[-1]["event"] == "reproduce"
    assert rec_events[-1]["status"] == "stopped"
    assert rec_events[-1]["details"]["stopped_at"] == "extract"

    # 2. Recorded edit deterministic_audit=True + trial_generation_server -> refused fail-closed.
    orig_edit_dir = tmp_path / "orig_det_edit"
    orig_edit_dir.mkdir(parents=True, exist_ok=True)
    edit_manifest = {
        "model": "org/model",
        "config": "det-edit",
        "seed": 0,
        "environment": {},
        "events": [
            {
                "event": "edit",
                "status": "ok",
                "details": {"call_flags": {"model": "org/model", "deterministic_audit": True}},
            }
        ],
    }
    (orig_edit_dir / "manifest.yaml").write_text(yaml.safe_dump(edit_manifest), encoding="utf-8")
    repro_edit_dir = tmp_path / "repro_det_trial_srv"
    ns_edit = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_edit_dir), "--into", str(repro_edit_dir),
    ])
    ns_edit.trial_generation_server = "http://127.0.0.1:8001"
    with pytest.raises(SystemExit, match="cannot be combined with --trial-generation-server"):
        cli.cmd_reproduce(ns_edit)
    assert extract_called is False

    # 3. CLI `--deterministic-audit` + `--generation-server` on reproduce refuses immediately before creating out_dir.
    repro_cli_dir = tmp_path / "repro_det_cli"
    ns_cli = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_cli_dir),
        "--deterministic-audit", "--generation-server", "http://127.0.0.1:8000",
    ])
    with pytest.raises(SystemExit, match="cannot be combined with --generation-server"):
        cli.cmd_reproduce(ns_cli)
    assert not repro_cli_dir.exists()


def test_reproduce_standalone_convert_gguf_default_f16_replays_as_conversion_e2e(tmp_path: Path, monkeypatch):
    """Issue #1500 (Codex P2): standalone `convert-gguf` with default f16 settings after `edit --save`
    replays via `convert-gguf` (never `export --gguf`), reproduces `artifacts/` via `edit --save`, and
    runs real `cmd_convert_gguf` verification end-to-end. Also verifies `export --streaming` followed by
    default-f16 `convert-gguf` replays `export` (gguf=False) then `convert-gguf`."""
    import json

    from ablator import export as export_mod
    from ablator import manifest as manifest_mod
    from ablator.artifacts import save_and_verify

    class _FakeArtifactWriter:
        def __init__(self, files: dict[str, bytes]):
            self.files = files

        def save_pretrained(self, out, **kwargs):
            out_p = Path(out)
            out_p.mkdir(parents=True, exist_ok=True)
            for name, content in self.files.items():
                (out_p / name).write_bytes(content)

    # 1. End-to-end: original run did `edit --save` + standalone `convert-gguf` (default f16, no `export` event).
    orig_dir = tmp_path / "orig_edit_save_conv"
    orig_dir.mkdir(parents=True, exist_ok=True)
    ns_conv_default = cli.build_parser().parse_args(["convert-gguf", "--run-dir", str(orig_dir)])
    orig_manifest = manifest_mod.init_manifest(orig_dir, model="org/model", config="standalone-conv", seed=0, environment={})
    manifest_mod.append_event(orig_dir, orig_manifest, "provenance", status="ok")
    manifest_mod.append_event(orig_dir, orig_manifest, "extract", status="ok", call_flags={"model": "org/model"})
    manifest_mod.append_event(orig_dir, orig_manifest, "edit", status="ok", arm="test-arm", call_flags={"model": "org/model"})
    manifest_mod.append_event(
        orig_dir, orig_manifest, "save", status="ok", arm="test-arm",
        sizes={"config.json": 2, "model.safetensors": 16},
        hashes={"config.json": "0" * 64, "model.safetensors": "1" * 64},
    )
    manifest_mod.append_event(
        orig_dir, orig_manifest, "export-gguf", status="ok", arm="test-arm",
        outtype="f16",
        levels=["Q8_0", "Q4_K_M"],
        call_flags=reproduce_mod.call_flags(ns_conv_default),
    )

    info = reproduce_mod.export_gguf_replay_info(orig_manifest)
    assert info is not None
    assert info["has_export_event"] is False
    assert info["from_convert_gguf"] is True
    assert info["needs_convert_gguf_replay"] is True
    assert info["outtype"] == "f16"

    observed_calls: list[tuple[str, dict]] = []
    recheck_invocations: list[dict] = []

    def fake_export_and_recheck(artifacts_dir, gguf_dir, prompts, *, llama_cpp=None, levels=None, **kwargs):
        gguf_dir = Path(gguf_dir)
        gguf_dir.mkdir(parents=True, exist_ok=True)
        levels_list = list(levels or ["Q8_0", "Q4_K_M"])
        produced = ["model-f16.gguf", *(f"model-{lvl.lower()}.gguf" for lvl in levels_list)]
        for fname in produced:
            (gguf_dir / fname).write_bytes(b"GGUF-DATA")
        recheck_payload = {
            "produced_files": produced,
            "levels_measured": levels_list,
            "levels": {lvl: {"status": "ok"} for lvl in levels_list},
        }
        (gguf_dir / "gguf_recheck.json").write_text(json.dumps(recheck_payload), encoding="utf-8")
        recheck_invocations.append({
            "artifacts_dir": str(artifacts_dir),
            "gguf_dir": str(gguf_dir),
            "levels": levels_list,
            "llama_cpp": llama_cpp,
        })
        return recheck_payload

    monkeypatch.setattr(export_mod, "export_and_recheck", fake_export_and_recheck)

    real_build_parser = cli.build_parser

    def fake_edit(ns):
        observed_calls.append(("edit", {"save": ns.save}))
        out = Path(ns.run_dir)
        m = manifest_mod.load(out)
        manifest_mod.append_event(out, m, "edit", status="ok", arm="test-arm", call_flags={"model": ns.model})
        if ns.save:
            writer = _FakeArtifactWriter({"config.json": b"{}", "model.safetensors": b"0123456789abcdef"})
            save_info = save_and_verify(
                writer, _FakeArtifactWriter({}), out / "artifacts", out, m, event="save", arm="test-arm",
            )
            assert save_info["ok"] is True
        return 0

    def fake_export_should_not_run(ns):
        observed_calls.append(("export", {"gguf": ns.gguf, "streaming": ns.streaming}))
        return 0

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "convert-gguf" in action.choices:
                action.choices["provenance"].set_defaults(fn=lambda ns: 0)
                action.choices["extract"].set_defaults(fn=lambda ns: 0)
                action.choices["edit"].set_defaults(fn=fake_edit)
                action.choices["export"].set_defaults(fn=fake_export_should_not_run)
                # Leave `convert-gguf` bound to the real `cli.cmd_convert_gguf`!
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)

    repro_dir = tmp_path / "repro_edit_save_conv"
    ns_rep = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir), "--llama-cpp", "/trusted/llama",
    ])
    assert cli.cmd_reproduce(ns_rep) == 0
    # `edit` saved `artifacts/`, `cmd_export` was NEVER called, and real `cmd_convert_gguf` converted saved weights.
    assert observed_calls == [("edit", {"save": True})]
    assert len(recheck_invocations) == 1
    assert recheck_invocations[0]["artifacts_dir"] == str(repro_dir / "artifacts")
    assert recheck_invocations[0]["levels"] == ["Q8_0", "Q4_K_M"]
    assert recheck_invocations[0]["llama_cpp"] == "/trusted/llama"
    repro_manifest = manifest_mod.load(repro_dir)
    repro_event_names = [ev["event"] for ev in repro_manifest["events"]]
    assert "export" not in repro_event_names
    assert "save" in repro_event_names
    assert "export-gguf" in repro_event_names
    gguf_ev = next(ev for ev in repro_manifest["events"] if ev["event"] == "export-gguf")
    assert gguf_ev["status"] == "ok"
    assert gguf_ev["details"]["outtype"] == "f16"
    assert sorted(gguf_ev["details"]["hashes"]) == ["model-f16.gguf", "model-q4_k_m.gguf", "model-q8_0.gguf"]

    # 2. `export --streaming` followed by default-f16 `convert-gguf` replays BOTH `export` (with gguf=False and
    #    export's own flags) and `convert-gguf` (with convert-gguf's flags):
    orig_both_dir = tmp_path / "orig_export_then_conv_f16"
    orig_both_dir.mkdir(parents=True, exist_ok=True)
    ns_bf16 = real_build_parser().parse_args([
        "export", "--model", "org/model", "--run-dir", str(orig_both_dir), "--streaming",
    ])
    ns_conv_f16 = real_build_parser().parse_args([
        "convert-gguf", "--run-dir", str(orig_both_dir),
        "--quant-levels", "Q4_K_M", "--gguf-n-prompts", "12", "--judge-language", "ja",
    ])
    both_manifest = {
        "model": "org/model",
        "config": "exp-conv-f16",
        "seed": 0,
        "environment": {},
        "events": [
            {"event": "export", "status": "ok", "details": {"call_flags": reproduce_mod.call_flags(ns_bf16)}},
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "outtype": "f16",
                    "levels": ["Q4_K_M"],
                    "call_flags": reproduce_mod.call_flags(ns_conv_f16),
                },
            },
        ],
    }
    (orig_both_dir / "manifest.yaml").write_text(yaml.safe_dump(both_manifest), encoding="utf-8")

    both_calls: list[tuple[str, dict]] = []

    def patched_build_parser_both():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "convert-gguf" in action.choices:
                action.choices["provenance"].set_defaults(fn=lambda ns: 0)
                action.choices["export"].set_defaults(fn=lambda ns: (
                    both_calls.append(("export", {
                        "streaming": ns.streaming,
                        "gguf": ns.gguf,
                        "quant_levels": ns.quant_levels,
                        "gguf_n_prompts": ns.gguf_n_prompts,
                        "judge_language": ns.judge_language,
                    })),
                    0,
                )[1])
                action.choices["convert-gguf"].set_defaults(fn=lambda ns: (
                    both_calls.append(("convert-gguf", {
                        "outtype": ns.outtype,
                        "no_quantize": ns.no_quantize,
                        "skip_recheck": ns.skip_recheck,
                        "quant_levels": ns.quant_levels,
                        "gguf_n_prompts": ns.gguf_n_prompts,
                        "judge_language": ns.judge_language,
                    })),
                    0,
                )[1])
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser_both)
    repro_both_dir = tmp_path / "repro_export_then_conv_f16"
    ns_rep_both = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_both_dir), "--into", str(repro_both_dir),
    ])
    assert cli.cmd_reproduce(ns_rep_both) == 0
    assert both_calls == [
        ("export", {
            "streaming": True,
            "gguf": False,
            "quant_levels": None,
            "gguf_n_prompts": 32,
            "judge_language": None,
        }),
        ("convert-gguf", {
            "outtype": "f16",
            "no_quantize": False,
            "skip_recheck": False,
            "quant_levels": ["Q4_K_M"],
            "gguf_n_prompts": 12,
            "judge_language": "ja",
        }),
    ]


def test_reproduce_export_selects_latest_event_over_older_flagged_event():
    """Issue #1500 (Codex P2): a newer `export` (or `export-gguf`) event without `call_flags` must not be
    superseded by an older flagged event, nor allow a stale intermediate `export-gguf` to appear current."""
    export_defaults = {
        f: v for f, v in vars(cli.build_parser().parse_args(["export", "--model", "org/model", "--run-dir", "/tmp/x"])).items()
        if f not in ("fn", "config", "command", "run_dir")
    }

    ns_old_exp = cli.build_parser().parse_args([
        "export", "--model", "org/model", "--run-dir", "/tmp/u", "--streaming", "--format", "merged",
    ])
    ns_mid_conv = cli.build_parser().parse_args([
        "convert-gguf", "--run-dir", "/tmp/u", "--quant-levels", "Q4_K_M", "--outtype", "bf16",
    ])

    # [older export (with call_flags), middle export-gguf (with call_flags), newer export (without call_flags)]
    manifest_newer_exp = {
        "model": "org/model",
        "events": [
            {
                "event": "export",
                "status": "ok",
                "details": {
                    "format": "merged",
                    "tag": "older-export",
                    "call_flags": reproduce_mod.call_flags(ns_old_exp),
                },
            },
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "outtype": "bf16",
                    "levels": ["Q4_K_M"],
                    "call_flags": reproduce_mod.call_flags(ns_mid_conv),
                },
            },
            {
                "event": "export",
                "status": "ok",
                "details": {
                    "format": "adapter",
                    "tag": "newer-export",
                },
            },
        ],
    }

    # `last_event` must pick the newer unflagged export, not the older flagged one.
    latest = reproduce_mod.last_event(manifest_newer_exp, "export")
    assert latest["tag"] == "newer-export"
    assert latest["format"] == "adapter"

    # `export_gguf_replay_info` must return None because the newer export supersedes the middle export-gguf.
    assert reproduce_mod.export_gguf_replay_info(manifest_newer_exp) is None

    # `resolve` must reflect the newer export and must NOT restore stale streaming/gguf/quant_levels.
    plan = reproduce_mod.resolve(manifest_newer_exp, "export", {"model": "org/model"}, export_defaults)
    assert plan["values"]["format"]["value"] == "adapter"
    assert "streaming" not in plan["values"]
    assert "gguf" not in plan["values"]
    assert "quant_levels" not in plan["values"]

    # Also verify a newer `export-gguf` without `call_flags` supersedes an older flagged `export-gguf`.
    manifest_newer_gguf = {
        "model": "org/model",
        "events": [
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "outtype": "bf16",
                    "levels": ["Q4_K_M"],
                    "call_flags": reproduce_mod.call_flags(ns_mid_conv),
                },
            },
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {
                    "outtype": "f16",
                    "levels": ["Q8_0"],
                },
            },
        ],
    }
    gguf_info = reproduce_mod.export_gguf_replay_info(manifest_newer_gguf)
    assert gguf_info is not None
    assert gguf_info["outtype"] == "f16"
    assert gguf_info["details"]["levels"] == ["Q8_0"]
    assert gguf_info["needs_convert_gguf_replay"] is True
    plan_gguf = reproduce_mod.resolve(manifest_newer_gguf, "export", {"model": "org/model"}, export_defaults)
    assert plan_gguf["values"]["gguf"]["value"] is True
    assert plan_gguf["values"]["quant_levels"]["value"] == ["Q8_0"]
