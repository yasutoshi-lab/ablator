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
    trial_adapter_dir, reuse_trials_from, *_server_record, *_server_audit) must never be restored from manifest,
    and `--trust-remote-code` / `--llama-cpp` work only when explicitly opted in on `ablator reproduce`."""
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

    # 1. Without --trust-remote-code / --llama-cpp (even if ABULATOR_TRUST_REMOTE_CODE=1 in env!):
    #    fail-closed: trust_remote_code is False everywhere and all untrusted host flags stay at defaults.
    monkeypatch.setenv(provenance_mod.TRUST_REMOTE_CODE_ENV, "1")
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

    # 2. Explicit opt-in on `ablator reproduce --trust-remote-code --llama-cpp /trusted/llama.cpp`:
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

    # 2. Standalone `convert-gguf` (after `edit --save`, no `export` event) still sets gguf=True and levels:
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
