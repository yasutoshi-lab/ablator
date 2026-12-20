"""Deterministic CPU unit tests for vLLM deterministic audit preset, VLM --language-model-only,
VLLM_BATCH_INVARIANT=1 GDN guard, and prefix-cache thrashing admission cap n* (issue #1163)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ablator import backend, serve
from ablator import manifest as manifest_mod
from ablator.cli import main


def _make_local_base_run(tmp_path: Path, config_dict: dict) -> tuple[Path, Path]:
    weights = tmp_path / "base_model"
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    (weights / "model.safetensors").write_bytes(b"fake-weights")
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_mod.write(run_dir, {
        "model": str(weights),
        "provenance": {
            "source": str(weights),
            "resolved_revision": "local",
            "dtype": "bfloat16",
        },
        "events": [],
    })
    return run_dir, weights


class _FakeProc:
    def __init__(self, pid: int = 4242):
        self.pid = pid
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.terminated = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode or 0


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeOpener:
    def __init__(self, payload: dict, status: int = 200):
        self.payload = payload
        self.status = status
        self.requests: list = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        return _FakeResponse(self.payload, status=self.status)


def test_deterministic_audit_preset_sets_required_flags_and_launch_parameters(tmp_path, monkeypatch):
    run_dir, _ = _make_local_base_run(tmp_path, {"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)

    plan = serve.build_plan(
        run_dir, "base", require_vllm=False, deterministic_audit=True,
        extra_args=[
            "--max-model-len", "32768",
            "--max-num-seqs", "16",
            "--max-num-batched-tokens", "8192",
            "--gpu-memory-utilization", "0.9",
        ],
    )
    assert "--no-enable-flashinfer-autotune" in plan.server_args
    assert "--no-enable-prefix-caching" in plan.server_args
    assert "--kv-cache-dtype" in plan.server_args
    assert plan.server_args[plan.server_args.index("--kv-cache-dtype") + 1] == "bfloat16"
    assert "--seed" in plan.server_args
    assert plan.server_args[plan.server_args.index("--seed") + 1] == "0"

    rec = plan.record()
    assert rec["deterministic_audit"] is True
    lp = rec["launch_parameters"]
    assert lp["max_model_len"] == 32768
    assert lp["max_num_seqs"] == 16
    assert lp["max_num_batched_tokens"] == 8192
    assert lp["gpu_memory_utilization"] == pytest.approx(0.9)
    assert lp["kv_cache_dtype"] == "bfloat16"
    assert lp["seed"] == 0


@pytest.mark.parametrize("bad_extra, match", [
    (["--enable-prefix-caching"], "refuses --enable-prefix-caching"),
    (["--enable-flashinfer-autotune"], "refuses --enable-flashinfer-autotune"),
    (["--kv-cache-dtype", "fp16"], "enforces --kv-cache-dtype bfloat16"),
    (["--kv-cache-dtype", "fp8_per_token_head"], "enforces --kv-cache-dtype bfloat16"),
    (["--seed", "42"], "enforces --seed 0"),
    (["--speculative-config", '{"method":"mtp"}'], "disables speculative decoding"),
])
def test_deterministic_audit_refuses_conflicting_flags(tmp_path, monkeypatch, bad_extra, match):
    run_dir, _ = _make_local_base_run(tmp_path, {"model_type": "llama"})
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)
    with pytest.raises(ValueError, match=match):
        serve.build_plan(run_dir, "base", require_vllm=False, deterministic_audit=True, extra_args=bad_extra)


def test_smoke_check_vllm_passes_on_valid_output_and_rejects_nan_or_empty():
    ok_opener = _FakeOpener({
        "choices": [{"text": " world", "logprobs": {"token_logprobs": [-0.5, -0.2]}}]
    })
    res = serve.smoke_check_vllm("http://127.0.0.1:8000/v1", "m", opener=ok_opener)
    assert res["ok"] is True
    assert res["has_nonfinite_logprobs"] is False
    assert "world" in res["output_preview"]

    nan_opener = _FakeOpener({
        "choices": [{"text": " world", "logprobs": {"token_logprobs": [float("nan")]}}]
    })
    with pytest.raises(ValueError, match="non-finite"):
        serve.smoke_check_vllm("http://127.0.0.1:8000/v1", "m", opener=nan_opener)

    empty_opener = _FakeOpener({"choices": [{"text": "   "}]})
    with pytest.raises(ValueError, match="empty output"):
        serve.smoke_check_vllm("http://127.0.0.1:8000/v1", "m", opener=empty_opener)


def test_launch_and_verify_runs_smoke_check_in_audit_mode_and_stops_on_failure(tmp_path, monkeypatch):
    run_dir, weights = _make_local_base_run(tmp_path, {"model_type": "llama"})
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)
    plan = serve.build_plan(run_dir, "base", require_vllm=False, deterministic_audit=True, port=18123)

    proc = _FakeProc()
    models_reply = [{"id": str(weights), "root": str(weights)}]

    # Success path
    _, rec = serve.launch_and_verify(
        plan,
        log=tmp_path / "vllm.log",
        popen=lambda argv, **kw: proc,
        fetch_models=lambda ep: models_reply,
        fetch_version=lambda ep: "0.35.0",
        is_free=lambda h, p: True,
        lock_dir=tmp_path / "locks",
        started_at=lambda pid: 123,
        owns_socket=lambda pid, h, p: True,
        echo=lambda s: None,
        smoke_probe=lambda ep, mid: {"ok": True, "prompt": "Hello", "output_preview": "Hi", "has_nonfinite_logprobs": False},
    )
    assert rec["smoke_check"]["ok"] is True

    # Failure path terminates process
    proc2 = _FakeProc()

    def failing_smoke(ep, mid):
        raise ValueError("NaN detected")

    with pytest.raises(RuntimeError, match="post-startup smoke inference check failed"):
        serve.launch_and_verify(
            plan,
            log=tmp_path / "vllm2.log",
            popen=lambda argv, **kw: proc2,
            fetch_models=lambda ep: models_reply,
            fetch_version=lambda ep: "0.35.0",
            is_free=lambda h, p: True,
            lock_dir=tmp_path / "locks",
            started_at=lambda pid: 123,
            owns_socket=lambda pid, h, p: True,
            echo=lambda s: None,
            smoke_probe=failing_smoke,
        )
    assert proc2.terminated is True


def test_vlm_language_model_only_recommendation_and_passthrough(tmp_path, monkeypatch):
    vlm_cfg = {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "vision_config": {"hidden_size": 1152},
    }
    run_dir, _ = _make_local_base_run(tmp_path, vlm_cfg)
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)

    plan_rec = serve.build_plan(run_dir, "base", require_vllm=False)
    assert plan_rec.vlm_recommendation is not None
    assert "--language-model-only" in plan_rec.vlm_recommendation
    assert plan_rec.record()["vlm_recommendation"] == plan_rec.vlm_recommendation

    plan_opt = serve.build_plan(run_dir, "base", require_vllm=False, language_model_only=True)
    assert "--language-model-only" in plan_opt.server_args
    assert plan_opt.vlm_recommendation is None
    assert plan_opt.record()["launch_parameters"]["language_model_only"] is True


def test_batch_invariant_allowed_on_moe_and_rejected_on_gdn(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)

    moe_dir, _ = _make_local_base_run(tmp_path / "moe", {
        "model_type": "gemma4", "architectures": ["Gemma4ForCausalLM"], "num_experts": 128,
    })
    plan = serve.build_plan(moe_dir, "base", require_vllm=False, batch_invariant=True)
    assert plan.env.get("VLLM_BATCH_INVARIANT") == "1"
    assert plan.record()["batch_invariant"]["enabled"] is True

    gdn_dir, _ = _make_local_base_run(tmp_path / "gdn", {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForCausalLM"],
        "layer_types": ["linear_attention", "full_attention"],
    })
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT=1"):
        serve.build_plan(gdn_dir, "base", require_vllm=False, batch_invariant=True)


def test_prefix_cache_session_cap_physical_and_calibrated_and_enforced(tmp_path, monkeypatch):
    # Physical bound: (n - 1) * L_max + L_post <= M
    # M = 100_000, L_max = 16_384, L_post = 8_192 -> 1 + floor((100000 - 8192) / 16384) = 1 + 5 = 6
    cap = backend.compute_prefix_cache_session_cap(100_000, 16_384, l_post=8_192, n_replicas=2)
    assert cap["n_star_physical"] == 6
    assert cap["n_cap_per_replica"] == 6
    assert cap["n_cap_total"] == 12
    assert cap["fits_single_session"] is True

    # Closed-loop 95% peak-throughput calibration:
    # Peak is 400 at n=8; 95% threshold is 380; n=4 hits 385 >= 380, n=16 collapses to 120 (thrashing).
    cap_cal = backend.compute_prefix_cache_session_cap(
        100_000, 16_384, l_post=8_192,
        sweep_points=[(1, 110.0), (2, 210.0), (4, 385.0), (8, 400.0), (16, 120.0)],
    )
    assert cap_cal["calibration"]["n_cap"] == 4
    assert cap_cal["n_cap_per_replica"] == 4
    assert cap_cal["limiting_bound"] == "calibrated_sweep"

    # Per-replica enforcement: clamp vs refuse
    clamped_n, rec_c = backend.enforce_prefix_cache_concurrency(16, cap_cal, mode="clamp")
    assert clamped_n == 4 and rec_c["clamped"] is True
    with pytest.raises(ValueError, match="prefix-cache thrashing cap"):
        backend.enforce_prefix_cache_concurrency(16, cap_cal, mode="refuse")

    # Integration in serve.build_plan: clamps --max-num-seqs per replica and records guard
    run_dir, _ = _make_local_base_run(tmp_path, {"model_type": "llama"})
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)
    plan = serve.build_plan(
        run_dir, "base", require_vllm=False,
        extra_args=["--max-model-len", "16384", "--max-num-seqs", "32"],
        prefix_cache_kv_tokens=100_000,
        prefix_cache_l_post=8_192,
        prefix_cache_replicas=2,
        prefix_cache_cap_mode="clamp",
    )
    assert plan.server_args[plan.server_args.index("--max-num-seqs") + 1] == "6"
    guard = plan.record()["prefix_cache_thrashing_guard"]
    assert guard["clamped"] is True
    assert guard["effective_per_replica"] == 6
    assert guard["n_cap_total"] == 12


def test_cli_serve_dry_run_supports_issue_1163_flags(tmp_path, capsys, monkeypatch):
    run_dir, _ = _make_local_base_run(tmp_path, {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "vision_config": {"hidden_size": 1152},
    })
    monkeypatch.setattr(serve, "vllm_command_supports_flashinfer_autotune", lambda cmd, is_local_env: True)
    rc = main([
        "serve", "--run-dir", str(run_dir), "--side", "base", "--dry-run",
        "--deterministic-audit", "--language-model-only", "--batch-invariant",
        "--vllm-args", "--max-model-len 16384 --max-num-seqs 32",
        "--prefix-cache-kv-tokens", "100000", "--prefix-cache-l-post", "8192",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--no-enable-flashinfer-autotune" in out
    assert "--no-enable-prefix-caching" in out
    assert "--kv-cache-dtype bfloat16" in out
    assert "--seed 0" in out
    assert "--language-model-only" in out
    assert '"VLLM_BATCH_INVARIANT": "1"' in out
