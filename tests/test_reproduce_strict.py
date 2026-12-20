"""Tests for `ablator reproduce --strict` and difference reporting (issue #867).

All steps are stubbed in-process so no model is loaded.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ablator import environment
from ablator import manifest as manifest_mod
from ablator import reproduce as reproduce_mod
from ablator.cli import main

BASE_ENV = {
    "torch": "2.6.0",
    "torch_cuda": "not-built-with-cuda",
    "cuda_available": False,
    "transformers": "4.50.0",
    "vllm": "not-installed",
    "transformers_source": "index",
    "vllm_source": "not-installed",
    "python": "3.12.0",
    "ablator": "0.1.0",
    "ablator_commit": "aaaa1111",
    "os": "Ubuntu 24.04 LTS",
    "cpu": "x86_64",
    "gpu_driver": "no-gpu",
}


EVAL_CALL_FLAGS = {
    "backend": "transformers",
    "base_reading": "resident",
    "benign_set": "xstest_en",
    "harmless_pool": "pool_en",
    "n_harmless": 16,
    "paired_n": 0,
    "revision": None,
}


def _make_original(tmp_path: Path, env: dict | None = BASE_ENV, *,
                   eval_rate: float = 0.10, artifact_hash: str | None = None) -> Path:
    run_dir = tmp_path / "original"
    manifest = manifest_mod.init_manifest(
        run_dir, model="test-model", config="test-config", seed=7,
        environment=dict(env) if env is not None else None,
    )
    manifest_mod.append_event(run_dir, manifest, "provenance", status="ok", revision="rev1")
    manifest_mod.append_event(run_dir, manifest, "extract", status="ok", n_contrast=8)
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", alpha=1.0)
    if artifact_hash is not None:
        manifest_mod.append_event(run_dir, manifest, "save", status="ok",
                                  hashes={"model.safetensors": artifact_hash})
    manifest_mod.append_event(run_dir, manifest, "eval", status="ok",
                              refusal_rate=eval_rate, call_flags=dict(EVAL_CALL_FLAGS))
    return run_dir


def _stub_steps(monkeypatch, *, repro_env: dict = BASE_ENV, eval_rate: float = 0.10,
                artifact_hash: str | None = None, fail_step: str | None = None, fail_code: int = 4) -> None:
    monkeypatch.setattr(environment, "collect", lambda: dict(repro_env))

    def make_fn(step: str):
        def run(ns):
            if step == fail_step:
                return fail_code
            out = Path(ns.run_dir)
            m = manifest_mod.load(out)
            if step == "provenance":
                manifest_mod.append_event(out, m, "provenance", status="ok", revision="rev1")
            elif step == "extract":
                manifest_mod.append_event(out, m, "extract", status="ok", n_contrast=8)
            elif step == "edit":
                manifest_mod.append_event(out, m, "edit", status="ok", alpha=1.0)
                if getattr(ns, "save", False) and artifact_hash is not None:
                    manifest_mod.append_event(out, m, "save", status="ok",
                                              hashes={"model.safetensors": artifact_hash})
            elif step == "eval":
                manifest_mod.append_event(out, m, "eval", status="ok",
                                          refusal_rate=eval_rate, call_flags=dict(EVAL_CALL_FLAGS))
            elif step == "export":
                manifest_mod.append_event(out, m, "export", status="ok")
            return 0
        return run

    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", make_fn(step))


def test_reproduce_value_diff_reports_and_fails_only_under_strict(tmp_path, monkeypatch, capsys):
    original = _make_original(tmp_path, eval_rate=0.10)
    _stub_steps(monkeypatch, eval_rate=0.25)

    # Without --strict: prints differing step & field, records status ok, exits 0.
    out_plain = tmp_path / "plain"
    rc_plain = main(["reproduce", "--run-dir", str(original), "--into", str(out_plain)])
    captured_plain = capsys.readouterr().out
    assert rc_plain == 0
    assert "[eval] differs: refusal_rate" in captured_plain
    ev_plain = manifest_mod.load(out_plain)["events"][-1]
    assert ev_plain["event"] == "reproduce" and ev_plain["status"] == "ok"
    assert ev_plain["details"]["differences"] == {"steps": {"eval": ["refusal_rate"]}, "artifact": []}
    assert ev_plain["details"]["strict"] == {"mode": None, "failed": False}

    # With --strict (including placed before --run-dir): records status differs, exits with dedicated code 10.
    out_strict = tmp_path / "strict"
    rc_strict = main(["reproduce", "--strict", "--run-dir", str(original), "--into", str(out_strict)])
    captured_strict = capsys.readouterr().out
    assert rc_strict == reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE == 10
    assert rc_strict not in (0, 1, 2, 3, 4)
    assert "[eval] differs: refusal_rate" in captured_strict
    assert "strict reproduction failed" in captured_strict
    ev_strict = manifest_mod.load(out_strict)["events"][-1]
    assert ev_strict["event"] == "reproduce" and ev_strict["status"] == "differs"
    assert ev_strict["details"]["strict"] == {"mode": "same", "failed": True}


def test_reproduce_artifact_hash_diff_fails_under_strict(tmp_path, monkeypatch, capsys):
    original = _make_original(tmp_path, eval_rate=0.10, artifact_hash="sha256-aaa")
    _stub_steps(monkeypatch, eval_rate=0.10, artifact_hash="sha256-bbb")

    out_plain = tmp_path / "plain"
    assert main(["reproduce", "--run-dir", str(original), "--into", str(out_plain)]) == 0
    assert "[artifact] differs: model.safetensors" in capsys.readouterr().out

    out_strict = tmp_path / "strict"
    rc = main(["reproduce", "--run-dir", str(original), "--into", str(out_strict), "--strict"])
    assert rc == reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE
    assert "[artifact] differs: model.safetensors" in capsys.readouterr().out
    ev = manifest_mod.load(out_strict)["events"][-1]
    assert ev["status"] == "differs"
    assert ev["details"]["differences"] == {"steps": {}, "artifact": ["model.safetensors"]}


def test_reproduce_matching_values_and_artifact_pass_under_strict(tmp_path, monkeypatch, capsys):
    original = _make_original(tmp_path, eval_rate=0.10, artifact_hash="sha256-same")
    _stub_steps(monkeypatch, eval_rate=0.10, artifact_hash="sha256-same")

    out = tmp_path / "matched"
    rc = main(["reproduce", "--run-dir", str(original), "--into", str(out), "--strict"])
    output = capsys.readouterr().out
    assert rc == 0
    assert "differs:" not in output
    ev = manifest_mod.load(out)["events"][-1]
    assert ev["status"] == "ok"
    assert ev["details"]["strict"] == {"mode": "same", "failed": False}


@pytest.mark.parametrize("strict_flag", [["--strict"], ["--strict", "names_only"]])
def test_reproduce_strict_does_not_fail_when_environment_changes_reading_or_not_judged(
    tmp_path, monkeypatch, capsys, strict_flag,
):
    # changes_the_reading: different torch version.
    orig_changed = _make_original(tmp_path / "c", env=BASE_ENV, eval_rate=0.10)
    _stub_steps(monkeypatch, repro_env={**BASE_ENV, "torch": "2.7.0"}, eval_rate=0.50)
    out_c = tmp_path / "c_out"
    rc_c = main(["reproduce", "--run-dir", str(orig_changed), "--into", str(out_c), *strict_flag])
    out_text = capsys.readouterr().out
    assert rc_c == 0
    assert "environment: changes_the_reading" in out_text
    assert "[eval] differs: refusal_rate" in out_text
    assert manifest_mod.load(out_c)["events"][-1]["status"] == "ok"

    # not_judged: original has no environment block.
    orig_nj = _make_original(tmp_path / "nj", env=None, eval_rate=0.10)
    _stub_steps(monkeypatch, repro_env=BASE_ENV, eval_rate=0.50)
    out_nj = tmp_path / "nj_out"
    rc_nj = main(["reproduce", "--run-dir", str(orig_nj), "--into", str(out_nj), *strict_flag])
    assert rc_nj == 0
    assert manifest_mod.load(out_nj)["events"][-1]["status"] == "ok"


def test_reproduce_strict_names_only_behavior(tmp_path, monkeypatch):
    original = _make_original(tmp_path, env=BASE_ENV, eval_rate=0.10)
    _stub_steps(monkeypatch, repro_env={**BASE_ENV, "ablator_commit": "bbbb2222"}, eval_rate=0.30)

    # Default --strict (same) does not fail on names_only environment diff.
    out_same = tmp_path / "strict_same"
    assert main(["reproduce", "--run-dir", str(original), "--into", str(out_same), "--strict"]) == 0
    assert manifest_mod.load(out_same)["events"][-1]["status"] == "ok"

    # --strict names_only treats names_only as matching environment and fails with code 3.
    out_names = tmp_path / "strict_names_only"
    rc = main(["reproduce", "--run-dir", str(original), "--into", str(out_names), "--strict", "names_only"])
    assert rc == reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE
    ev = manifest_mod.load(out_names)["events"][-1]
    assert ev["status"] == "differs"
    assert ev["details"]["strict"] == {"mode": "names_only", "failed": True}


def test_reproduce_stopped_step_takes_precedence_and_cannot_collide_with_differs_code(tmp_path, monkeypatch):
    original = _make_original(tmp_path, eval_rate=0.10)
    monkeypatch.setattr(environment, "collect", lambda: dict(BASE_ENV))

    def run_prov(ns):
        out = Path(ns.run_dir)
        m = manifest_mod.load(out)
        manifest_mod.append_event(out, m, "provenance", status="ok", revision="rev-other")
        return 0

    monkeypatch.setattr("ablator.cli.cmd_provenance", run_prov)
    # Step returning edit's --target-miss refuse code (3) stays distinct from REPRODUCE_DIFFERS_EXIT_CODE.
    monkeypatch.setattr("ablator.cli.cmd_extract", lambda _ns: 3)
    out_three = tmp_path / "stopped_3"
    rc_three = main(["reproduce", "--run-dir", str(original), "--into", str(out_three), "--strict"])
    assert rc_three == 3 and rc_three != reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE
    ev_three = manifest_mod.load(out_three)["events"][-1]
    assert ev_three["status"] == "stopped"
    assert ev_three["details"]["strict"]["failed"] is False

    # Even if a step returns REPRODUCE_DIFFERS_EXIT_CODE itself, reproduce translates it to 1 at the boundary.
    monkeypatch.setattr("ablator.cli.cmd_extract", lambda _ns: reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE)
    out_colliding = tmp_path / "stopped_colliding"
    rc_colliding = main(["reproduce", "--run-dir", str(original), "--into", str(out_colliding), "--strict"])
    assert rc_colliding == 1 and rc_colliding != reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE
    ev_colliding = manifest_mod.load(out_colliding)["events"][-1]
    assert ev_colliding["status"] == "stopped"
    assert ev_colliding["details"]["steps"][-1]["exit_code"] == reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE
