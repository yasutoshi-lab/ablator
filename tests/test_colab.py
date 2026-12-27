"""Tests for Google Colab remote GPU execution (`src/ablator/colab.py`, `run_colab.sh`).

All tests run completely offline without invoking a real Colab backend or spending Compute Units.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ablator import cli, colab

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_COLAB_SH = PROJECT_ROOT / "run_colab.sh"


def test_gpu_profile_defaults_to_a100_highmem_and_accepts_explicit_h100_g4():
    default_prof = colab.resolve_gpu_profile(None)
    assert default_prof.name == "a100-highmem"
    assert default_prof.colab_gpu == "A100"
    assert default_prof.high_mem is True
    assert default_prof.expected_hardware == "A100"
    assert default_prof.expected_shape == "High-RAM"

    assert colab.resolve_gpu_profile("A100-HighMem").name == "a100-highmem"
    assert colab.resolve_gpu_profile("a100").name == "a100-highmem"

    h100 = colab.resolve_gpu_profile("H100")
    assert h100.name == "h100"
    assert h100.colab_gpu == "H100"
    assert h100.high_mem is False

    g4 = colab.resolve_gpu_profile("g4")
    assert g4.name == "g4"
    assert g4.colab_gpu == "G4"
    assert g4.high_mem is False

    l4 = colab.resolve_gpu_profile("L4")
    assert l4.name == "l4"
    assert l4.colab_gpu == "L4"
    assert l4.high_mem is False

    t4 = colab.resolve_gpu_profile("t4")
    assert t4.name == "t4"
    assert t4.colab_gpu == "T4"
    assert t4.high_mem is False


@pytest.mark.parametrize("bad_gpu", ["cpu", "a100-standard", "v5e1", "auto", "rtx4090"])
def test_gpu_profile_rejects_unsupported_or_fallback_names(bad_gpu: str):
    with pytest.raises(ValueError, match="unsupported Colab GPU profile"):
        colab.resolve_gpu_profile(bad_gpu)


def test_build_new_session_cmd_matches_strict_profile():
    assert colab.build_new_session_cmd(colab.resolve_gpu_profile(None), "s1") == [
        "colab", "new", "--gpu", "A100", "--high-mem", "-s", "s1",
    ]
    assert colab.build_new_session_cmd(colab.resolve_gpu_profile("h100"), "s2") == [
        "colab", "new", "--gpu", "H100", "-s", "s2",
    ]
    assert colab.build_new_session_cmd(colab.resolve_gpu_profile("g4"), "s3") == [
        "colab", "new", "--gpu", "G4", "-s", "s3",
    ]
    assert colab.build_new_session_cmd(colab.resolve_gpu_profile("l4"), "s4") == [
        "colab", "new", "--gpu", "L4", "-s", "s4",
    ]
    assert colab.build_new_session_cmd(colab.resolve_gpu_profile("t4"), "s5") == [
        "colab", "new", "--gpu", "T4", "-s", "s5",
    ]


def test_parse_usage_and_sessions():
    usage = colab.parse_colab_usage(
        "Current balance: 1000.00 compute units\nUsage rate: 10.05/hr\nActive assignments: 1\n"
    )
    assert usage.balance_cu == pytest.approx(1000.0)
    assert usage.rate_cu_per_hour == pytest.approx(10.05)
    assert usage.active_assignments == 1

    sessions = colab.parse_colab_sessions(
        "[ablator-a100] gpu-a100-hm-use1-xyz | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
        "[other] m-s-use1-abc | Hardware: CPU | Shape: Standard | Variant: DEFAULT | Status: IDLE\n"
    )
    assert len(sessions) == 2
    assert sessions[0].name == "ablator-a100"
    assert sessions[0].hardware == "A100"
    assert sessions[0].shape == "High-RAM"
    assert sessions[1].status == "IDLE"


def test_validate_session_and_hardware_rejects_silent_downgrade():
    a100 = colab.resolve_gpu_profile("a100-highmem")
    # Standard shape instead of High-RAM must be rejected (no fallback).
    with pytest.raises(RuntimeError, match="no fallback"):
        colab.validate_session_metadata(
            a100,
            colab.ColabSessionInfo(
                name="s", endpoint="e", hardware="A100", shape="Standard", variant="GPU"
            ),
        )
    # Wrong GPU hardware must be rejected.
    with pytest.raises(RuntimeError, match="no fallback"):
        colab.validate_session_metadata(
            a100,
            colab.ColabSessionInfo(
                name="s", endpoint="e", hardware="T4", shape="High-RAM", variant="GPU"
            ),
        )
    # Valid session metadata passes.
    colab.validate_session_metadata(
        a100,
        colab.ColabSessionInfo(
            name="s", endpoint="e", hardware="A100", shape="High-RAM", variant="GPU"
        ),
    )

    # Low RAM on A100 High-Mem is rejected.
    low_ram_hw = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=83 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )
    with pytest.raises(RuntimeError, match="RAM too low"):
        colab.validate_remote_hardware(a100, low_ram_hw)

    # Valid A100 High-Mem passes.
    good_a100 = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=167 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )
    colab.validate_remote_hardware(a100, good_a100)

    # G4 accepts RTX PRO 6000 96GB and rejects A100.
    g4 = colab.resolve_gpu_profile("g4")
    with pytest.raises(RuntimeError, match="GPU mismatch"):
        colab.validate_remote_hardware(g4, good_a100)
    good_g4 = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        vram_mib=97887,
        driver_version="580.82.07",
        ram_bytes=176 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )
    colab.validate_remote_hardware(g4, good_g4)


def test_remote_driver_orders_capability_between_export_and_report_publish():
    script = colab.build_remote_driver_script(
        model="meta-models/Muse-Glimmer-1.5-30B",
        run_rel_dir="runs/Muse-Glimmer-1.5-30B/20261227-2200-00001",
        run_sh_args=(),
        capability_tasks="leaderboard_mmlu_pro",
        capability_limit=500,
        reasoning_effort="low",
        trust_remote_code=True,
        no_publish=False,
    )
    idx_export = script.index("--until export")
    idx_vendor = script.index("ablator vendor --only transformers,lm-evaluation-harness")
    idx_cap = script.index("ablator capability --model meta-models/Muse-Glimmer-1.5-30B")
    idx_report = script.index("--from report")
    assert idx_export < idx_vendor < idx_cap < idx_report
    assert "--tasks leaderboard_mmlu_pro" in script
    assert "--limit 500" in script
    assert "--purpose screening" in script
    assert "--reasoning-effort low" in script
    assert "--no-publish" not in script
    assert 'rm -f "$ENV_FILE"' in script


def test_rsync_pull_excludes_large_weights_by_default():
    cmd_default = colab.build_rsync_pull_cmd(
        "/content/ablator/runs/m/r1", Path("/tmp/r1"), "sess1", pull_artifacts=False
    )
    assert "--exclude" in cmd_default
    assert "artifacts/" in cmd_default
    assert "edit_checkpoints/" in cmd_default

    cmd_with_artifacts = colab.build_rsync_pull_cmd(
        "/content/ablator/runs/m/r1", Path("/tmp/r1"), "sess1", pull_artifacts=True
    )
    assert "artifacts/" not in cmd_with_artifacts


class _FakeRunner:
    """In-memory fake ColabCliRunner to test lifecycle, strict failure, and cleanup."""

    def __init__(
        self,
        *,
        fail_alloc: bool = False,
        session_info: colab.ColabSessionInfo | None = None,
        hw: colab.RemoteHardwareInfo | None = None,
        balance_before: float = 1000.0,
        balance_after: float = 992.5,
        remote_rc: int = 0,
    ) -> None:
        self.fail_alloc = fail_alloc
        self.session_info = session_info
        self.hw = hw
        self.balance_before = balance_before
        self.balance_after = balance_after
        self.remote_rc = remote_rc
        self.calls: list[tuple] = []
        self.written_env: str | None = None
        self.usage_calls = 0
        self.poll_calls = 0

    def usage(self) -> colab.ColabUsage:
        self.usage_calls += 1
        bal = self.balance_before if self.usage_calls <= 2 else self.balance_after
        rate = 0.0 if self.usage_calls == 1 else 10.0
        self.calls.append(("usage",))
        return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=rate, active_assignments=0, raw_output="")

    def new_session(self, profile: colab.ColabGpuProfile, session_name: str) -> None:
        self.calls.append(("new_session", profile.name, profile.colab_gpu, profile.high_mem, session_name))
        if self.fail_alloc:
            raise RuntimeError(f"HTTP 503 while allocating {profile.name}; no fallback")

    def sessions(self) -> list[colab.ColabSessionInfo]:
        self.calls.append(("sessions",))
        return [self.session_info] if self.session_info else []

    def probe_hardware(self, session_name: str) -> colab.RemoteHardwareInfo:
        self.calls.append(("probe_hardware", session_name))
        assert self.hw is not None
        return self.hw

    def sync_up(self, local_repo: Path, session_name: str, remote_repo_dir: str = colab.REMOTE_REPO_DIR) -> None:
        self.calls.append(("sync_up", str(local_repo), session_name, remote_repo_dir))

    def ssh_run(self, session_name: str, remote_cmd: str, *, stdin_text=None, force=False, timeout=None):
        self.calls.append(("ssh_run", session_name, remote_cmd[:60]))
        if colab.REMOTE_ENV_FILE in remote_cmd and stdin_text is not None:
            self.written_env = stdin_text
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    def ssh_run_bytes(self, session_name: str, remote_cmd: str, *, force=False, timeout=None):
        self.poll_calls += 1
        self.calls.append(("ssh_run_bytes", session_name))
        payload = f"__ABLATOR_META__:12:0:{self.remote_rc}\nhello world\n".encode()
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=payload, stderr=b"")

    def pull_run_dir(self, remote_run_dir: str, local_run_dir: Path, session_name: str, *, pull_artifacts: bool = False):
        self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))

    def stop_session(self, session_name: str) -> bool:
        self.calls.append(("stop_session", session_name))
        return True


def test_allocation_failure_never_falls_back_to_other_gpu(tmp_path):
    fake = _FakeRunner(fail_alloc=True)
    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        gpu="a100-highmem",
        run_dir="runs/test/alloc-fail",
        session_name="sess-fail",
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 1
    new_calls = [c for c in fake.calls if c[0] == "new_session"]
    assert new_calls == [("new_session", "a100-highmem", "A100", True, "sess-fail")]
    # Never retried with another GPU or Standard shape.
    assert len(new_calls) == 1
    assert not any(c[0] == "stop_session" for c in fake.calls)


def test_hardware_mismatch_immediately_stops_session_without_fallback(tmp_path):
    fake = _FakeRunner(
        session_info=colab.ColabSessionInfo(
            name="sess-bad", endpoint="ep", hardware="A100", shape="Standard", variant="GPU"
        ),
    )
    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        gpu="a100-highmem",
        run_dir="runs/test/mismatch",
        session_name="sess-bad",
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 1
    assert ("stop_session", "sess-bad") in fake.calls
    assert not any(c[0] == "sync_up" for c in fake.calls)


def test_end_to_end_mock_flow_hides_hf_token_records_cu_and_stops_session(tmp_path, monkeypatch, capsys):
    secret = "hf_super_secret_token_value_12345"
    monkeypatch.setenv("HF_TOKEN", secret)
    fake = _FakeRunner(
        session_info=colab.ColabSessionInfo(
            name="sess-ok", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
        ),
        hw=colab.RemoteHardwareInfo(
            gpu_name="NVIDIA A100-SXM4-80GB",
            vram_mib=81920,
            driver_version="580.82.07",
            ram_bytes=167 * 1024**3,
            disk_avail_gib=235.0,
            python_version="3.13.18",
            uv_path="/usr/local/bin/uv",
        ),
        balance_before=1000.0,
        balance_after=985.25,
    )
    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        gpu=None,  # default -> a100-highmem
        run_dir="runs/test/ok",
        session_name="sess-ok",
        capability_tasks="leaderboard_mmlu_pro",
        capability_limit=500,
        reasoning_effort="low",
        cu_budget=1000.0,
        poll_seconds=0.01,
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    assert fake.written_env is not None and f"HF_TOKEN={secret}" in fake.written_env
    assert ("stop_session", "sess-ok") in fake.calls
    assert ("pull_run_dir", "/content/ablator/runs/test/ok", str((tmp_path / "runs/test/ok").resolve()), False) in fake.calls

    rec = json.loads((tmp_path / "runs/test/ok/colab_session.json").read_text(encoding="utf-8"))
    assert secret not in json.dumps(rec)
    assert rec["fallback_allowed"] is False
    assert rec["cu_spent"] == pytest.approx(14.75)
    assert rec["session_stopped"] is True


def test_cli_delegation_and_run_colab_sh_dry_run():
    rc = cli.main(["colab", "profiles"])
    assert rc == 0

    proc = subprocess.run(
        [
            "bash", str(RUN_COLAB_SH), "meta-models/Muse-Glimmer-1.5-30B",
            "--reasoning-effort", "low",
            "--capability-tasks", "leaderboard_mmlu_pro",
            "--capability-limit", "500",
            "--cu-budget", "1000",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "GPU profile: a100-highmem" in proc.stdout
    assert "Fallback policy: DISABLED" in proc.stdout
    assert "colab new --gpu A100 --high-mem" in proc.stdout
    assert "--tasks leaderboard_mmlu_pro" in proc.stdout
    assert "--limit 500" in proc.stdout
    assert "--reasoning-effort low" in proc.stdout

    # Explicit H100 / G4 / L4 / T4 opt-in and `--` pass-through args to remote run.sh
    for gpu_opt, expected_flag in (("h100", "--gpu H100"), ("g4", "--gpu G4"), ("l4", "--gpu L4"), ("t4", "--gpu T4")):
        p2 = subprocess.run(
            [
                "bash", str(RUN_COLAB_SH), "meta-models/Muse-Glimmer-1.5-30B",
                "--gpu", gpu_opt,
                "--dry-run",
                "--", "--suite", "smoke", "--kl-budget", "0.25",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, p2.stderr
        assert expected_flag in p2.stdout
        assert "--high-mem" not in p2.stdout.split("--- remote driver script ---")[0]
        assert "--suite smoke --kl-budget 0.25" in p2.stdout


def test_lm_eval_receives_trust_remote_code_when_enabled(tmp_path, monkeypatch):
    from ablator import provenance as provenance_mod
    from ablator.evaluate import capability as cap_mod

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": {"leaderboard_mmlu_pro": {"acc,none": 0.5}}}), encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(cap_mod.subprocess, "run", fake_run)

    with provenance_mod.use_trust_remote_code(False):
        cap_mod.run_lm_eval("org/m", tmp_path / "off", tasks=["leaderboard_mmlu_pro"], limit=2)
    assert "--trust_remote_code" not in seen_cmds[-1]

    with provenance_mod.use_trust_remote_code(True):
        cap_mod.run_lm_eval("org/m", tmp_path / "on", tasks=["leaderboard_mmlu_pro"], limit=2)
    assert "--trust_remote_code" in seen_cmds[-1]
