"""Tests for Google Colab remote GPU execution (`src/ablator/colab.py`, `run_colab.sh`).

All tests run completely offline without invoking a real Colab backend or spending Compute Units.
"""

from __future__ import annotations

import json
import shlex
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
    fake_sha = "a" * 40
    script = colab.build_remote_driver_script(
        model="meta-models/Muse-Glimmer-1.5-30B",
        run_rel_dir="runs/Muse-Glimmer-1.5-30B/20261227-2200-00001",
        run_sh_args=(),
        capability_tasks="leaderboard_mmlu_pro",
        capability_limit=500,
        reasoning_effort="low",
        trust_remote_code=True,
        no_publish=False,
        source_commit=fake_sha,
        source_checkout_state=f"git {fake_sha}",
    )
    idx_export = script.index("--until export")
    idx_vendor = script.index("ablator vendor --only transformers,lm-evaluation-harness")
    idx_cap = script.index("ablator capability --model meta-models/Muse-Glimmer-1.5-30B")
    idx_report = script.index("--only report")
    idx_publish = script.index("--only publish")
    assert idx_export < idx_vendor < idx_cap < idx_report < idx_publish
    # HF_TOKEN must be scoped strictly to the publish subshell by default (not loaded before export/capability).
    assert "load_and_scrub_env\n" not in script[:idx_report]
    assert "( load_and_scrub_env;" in script[idx_report:]
    assert f"export ABLATOR_SOURCE_COMMIT={fake_sha}" in script
    assert f"export ABLATOR_SOURCE_CHECKOUT_STATE='git {fake_sha}'" in script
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
        preexisting_sessions: list[colab.ColabSessionInfo] | None = None,
        hw: colab.RemoteHardwareInfo | None = None,
        balance_before: float = 1000.0,
        balance_after: float = 992.5,
        remote_rc: int = 0,
    ) -> None:
        self.fail_alloc = fail_alloc
        self.session_info = session_info
        self.preexisting_sessions = list(preexisting_sessions or [])
        self._session_created = False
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
        self._session_created = True

    def sessions(self) -> list[colab.ColabSessionInfo]:
        self.calls.append(("sessions",))
        out = list(self.preexisting_sessions)
        if self.session_info and self._session_created:
            out.append(self.session_info)
        return out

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
        if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout='__ABLATOR_REAP_CLEAN__ {"reaped": [], "other_new": []}\n', stderr=""
            )
        if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_NO_ARTIFACTS__\n", stderr="")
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
    # Duplicate --trust_remote_code must not be added when already in extra_args.
    with provenance_mod.use_trust_remote_code(True):
        cap_mod.run_lm_eval(
            "org/m", tmp_path / "dup", tasks=["leaderboard_mmlu_pro"], limit=2, extra_args=["--trust_remote_code"]
        )
    assert seen_cmds[-1].count("--trust_remote_code") == 1


def test_list_sync_files_preserves_vendor_manifests_and_reports(tmp_path):
    # Always test in a self-contained git checkout so the test passes even in `git archive` exports.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    (repo / ".gitignore").write_text(".env\n.venv/\nvendor/*/\n/runs/\n", encoding="utf-8")
    (repo / "vendor" / "transformers").mkdir(parents=True)
    (repo / "vendor" / "manifest.yaml").write_text("transformers: {}\n", encoding="utf-8")
    (repo / "vendor" / "comparison_manifest.yaml").write_text("vllm: {}\n", encoding="utf-8")
    (repo / "vendor" / "transformers" / "huge.py").write_text("# ignored checkout\n", encoding="utf-8")
    (repo / "reports").mkdir()
    (repo / "reports" / "sample.json").write_text("{}\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("print(1)\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / ".env.local").write_text("HF_TOKEN=hf_untracked_secret\n", encoding="utf-8")
    (repo / ".ENV.Upper").write_text("HF_TOKEN=hf_upper_secret\n", encoding="utf-8")
    (repo / "apps" / "api").mkdir(parents=True)
    (repo / "apps" / "api" / ".env.production").write_text("HF_TOKEN=hf_nested_secret\n", encoding="utf-8")
    (repo / ".netrc").write_text("machine huggingface.co password secret\n", encoding="utf-8")
    (repo / ".git-credentials").write_text("https://tok@github.com\n", encoding="utf-8")
    (repo / ".envrc").write_text("export HF_TOKEN=secret\n", encoding="utf-8")
    (repo / "id_ed25519").write_text("SSH PRIVATE KEY\n", encoding="utf-8")
    (repo / "private.PEM").write_text("PRIVATE KEY\n", encoding="utf-8")
    (repo / "deploy.key").write_text("PRIVATE KEY\n", encoding="utf-8")
    (repo / ".huggingface").mkdir()
    (repo / ".huggingface" / "token").write_text("hf_tok\n", encoding="utf-8")
    (repo / ".claude").mkdir()
    (repo / ".claude" / "settings.json").write_text("{}\n", encoding="utf-8")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "bin.txt").write_text("x\n", encoding="utf-8")
    (repo / ".VENV").mkdir()
    (repo / ".VENV" / "upper.txt").write_text("x\n", encoding="utf-8")
    (repo / "src" / "cached.PYC").write_text("bytecode\n", encoding="utf-8")
    (repo / "runs").mkdir()
    (repo / "runs" / "local_run.txt").write_text("x\n", encoding="utf-8")
    (repo / "src" / "runs").mkdir()
    (repo / "src" / "runs" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(
        [
            "git",
            "add",
            ".gitignore",
            "vendor/manifest.yaml",
            "vendor/comparison_manifest.yaml",
            "reports/sample.json",
            "src/app.py",
            "src/runs/helper.py",
        ],
        cwd=str(repo),
        check=True,
    )

    synth_files = colab.list_sync_files(repo)
    assert synth_files is not None
    synth_set = set(synth_files)
    assert "vendor/manifest.yaml" in synth_set
    assert "vendor/comparison_manifest.yaml" in synth_set
    assert "reports/sample.json" in synth_set
    assert "src/app.py" in synth_set
    assert "src/runs/helper.py" in synth_set
    assert "vendor/transformers/huge.py" not in synth_set
    for sensitive in (
        ".env",
        ".env.local",
        ".ENV.Upper",
        "apps/api/.env.production",
        ".netrc",
        ".git-credentials",
        ".envrc",
        "id_ed25519",
        "private.PEM",
        "deploy.key",
        ".huggingface/token",
        ".claude/settings.json",
        ".VENV/upper.txt",
        "src/cached.PYC",
        "runs/local_run.txt",
    ):
        assert sensitive not in synth_set, f"Sensitive file {sensitive!r} must be excluded from git sync"
    assert not any(f.startswith((".git/", ".venv/", ".VENV/", "runs/")) for f in synth_set)

    # Verify non-Git fallback SYNC_UP_EXCLUDES matches git mode (case-insensitive dirs, credentials, *.PYC, top-level /runs).
    import shutil

    if shutil.which("rsync"):
        dst = tmp_path / "rsync_dry_dst"
        dst.mkdir()
        dry_cmd = ["rsync", "-an", "--out-format=%n"]
        for pat in colab.SYNC_UP_EXCLUDES:
            dry_cmd.extend(["--exclude", pat])
        dry_cmd.extend([str(repo) + "/", str(dst) + "/"])
        dry_proc = subprocess.run(dry_cmd, capture_output=True, text=True, check=True)
        dry_files = set(dry_proc.stdout.splitlines())
        assert "src/app.py" in dry_files
        assert "src/runs/helper.py" in dry_files
        assert "vendor/manifest.yaml" in dry_files
        for sensitive in (
            ".env",
            ".env.local",
            ".ENV.Upper",
            "apps/api/.env.production",
            ".netrc",
            ".git-credentials",
            ".envrc",
            "id_ed25519",
            "private.PEM",
            "deploy.key",
            ".huggingface/token",
            ".claude/settings.json",
            ".venv/bin.txt",
            ".VENV/upper.txt",
            "src/cached.PYC",
            "runs/local_run.txt",
            ".git/HEAD",
        ):
            assert sensitive not in dry_files, f"Sensitive file {sensitive!r} must be excluded from non-git rsync fallback"

    # Also verify against the live repository checkout when .git is present.
    if (PROJECT_ROOT / ".git").exists():
        files = colab.list_sync_files(PROJECT_ROOT)
        assert files is not None
        file_set = set(files)
        assert "vendor/manifest.yaml" in file_set
        assert "vendor/comparison_manifest.yaml" in file_set
        assert "src/ablator/colab.py" in file_set
        assert any(f.startswith("reports/") and f.endswith(".json") for f in file_set)
        assert not any(f.startswith((".git/", ".venv/", "runs/")) for f in file_set)
        assert ".env" not in file_set


def test_build_rsync_up_cmd_and_proxy_percent_escaping(tmp_path):
    cmd_files = colab.build_rsync_up_cmd(tmp_path, "sess%h", files_from_stdin=True)
    assert "--from0" in cmd_files
    assert "--files-from=-" in cmd_files
    ssh_arg = cmd_files[cmd_files.index("-e") + 1]
    assert "sess%%h" in ssh_arg
    assert "ProxyCommand=" in ssh_arg

    cmd_fallback = colab.build_rsync_up_cmd(tmp_path, "s1", files_from_stdin=False)
    assert "/vendor/*/" in cmd_fallback
    assert "vendor/" not in cmd_fallback
    assert "reports/" not in cmd_fallback
    assert ".env" in cmd_fallback


def test_input_validation_rejects_traversal_passthrough_conflicts_and_bad_combinations(tmp_path):
    # Relative `..` path traversal outside repo_root is rejected.
    with pytest.raises(ValueError, match="inside the repository root"):
        colab.run_colab_pipeline(
            model="org/m", run_dir="../escape", dry_run=True, repo_root=tmp_path
        )

    # Conflicting pass-through flags are rejected before allocation.
    for bad_flag in (
        ["--run-dir", "runs/other"],
        ["--out", "/tmp/outside-reports"],
        ["--no-trust-remote-code"],
        ["--reasoning-effort", "high"],
        ["--setup", "eval"],
        ["--torch-backend", "cpu"],
        ["--no-publish"],
    ):
        with pytest.raises(ValueError, match="conflicts with top-level"):
            colab.build_remote_driver_script(
                model="org/m", run_rel_dir="runs/m/r1", run_sh_args=bad_flag
            )

    # final_report + limit rejected locally before allocation.
    with pytest.raises(ValueError, match="final_report"):
        colab.build_remote_driver_script(
            model="org/m",
            run_rel_dir="runs/m/r1",
            run_sh_args=(),
            capability_tasks="leaderboard_mmlu_pro",
            capability_purpose="final_report",
            capability_limit=500,
        )

    # --pull-artifacts + --discard-artifacts conflict.
    with pytest.raises(ValueError, match="discard-artifacts"):
        colab.run_colab_pipeline(
            model="org/m", pull_artifacts=True, discard_artifacts=True, dry_run=True, repo_root=tmp_path
        )


def test_no_publish_automatically_pulls_artifacts_and_skips_token_upload(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_should_not_upload_when_no_publish")
    good_sess = colab.ColabSessionInfo(
        name="sess-nopub", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
    )
    good_hw = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=167 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )
    fake = _FakeRunner(session_info=good_sess, hw=good_hw)
    rc = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/nopub",
        session_name="sess-nopub",
        no_publish=True,
        poll_seconds=0.01,
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 0
    # Artifacts MUST be pulled automatically so weights are not lost when VM stops.
    pull_calls = [c for c in fake.calls if c[0] == "pull_run_dir"]
    assert pull_calls and pull_calls[-1][3] is True
    assert fake.written_env is None

    # With --discard-artifacts, weights are excluded from pull as requested.
    fake2 = _FakeRunner(session_info=good_sess, hw=good_hw)
    rc2 = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/nopub-discard",
        session_name="sess-nopub",
        no_publish=True,
        discard_artifacts=True,
        poll_seconds=0.01,
        repo_root=tmp_path,
        runner=fake2,
    )
    assert rc2 == 0
    pull_calls2 = [c for c in fake2.calls if c[0] == "pull_run_dir"]
    assert pull_calls2 and pull_calls2[-1][3] is False


def test_cu_budget_fails_closed_when_balance_cannot_be_parsed(tmp_path):
    class _UnparseableUsageRunner(_FakeRunner):
        def usage(self):
            return colab.ColabUsage(balance_cu=None, rate_cu_per_hour=None, active_assignments=None, raw_output="?")

    fake = _UnparseableUsageRunner()
    with pytest.raises(RuntimeError, match="Cannot enforce --cu-budget"):
        colab.run_colab_pipeline(
            model="org/m",
            run_dir="runs/test/bad-usage",
            session_name="sess-bad-usage",
            cu_budget=50.0,
            repo_root=tmp_path,
            runner=fake,
        )
    assert not any(c[0] == "new_session" for c in fake.calls)


def test_allocation_timeout_reconciles_and_stops_orphaned_server_session(tmp_path):
    class _TimeoutOrphanRunner(_FakeRunner):
        def __init__(self):
            super().__init__()
            self.created_name: str | None = None

        def new_session(self, profile, session_name):
            self.created_name = session_name
            self.calls.append(("new_session", profile.name, session_name))
            # Simulate server creating the VM right before the client-side timeout fires.
            self.session_info = colab.ColabSessionInfo(
                name=session_name, endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
            )
            self._session_created = True
            raise subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=120)

    fake = _TimeoutOrphanRunner()
    rc = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/orphan",
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 1
    assert fake.created_name is not None
    assert ("stop_session", fake.created_name) in fake.calls
    rec = json.loads((tmp_path / "runs/test/orphan/colab_session.json").read_text(encoding="utf-8"))
    assert rec["orphaned_allocation_detected"] is True
    assert rec["session_stopped"] is True


def test_monitor_remote_job_transient_errors_drain_and_budget_enforcement(tmp_path):
    # 1. Transient SSH + sessions() lookup errors must NOT falsely declare the VM reclaimed.
    class _TransientRunner:
        def __init__(self):
            self.ssh_step = 0
            self.calls = []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.ssh_step += 1
            self.calls.append(("ssh_bytes", self.ssh_step, force))
            if self.ssh_step <= 3:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"network blip")
            if self.ssh_step == 4:
                # Simulate >chunk buffered bytes: remote_size=20, returns first 10 bytes while alive=1.
                return subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=b"__ABLATOR_META__:20:1:\n0123456789", stderr=b""
                )
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=b"__ABLATOR_META__:20:0:0\nabcdefghij", stderr=b""
            )

        def sessions(self):
            self.calls.append(("sessions_err",))
            raise RuntimeError("temporary DNS error")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        def usage(self):
            return colab.ColabUsage(balance_cu=999.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    log_path = tmp_path / "transient.log"
    rc, exceeded = colab.monitor_remote_job(
        _TransientRunner(), "sess-t", local_log_path=log_path, poll_seconds=0.0, stream_to_stdout=False
    )
    assert rc == 0
    assert exceeded is False
    assert log_path.read_bytes() == b"0123456789abcdefghij"

    # 2. Verified absence on server for 2 consecutive successful lookups raises reclaimed error.
    class _GoneRunner(_TransientRunner):
        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"refused")

        def sessions(self):
            return []

    with pytest.raises(RuntimeError, match="no longer active on the server"):
        colab.monitor_remote_job(
            _GoneRunner(), "sess-gone", local_log_path=tmp_path / "gone.log", poll_seconds=0.0, stream_to_stdout=False
        )

    # 3. CU budget exceeded sends kill -TERM and returns (124, True).
    class _OverBudgetRunner(_TransientRunner):
        def __init__(self):
            super().__init__()
            self.killed = False

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:1:\n", stderr=b"")

        def usage(self):
            return colab.ColabUsage(balance_cu=940.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "signal.SIGTERM" in (stdin_text or "") or "kill -TERM" in remote_cmd:
                self.killed = True
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    over = _OverBudgetRunner()
    rc_b, exc_b = colab.monitor_remote_job(
        over,
        "sess-b",
        local_log_path=tmp_path / "budget.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    )
    assert (rc_b, exc_b) == (124, True)
    assert over.killed is True


def test_environment_commit_override_and_base_cache_trust_remote_code(tmp_path, monkeypatch):
    from ablator import capability_cache as ccache
    from ablator import environment as env_mod

    sha = "b" * 40
    # Outside a git checkout, ABLATOR_SOURCE_COMMIT provides provenance instead of "unknown".
    monkeypatch.setenv("ABLATOR_SOURCE_COMMIT", sha)
    monkeypatch.setattr(env_mod, "_run", lambda cmd: "")
    assert env_mod.ablator_commit() == sha

    # Base capability cache fingerprint distinguishes trust_remote_code=False vs True.
    common = {
        "model": "org/m",
        "resolved_revision": "1" * 40,
        "tasks": ["leaderboard_mmlu_pro"],
        "limit": 500,
        "lm_eval_version": "0.4.13",
        "transformers_version": "5.24.1",
        "torch_version": "2.6.0",
        "vendor_commits": {"transformers": "1" * 40, "lm-evaluation-harness": "2" * 40},
    }
    k_off = ccache.build_base_cache_key(**common, trust_remote_code=False)
    k_on = ccache.build_base_cache_key(**common, trust_remote_code=True)
    assert k_off["cacheable"] is True and k_on["cacheable"] is True
    assert k_off["fingerprint"] != k_on["fingerprint"]
    assert "trust_remote_code" not in k_off["conditions"]
    assert k_on["conditions"]["trust_remote_code"] is True


def test_two_phase_hf_token_delivery_and_custom_phase_ranges(tmp_path, monkeypatch):
    secret = "hf_two_phase_secret_xyz"
    monkeypatch.setenv("HF_TOKEN", secret)
    good_sess = colab.ColabSessionInfo(
        name="sess-2p", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
    )
    good_hw = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=167 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )

    class _TrackingRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.events: list[str] = []

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_ENV_FILE in remote_cmd:
                self.events.append("write_env")
            elif colab.REMOTE_DRIVER_SCRIPT in remote_cmd and stdin_text is not None:
                tag = "driver_publish" if "--only publish" in stdin_text else "driver_pre"
                self.events.append(tag)
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.events.append("monitor_done")
            return super().ssh_run_bytes(session_name, remote_cmd, force=force, timeout=timeout)

    fake = _TrackingRunner(session_info=good_sess, hw=good_hw)
    rc = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/2p",
        session_name="sess-2p",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 0
    # HF_TOKEN file MUST be uploaded strictly AFTER pre-publish phases complete, right before publish driver!
    assert fake.events.index("driver_pre") < fake.events.index("monitor_done") < fake.events.index("write_env") < fake.events.index("driver_publish")

    # Custom range excluding publish (`--until report`) must NEVER upload HF_TOKEN.
    fake_noph = _TrackingRunner(session_info=good_sess, hw=good_hw)
    rc2 = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/until-report",
        session_name="sess-2p",
        run_sh_args=["--until", "report"],
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake_noph,
    )
    assert rc2 == 0
    assert "write_env" not in fake_noph.events
    rec2 = json.loads((tmp_path / "runs/test/until-report/colab_session.json").read_text(encoding="utf-8"))
    assert rec2["hf_token_scope"] == "none"

    # Custom range including publish (`--only eval,publish`) isolates non-publish and publish stages.
    script = colab.build_remote_driver_script(
        model="org/m", run_rel_dir="runs/m/r1", run_sh_args=["--only", "eval,publish"]
    )
    idx_eval = script.index("--only eval")
    idx_pub = script.index("--only publish")
    assert idx_eval < idx_pub
    assert "load_and_scrub_env\n" not in script[:idx_pub]
    assert "( load_and_scrub_env;" in script[idx_eval:]


def test_missing_hf_token_auto_pulls_and_failed_pull_preserves_session_for_recovery(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(colab, "read_local_hf_token", lambda: None)

    good_sess = colab.ColabSessionInfo(
        name="sess-notok", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
    )
    good_hw = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=167 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )

    class _FailPullRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pull_attempts = 0

        def pull_run_dir(self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False):
            self.pull_attempts += 1
            self.calls.append(("pull_run_dir", pull_artifacts))
            raise RuntimeError("transient rsync failure")

    fake = _FailPullRunner(session_info=good_sess, hw=good_hw)
    rc = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/notok-failpull",
        session_name="sess-notok",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 1
    assert fake.pull_attempts == 3
    assert ("pull_run_dir", True) in fake.calls
    # VM must be preserved for manual recovery rather than destroying the only copy of exported weights.
    assert not any(c[0] == "stop_session" for c in fake.calls)
    rec = json.loads((tmp_path / "runs/test/notok-failpull/colab_session.json").read_text(encoding="utf-8"))
    assert rec["session_preserved_for_pull_recovery"] is True


def test_in_flight_cu_budget_fails_closed_when_unmeasurable_and_orphan_lookup_failure_stops(tmp_path):
    class _UnmeasurableRunner:
        def __init__(self):
            self.killed = False

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:1:\n", stderr=b"")

        def usage(self):
            raise RuntimeError("usage endpoint 500")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "signal.SIGTERM" in (stdin_text or "") or "kill -TERM" in remote_cmd:
                self.killed = True
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    unm = _UnmeasurableRunner()
    rc, exceeded = colab.monitor_remote_job(
        unm,
        "sess-unm",
        local_log_path=tmp_path / "unm.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        rate_cu_per_hour=None,
        stream_to_stdout=False,
    )
    assert (rc, exceeded) == (124, True)
    assert unm.killed is True

    # Indeterminate orphan check (auto-generated unique session name, `new_session` times out AND teardown `sessions()` fails)
    # still attempts idempotent stop_session.
    class _IndeterminateOrphanRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self._alloc_started = False
            self.created_name: str | None = None

        def new_session(self, profile, session_name):
            self._alloc_started = True
            self.created_name = session_name
            raise subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=120)

        def sessions(self):
            if self._alloc_started:
                raise RuntimeError("sessions lookup transient error")
            return []

    fake_ind = _IndeterminateOrphanRunner()
    rc2 = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/ind-orphan",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake_ind,
    )
    assert rc2 == 1
    assert fake_ind.created_name is not None
    assert ("stop_session", fake_ind.created_name) in fake_ind.calls

    # validate_session_name rejects path escapes.
    for bad_name in ("../escape", "/abs", "a/b", "has space", ""):
        with pytest.raises(ValueError, match="invalid Colab session name"):
            colab.validate_session_name(bad_name)


def test_publish_failure_upgrades_pull_and_preserves_vm_if_pull_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_pub_fail_secret")
    good_sess = colab.ColabSessionInfo(
        name="sess-pubfail", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
    )
    good_hw = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=167 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )

    class _PublishFailRunner(_FakeRunner):
        def __init__(self, *, fail_pull: bool = False, **kw):
            super().__init__(**kw)
            self.fail_pull = fail_pull
            self.events: list[str] = []
            self._monitor_calls = 0

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_REAP_SURVIVORS__" in (stdin_text or "") or ("kill -TERM -" in remote_cmd and "kill -KILL -" in remote_cmd):
                self.events.append("reap_phase_a")
            elif colab.REMOTE_ENV_FILE in remote_cmd:
                self.events.append("write_env")
            elif colab.REMOTE_DRIVER_SCRIPT in remote_cmd and stdin_text is not None:
                self.events.append("driver_publish" if "--only publish" in stdin_text else "driver_pre")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self._monitor_calls += 1
            rc = 0 if self._monitor_calls == 1 else 2
            payload = f"__ABLATOR_META__:0:0:{rc}\n".encode()
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=payload, stderr=b"")

        def pull_run_dir(self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False):
            self.calls.append(("pull_run_dir", pull_artifacts))
            if self.fail_pull:
                raise RuntimeError("rsync failed")

    # 1. Phase A succeeds, Phase B publish fails -> descendants reaped before env write,
    # pull is upgraded to pull_artifacts=True, and once pull succeeds VM is stopped.
    r1 = _PublishFailRunner(fail_pull=False, session_info=good_sess, hw=good_hw)
    rc1 = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pubfail-pullok",
        session_name="sess-pubfail",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r1,
    )
    assert rc1 == 2
    assert r1.events.index("reap_phase_a") < r1.events.index("write_env") < r1.events.index("driver_publish")
    assert ("pull_run_dir", True) in r1.calls
    assert ("stop_session", "sess-pubfail") in r1.calls
    rec1 = json.loads((tmp_path / "runs/test/pubfail-pullok/colab_session.json").read_text(encoding="utf-8"))
    assert rec1["publish_succeeded"] is False
    assert rec1["pull_upgraded_after_publish_failure"] is True

    # 2. If pull ALSO fails after publish failure, VM must be preserved so weights are not destroyed.
    r2 = _PublishFailRunner(fail_pull=True, session_info=good_sess, hw=good_hw)
    rc2 = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pubfail-pullfail",
        session_name="sess-pubfail",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r2,
    )
    assert rc2 == 2
    assert ("pull_run_dir", True) in r2.calls
    assert not any(c[0] == "stop_session" for c in r2.calls)
    rec2 = json.loads((tmp_path / "runs/test/pubfail-pullfail/colab_session.json").read_text(encoding="utf-8"))
    assert rec2["session_preserved_for_pull_recovery"] is True


def test_cu_budget_enforced_during_ssh_failures_and_carried_across_two_phases(tmp_path):
    # 1. During SSH polling failures, --cu-budget must STILL be enforced instead of skipped by `continue`.
    class _SshFailBudgetRunner:
        def __init__(self):
            self.ssh_polls = 0
            self.usage_calls = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.ssh_polls += 1
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"ssh timeout")

        def sessions(self):
            return [
                colab.ColabSessionInfo(
                    name="sess-sshfail", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
                )
            ]

        def usage(self):
            self.usage_calls += 1
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh down")

    r = _SshFailBudgetRunner()
    rc, exceeded = colab.monitor_remote_job(
        r,
        "sess-sshfail",
        local_log_path=tmp_path / "sshfail.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    )
    assert (rc, exceeded) == (124, True)
    assert r.ssh_polls == 1
    assert r.usage_calls == 1

    # 2. Rate-estimated budget carries original started_mono across stages (e.g. Phase B starts with elapsed time).
    class _RateOnlyRunner:
        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:1:\n", stderr=b"")

        def usage(self):
            return colab.ColabUsage(balance_cu=None, rate_cu_per_hour=20.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    rc2, exceeded2 = colab.monitor_remote_job(
        _RateOnlyRunner(),
        "sess-carry",
        local_log_path=tmp_path / "carry.log",
        poll_seconds=0.0,
        usage_poll_seconds=300.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        rate_cu_per_hour=20.0,
        started_mono=colab.time.monotonic() - 3.0 * 3600.0,  # 3h * 20 CU/hr = 60 >= 50
        initial_last_usage_check=0.0,
        stream_to_stdout=False,
    )
    assert (rc2, exceeded2) == (124, True)


def test_phase_range_validation_parity_dry_run_and_runner_timeouts(tmp_path, capsys):
    # Duplicate range flags, '=' syntax, uppercase phase names, and --no-publish + --only publish are rejected.
    with pytest.raises(ValueError, match="duplicate --until"):
        colab._classify_custom_phase_range(["--until", "publish", "--until", "eval"])
    with pytest.raises(ValueError, match="'=' syntax"):
        colab._classify_custom_phase_range(["--until=eval"])
    with pytest.raises(ValueError, match="unknown run.sh phase"):
        colab._classify_custom_phase_range(["--until", "EVAL"])
    with pytest.raises(ValueError, match="--no-publish cannot be combined with --only publish"):
        colab._classify_custom_phase_range(["--only", "publish"], no_publish=True)
    # run.sh accepts `1-2` for extract.
    has_custom, has_non_pub, inc_pub, non_pub_args = colab._classify_custom_phase_range(["--only", "1-2"])
    assert (has_custom, has_non_pub, inc_pub) == (True, True, False)
    assert non_pub_args == ["--only", "extract"]

    # --dry-run renders both Phase A and Phase B when two-phase token isolation applies.
    rc = colab.run_colab_pipeline(
        model="org/m", run_dir="runs/test/dry2p", session_name="sess-dry2p", dry_run=True, repo_root=tmp_path
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Phase A: pre-publish, no HF_TOKEN on VM" in out
    assert "Phase B: isolated [7] publish" in out

    # ColabCliRunner enforces timeouts on usage/sessions/stop_session and handles TimeoutExpired cleanly.
    seen_timeouts: list[tuple[str, float | None]] = []

    def _timeout_run(cmd, **kwargs):
        seen_timeouts.append((cmd[-1] if "stop" not in cmd else "stop", kwargs.get("timeout")))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout") or 1)

    r_to = colab.ColabCliRunner(request_timeout=30.0, run_subprocess=_timeout_run)
    with pytest.raises(RuntimeError, match="colab usage timed out"):
        r_to.usage()
    with pytest.raises(RuntimeError, match="colab sessions timed out"):
        r_to.sessions()
    assert r_to.stop_session("sess-x") is False
    assert all(t is not None and t >= 30.0 for _, t in seen_timeouts)

    # Empty git repo (0 syncable files) must NOT silently fall back to rsync --delete.
    empty_repo = tmp_path / "empty_git"
    empty_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(empty_repo), check=True)

    def _ok_ssh_run(cmd, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    r_sync = colab.ColabCliRunner(run_subprocess=_ok_ssh_run)
    with pytest.raises(RuntimeError, match="returned 0 syncable files"):
        r_sync.sync_up(empty_repo, "sess-empty")

    # Timed-out allocation on an auto-generated unique session name where sessions() returns empty
    # still attempts idempotent stop_session.
    class _InflightTimeoutRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.created_name: str | None = None

        def new_session(self, profile, session_name):
            self.created_name = session_name
            raise subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=120)

        def sessions(self):
            return []

    fake_inf = _InflightTimeoutRunner()
    rc_inf = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/inflight-to",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake_inf,
    )
    assert rc_inf == 1
    assert fake_inf.created_name is not None
    assert ("stop_session", fake_inf.created_name) in fake_inf.calls
    rec_inf = json.loads((tmp_path / "runs/test/inflight-to/colab_session.json").read_text(encoding="utf-8"))
    assert rec_inf["orphan_inflight_stop_attempted"] is True


def test_phase_b_reap_fail_closed_preexisting_session_and_finite_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_security_secret")
    good_sess = colab.ColabSessionInfo(
        name="sess-sec", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
    )
    good_hw = colab.RemoteHardwareInfo(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_mib=81920,
        driver_version="580.82.07",
        ram_bytes=167 * 1024**3,
        disk_avail_gib=235.0,
        python_version="3.13.18",
        uv_path="/usr/local/bin/uv",
    )

    # 1. Phase A reap failure aborts HF_TOKEN upload (fail-closed) and preserves session for recovery.
    class _ReapFailRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_REAP_SURVIVORS__" in (stdin_text or ""):
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_reap = _ReapFailRunner(session_info=good_sess, hw=good_hw)
    rc_reap = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/reap-fail",
        session_name="sess-sec",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_reap,
    )
    assert rc_reap == 1
    assert r_reap.written_env is None, "HF_TOKEN MUST NOT be uploaded when descendant cleanup fails"
    assert not any(c[0] == "pull_run_dir" for c in r_reap.calls)
    assert ("stop_session", "sess-sec") not in r_reap.calls

    # 2. Pre-existing active session with the same name fails BEFORE allocation and NEVER stops it.
    r_pre = _FakeRunner(preexisting_sessions=[good_sess])
    with pytest.raises(RuntimeError, match="already exists on the server"):
        colab.run_colab_pipeline(
            model="org/m",
            run_dir="runs/test/preexisting",
            session_name="sess-sec",
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_pre,
        )
    assert not any(c[0] in ("new_session", "stop_session") for c in r_pre.calls)

    # 3. Non-finite / non-positive budget and timeout parameters are rejected upfront.
    for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
        with pytest.raises(ValueError, match="finite positive"):
            colab.run_colab_pipeline(model="org/m", cu_budget=bad_val, dry_run=True, repo_root=tmp_path)
        with pytest.raises(ValueError, match="finite positive"):
            colab.run_colab_pipeline(model="org/m", request_timeout=bad_val, dry_run=True, repo_root=tmp_path)
    for bad_poll in (float("nan"), float("inf"), -0.5):
        with pytest.raises(ValueError, match="finite non-negative"):
            colab.run_colab_pipeline(model="org/m", poll_seconds=bad_poll, dry_run=True, repo_root=tmp_path)


def test_compute_effective_max_wall_seconds():
    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=None, cu_budget=None, rate_cu_per_hour=None, detach=True
    ) == pytest.approx(20.0 * 3600.0)

    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=None, cu_budget=None, rate_cu_per_hour=10.0, detach=False
    ) is None

    # 100 CU / 10 CU/hr * 0.95 = 34200s; minus 200s reserve = 34000s.
    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=None, cu_budget=100.0, rate_cu_per_hour=10.0, detach=True,
        strict_budget=True, reserve_seconds=200.0,
    ) == pytest.approx(34000.0)

    for bad_rate in (None, 0.0):
        with pytest.raises(RuntimeError, match="Cannot enforce --cu-budget"):
            colab.compute_effective_max_wall_seconds(
                max_wall_hours=None, cu_budget=100.0, rate_cu_per_hour=bad_rate,
                detach=True, strict_budget=True,
            )

    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=4.0, cu_budget=1000.0, rate_cu_per_hour=10.0, detach=True
    ) == pytest.approx(4.0 * 3600.0)

    with pytest.raises(ValueError, match="max-wall-hours"):
        colab.compute_effective_max_wall_seconds(
            max_wall_hours=0.0, cu_budget=None, rate_cu_per_hour=None, detach=True
        )


def test_validate_drive_backup_dir():
    assert colab.validate_drive_backup_dir("/content/drive/MyDrive/ablator-runs") == "/content/drive/MyDrive/ablator-runs"
    for bad in (
        "",
        "MyDrive/runs",
        "/content/drive",
        "/content/drive2/runs",
        "/content/local/runs",
        "/content/drive/MyDrive/../escape",
    ):
        with pytest.raises(ValueError, match="drive-backup-dir"):
            colab.validate_drive_backup_dir(bad)


def _install_fake_colab_pkgs(
    pkg_root: Path,
    unassign_marker: Path,
    *,
    flush_marker: Path | None = None,
    unassign_mode: str = "ok",
) -> None:
    rt_dir = pkg_root / "google" / "colab"
    rt_dir.mkdir(parents=True, exist_ok=True)
    (pkg_root / "google" / "__init__.py").write_text("", encoding="utf-8")
    (rt_dir / "__init__.py").write_text("", encoding="utf-8")
    if unassign_mode == "raise":
        rt_code = "def unassign():\n    raise RuntimeError('simulated unassign error')\n"
    elif unassign_mode == "hang":
        rt_code = "import time\ndef unassign():\n    time.sleep(30)\n"
    else:
        rt_code = (
            f"from pathlib import Path\n"
            f"def unassign():\n"
            f"    Path({str(unassign_marker)!r}).write_text('unassigned\\n', encoding='utf-8')\n"
        )
    (rt_dir / "runtime.py").write_text(rt_code, encoding="utf-8")
    if flush_marker is not None:
        (rt_dir / "drive.py").write_text(
            f"from pathlib import Path\n"
            f"def flush_and_unmount():\n"
            f"    Path({str(flush_marker)!r}).write_text('flushed\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )


def test_remote_kernel_runner_executes_backs_up_scrubs_env_and_self_unassigns(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    remote_run_dir = tmp_path / "remote_run"
    drive_backup = tmp_path / "drive_backup"
    env_file = tmp_path / ".env"
    env_file.write_text("export HF_TOKEN=hf_secret_123\n", encoding="utf-8")
    driver = tmp_path / "driver.sh"
    driver.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"mkdir -p {str(remote_run_dir / 'artifacts')!r} {str(remote_run_dir / 'reports')!r}\n"
        f"echo 'run: ok' > {str(remote_run_dir / 'manifest.yaml')!r}\n"
        f"echo 'report' > {str(remote_run_dir / 'reports' / 'REPORT.md')!r}\n"
        f"echo 'huge-weights' > {str(remote_run_dir / 'artifacts' / 'model.safetensors')!r}\n"
        "echo 'driver completed cleanly'\n",
        encoding="utf-8",
    )
    driver.chmod(0o700)

    log_file = tmp_path / "job.log"
    rc_file = tmp_path / "job.rc"
    pid_file = tmp_path / "job.pid"
    status_file = tmp_path / "job_status.json"

    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-kernel-ok",
        driver_script_path=str(driver),
        log_file=str(log_file),
        rc_file=str(rc_file),
        pid_file=str(pid_file),
        env_file=str(env_file),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=60.0,
        drive_backup_dir=str(drive_backup),
    )
    runner_py = tmp_path / "runner.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert colab.KERNEL_LAUNCH_MARKER in proc.stdout
    assert not env_file.exists()
    assert rc_file.read_text(encoding="utf-8").strip() == "0"
    assert unassign_marker.is_file()

    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["state"] == "finished"
    assert st["exit_code"] == 0
    assert st["reason"] == "completed"
    assert isinstance(st["runner_pid"], int)
    assert st["updated_at"]
    assert st["drive_backup_ok"] is True

    backed_up = drive_backup / "sess-kernel-ok"
    assert (backed_up / "manifest.yaml").is_file()
    assert (backed_up / "reports" / "REPORT.md").is_file()
    assert (backed_up / "job.log").is_file()
    assert (backed_up / "job_status.json").is_file()
    backed_status = json.loads((backed_up / "job_status.json").read_text(encoding="utf-8"))
    assert backed_status["state"] == "finished"
    assert backed_status["drive_backup_ok"] is True
    assert not (backed_up / "artifacts" / "model.safetensors").exists()


def test_remote_kernel_runner_survives_enospc_in_finally_and_still_unassigns(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    env_file = tmp_path / ".env"
    env_file.write_text("export HF_TOKEN=hf_enospc_secret\n", encoding="utf-8")
    driver = tmp_path / "driver_ok.sh"
    driver.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver.chmod(0o700)

    # Point status_file into a read-only directory AFTER starting (or make status_file a directory)
    # so _write_json_atomic raises OSError inside finally; env_file cleanup and unassign() MUST still run!
    status_dir = tmp_path / "ro_status_dir"
    status_dir.mkdir()
    status_file = status_dir / "status.json"
    driver_make_ro = tmp_path / "driver_ro.sh"
    driver_make_ro.write_text(
        f"#!/usr/bin/env bash\nchmod 500 {str(status_dir)!r}\necho done\n",
        encoding="utf-8",
    )
    driver_make_ro.chmod(0o700)

    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name="sess-enospc",
        driver_script_path=str(driver_make_ro),
        log_file=str(tmp_path / "job.log"),
        rc_file=str(tmp_path / "job.rc"),
        pid_file=str(tmp_path / "job.pid"),
        env_file=str(env_file),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
    )
    runner_py = tmp_path / "runner_enospc.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    try:
        proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stderr
        assert not env_file.exists(), "HF_TOKEN env file must still be removed despite status write OSError"
        assert (tmp_path / "job.rc").read_text(encoding="utf-8").strip() == "0"
        assert unassign_marker.is_file(), "runtime.unassign() MUST still run despite status write OSError"
    finally:
        status_dir.chmod(0o700)


def test_remote_kernel_runner_enforces_max_wall_seconds_and_still_unassigns(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    env_file = tmp_path / ".env"
    env_file.write_text("export HF_TOKEN=hf_secret_timeout\n", encoding="utf-8")
    driver = tmp_path / "driver_slow.sh"
    driver.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver.chmod(0o700)

    log_file = tmp_path / "job.log"
    rc_file = tmp_path / "job.rc"
    pid_file = tmp_path / "job.pid"
    status_file = tmp_path / "job_status.json"

    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name="sess-timeout",
        driver_script_path=str(driver),
        log_file=str(log_file),
        rc_file=str(rc_file),
        pid_file=str(pid_file),
        env_file=str(env_file),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.3,
    )
    runner_py = tmp_path / "runner_timeout.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert not env_file.exists()
    assert rc_file.read_text(encoding="utf-8").strip() == "124"
    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["reason"] == "max_wall_seconds_exceeded"
    assert st["exit_code"] == 124
    assert unassign_marker.is_file()


def test_remote_kernel_runner_pull_in_progress_extends_grace_and_pull_done_exits_early(tmp_path):
    import os
    import sys
    import time

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    driver = tmp_path / "driver_fast.sh"
    driver.write_text("#!/usr/bin/env bash\necho fast\n", encoding="utf-8")
    driver.chmod(0o700)

    pull_in_progress = tmp_path / "pull_in_progress"
    pull_done = tmp_path / "pull_done"
    rc_file = tmp_path / "job.rc"
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name="sess-grace",
        driver_script_path=str(driver),
        log_file=str(tmp_path / "job.log"),
        rc_file=str(rc_file),
        pid_file=str(tmp_path / "job.pid"),
        env_file=str(tmp_path / ".env"),
        status_file=str(tmp_path / "status.json"),
        pull_in_progress_file=str(pull_in_progress),
        pull_done_file=str(pull_done),
        self_unassign=True,
        self_unassign_grace_seconds=1,
        pull_in_progress_max_seconds=30,
    )
    runner_py = tmp_path / "runner_grace.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen([sys.executable, str(runner_py)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        deadline = time.monotonic() + 10.0
        while not rc_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rc_file.is_file()
        pull_in_progress.write_text("1", encoding="utf-8")
        time.sleep(1.5)
        assert proc.poll() is None
        assert not unassign_marker.is_file()
        pull_done.write_text("1", encoding="utf-8")
        proc.wait(timeout=10.0)
        assert proc.returncode == 0
        assert unassign_marker.is_file()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.parametrize("mode", ["raise", "hang"])
def test_remote_kernel_runner_unassign_failure_or_hang_records_unconfirmed_and_exits(tmp_path, mode: str):
    import os
    import sys

    fake_pkg = tmp_path / "fake_site"
    unassign_marker = tmp_path / "unassigned.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker, unassign_mode=mode)

    driver = tmp_path / "driver_ok.sh"
    driver.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver.chmod(0o700)
    status_file = tmp_path / "status.json"
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(tmp_path / "run"),
        session_name=f"sess-u-{mode}",
        driver_script_path=str(driver),
        log_file=str(tmp_path / "job.log"),
        rc_file=str(tmp_path / "job.rc"),
        pid_file=str(tmp_path / "job.pid"),
        env_file=str(tmp_path / ".env"),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pull_in_progress"),
        pull_done_file=str(tmp_path / "pull_done"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        unassign_timeout_seconds=1.0,
    )
    runner_py = tmp_path / f"runner_{mode}.py"
    runner_py.write_text(script, encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert proc.returncode == 0, proc.stderr
    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["self_unassign_unconfirmed"] is True
    assert st["self_unassign_error"]


def test_monitor_remote_job_waits_for_kernel_finalization_drive_backup(tmp_path):
    from datetime import datetime, timezone

    class _FinalizingRunner:
        def __init__(self):
            self.recheck_calls = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            # Driver exited (alive=0) and RC is not published yet while Drive backup runs.
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            self.recheck_calls += 1
            if self.recheck_calls <= 7:
                # More than 5 polls of finalizing state — must keep waiting instead of failing at 5!
                st = {
                    "execution_mode": "kernel",
                    "state": "finalizing",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                return subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr=""
                )
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")

    fin = _FinalizingRunner()
    rc, exceeded = colab.monitor_remote_job(
        fin, "sess-fin", local_log_path=tmp_path / "fin.log", poll_seconds=0.0, stream_to_stdout=False
    )
    assert (rc, exceeded) == (0, False)
    assert fin.recheck_calls == 8


def test_colab_cli_runner_launch_kernel_runner_parses_handshake_and_sets_timeout():
    seen: list[tuple[list[str], dict]] = []

    def fake_subproc(cmd, **kwargs):
        seen.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout=f"{colab.KERNEL_LAUNCH_MARKER} pid=7777\n",
            stderr="TimeoutError: Timeout waiting for output\n",
        )

    runner = colab.ColabCliRunner(run_subprocess=fake_subproc)
    pid = runner.launch_kernel_runner("sess-k", handshake_timeout=5.0)
    assert pid == 7777
    assert seen[0][0][:5] == ["colab", "exec", "-s", "sess-k", "--timeout"]
    assert seen[0][1]["timeout"] >= 50.0

    def fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="SyntaxError")

    runner_bad = colab.ColabCliRunner(run_subprocess=fake_fail)
    with pytest.raises(RuntimeError, match=colab.KERNEL_LAUNCH_MARKER):
        runner_bad.launch_kernel_runner("sess-k")


class _DetachFakeRunner(_FakeRunner):
    def __init__(
        self,
        *,
        fail_kernel_launch: bool = False,
        fail_pull: bool = False,
        interrupt_during_pull: bool = False,
        drive_mounted: bool = False,
        probe_state: dict | None = None,
        remote_status_json: dict | None = None,
        interrupt_on_poll: bool = False,
        extra_sessions: list[colab.ColabSessionInfo] | None = None,
        active_before_alloc: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.fail_kernel_launch = fail_kernel_launch
        self.fail_pull = fail_pull
        self.interrupt_during_pull = interrupt_during_pull
        self.drive_mounted = drive_mounted
        self.extra_sessions = extra_sessions or []
        self.active_before_alloc = active_before_alloc
        self.remote_status_json = remote_status_json or {
            "state": "finished",
            "exit_code": 0,
            "remote_run_dir": "/content/ablator/runs/discovered/r9",
        }
        self.probe_state = probe_state or {
            "alive": True,
            "pid": 4321,
            "runner_alive": True,
            "runner_pid": 4300,
            "heartbeat_age_seconds": 3.0,
            "exit_code": None,
            "status": {"state": "running", "execution_mode": "kernel"},
            "log_bytes": 128,
            "log_tail": "extracting...",
        }
        self.interrupt_on_poll = interrupt_on_poll
        self.written_driver: str | None = None
        self.written_kernel_runner: str | None = None
        self.drivemount_calls: list[tuple[str, str]] = []
        self.seen_poll_offsets: list[int] = []

    def sessions(self) -> list[colab.ColabSessionInfo]:
        self.calls.append(("sessions",))
        out = list(self.preexisting_sessions)
        if self.session_info and (self.active_before_alloc or self._session_created):
            out.append(self.session_info)
        return [*out, *self.extra_sessions]

    def drivemount(self, session_name: str, mount_path: str = "/content/drive") -> None:
        self.drivemount_calls.append((session_name, mount_path))
        self.calls.append(("drivemount", session_name, mount_path))

    def launch_kernel_runner(
        self,
        session_name: str,
        *,
        runner_path: str = colab.REMOTE_KERNEL_RUNNER,
        handshake_timeout: float = colab.DEFAULT_KERNEL_HANDSHAKE_TIMEOUT,
    ) -> int:
        self.calls.append(("launch_kernel_runner", session_name, runner_path))
        if self.fail_kernel_launch:
            raise RuntimeError("kernel failed to start")
        return 4321

    def pull_run_dir(self, remote_run_dir: str, local_run_dir: Path, session_name: str, *, pull_artifacts: bool = False):
        self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
        if self.interrupt_during_pull:
            raise KeyboardInterrupt("interrupted mid-pull")
        if self.fail_pull:
            raise RuntimeError("simulated rsync pull failure")

    def ssh_run(self, session_name: str, remote_cmd: str, *, stdin_text=None, force=False, timeout=None):
        self.calls.append(("ssh_run", session_name, remote_cmd))
        if colab.REMOTE_ENV_FILE in remote_cmd and stdin_text is not None:
            self.written_env = stdin_text
        if colab.REMOTE_DRIVER_SCRIPT in remote_cmd and stdin_text is not None:
            self.written_driver = stdin_text
        if colab.REMOTE_KERNEL_RUNNER in remote_cmd and stdin_text is not None:
            self.written_kernel_runner = stdin_text
        if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout='__ABLATOR_REAP_CLEAN__ {"reaped": [], "other_new": []}\n', stderr=""
            )
        if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_HAS_ARTIFACTS__\n", stderr="")
        if "test -d /content/drive/MyDrive" in remote_cmd:
            return subprocess.CompletedProcess(args=[], returncode=0 if self.drive_mounted else 1, stdout="", stderr="")
        if "heartbeat_age_seconds" in (stdin_text or "") or "log_tail" in (stdin_text or ""):
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json.dumps(self.probe_state) + "\n", stderr=""
            )
        if colab.REMOTE_STATUS_FILE in remote_cmd:
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json.dumps(self.remote_status_json) + "\n", stderr=""
            )
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    def ssh_run_bytes(self, session_name: str, remote_cmd: str, *, force=False, timeout=None):
        if self.interrupt_on_poll:
            raise KeyboardInterrupt("user pressed Ctrl-C")
        if remote_cmd.startswith("OFF="):
            off = int(remote_cmd.split(";", 1)[0].split("=", 1)[1])
            self.seen_poll_offsets.append(off)
            chunk = b"new-bytes\n"
            total = off + len(chunk)
            payload = f"__ABLATOR_META__:{total}:0:{self.remote_rc}\n".encode() + chunk
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=payload, stderr=b"")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"full-remote-log\n", stderr=b"")


def _good_a100_session_and_hw(sess_name: str):
    return (
        colab.ColabSessionInfo(
            name=sess_name, endpoint="ep-a100", hardware="A100", shape="High-RAM", variant="GPU"
        ),
        colab.RemoteHardwareInfo(
            gpu_name="NVIDIA A100-SXM4-80GB",
            vram_mib=81920,
            driver_version="580.82.07",
            ram_bytes=167 * 1024**3,
            disk_avail_gib=235.0,
            python_version="3.13.18",
            uv_path="/usr/local/bin/uv",
        ),
    )


def test_detach_validation_rejects_non_detach_flags_and_ephemeral_unattended_outputs(tmp_path, monkeypatch):
    for kw in (
        {"max_wall_hours": 10.0},
        {"self_unassign": False},
        {"self_unassign_grace_seconds": 10},
        {"drive_backup_dir": "/content/drive/MyDrive/runs"},
        {"kernel_handshake_timeout": 8.0},
    ):
        with pytest.raises(ValueError, match="can only be used with --detach"):
            colab.run_colab_pipeline(model="org/m", detach=False, dry_run=True, repo_root=tmp_path, **kw)

    # --detach + --no-publish + self_unassign MUST be rejected even WITH --drive-backup-dir
    # because Drive backup excludes large model weights!
    with pytest.raises(ValueError, match="destroy exported model weights"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            no_publish=True,
            drive_backup_dir="/content/drive/MyDrive/runs",
            dry_run=True,
            repo_root=tmp_path,
        )

    # --detach with [7] publish MUST require explicit --hf-token-all-phases opt-in so token isolation
    # is never silently weakened compared to foreground two-phase late token delivery.
    with pytest.raises(ValueError, match="hf-token-all-phases"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            dry_run=True,
            repo_root=tmp_path,
        )

    # --max-wall-hours > 23.0 must be rejected to keep headroom inside Colab's 24h cap.
    with pytest.raises(ValueError, match="max-wall-hours"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            hf_token_all_phases=True,
            max_wall_hours=23.5,
            dry_run=True,
            repo_root=tmp_path,
        )

    # --detach live run without HF_TOKEN MUST be rejected before allocating even with --drive-backup-dir.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(colab, "read_local_hf_token", lambda: None)
    fake = _DetachFakeRunner()
    with pytest.raises(RuntimeError, match="requires HF_TOKEN"):
        colab.run_colab_pipeline(
            model="org/m",
            detach=True,
            hf_token_all_phases=True,
            drive_backup_dir="/content/drive/MyDrive/runs",
            repo_root=tmp_path,
            runner=fake,
        )
    assert not any(c[0] == "new_session" for c in fake.calls)


def test_detach_mode_launches_kernel_keeps_session_hides_token_and_mounts_drive(tmp_path, monkeypatch, capsys):
    secret = "hf_detach_secret_98765"
    monkeypatch.setenv("HF_TOKEN", secret)
    sess_info, hw = _good_a100_session_and_hw("sess-det")
    fake = _DetachFakeRunner(session_info=sess_info, hw=hw, drive_mounted=False, active_before_alloc=False)

    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        gpu=None,
        run_dir="runs/test/detach-ok",
        session_name="sess-det",
        detach=True,
        hf_token_all_phases=True,
        cu_budget=200.0,
        drive_backup_dir="/content/drive/MyDrive/ablator-runs",
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    assert fake.written_env is not None and secret in fake.written_env
    assert fake.written_kernel_runner is not None and secret not in fake.written_kernel_runner
    assert fake.written_driver is not None and 'mv -f "${RC_FILE}.tmp"' not in fake.written_driver
    assert fake.drivemount_calls == [("sess-det", "/content/drive")]
    assert ("launch_kernel_runner", "sess-det", colab.REMOTE_KERNEL_RUNNER) in fake.calls
    assert not any(c[0] == "stop_session" for c in fake.calls)

    rec = json.loads((tmp_path / "runs/test/detach-ok/colab_session.json").read_text(encoding="utf-8"))
    assert secret not in json.dumps(rec)
    assert rec["detached"] is True
    assert rec["execution_mode"] == "kernel"
    assert rec["remote_pid"] == 4321
    assert rec["self_unassign"] is True
    assert rec["session_stopped"] is False
    # Budget 200 CU / 10 CU/hr * 0.95 = 68400s minus reserve (~1920s including pull_in_progress_max) -> ~66480s.
    assert 65000.0 < rec["max_wall_seconds"] < 67000.0


def test_detach_mode_stops_session_if_kernel_launch_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    sess_info, hw = _good_a100_session_and_hw("sess-det-fail")
    fake = _DetachFakeRunner(session_info=sess_info, hw=hw, fail_kernel_launch=True, active_before_alloc=False)

    rc = colab.run_colab_pipeline(
        model="meta-models/Muse-Glimmer-1.5-30B",
        run_dir="runs/test/detach-fail",
        session_name="sess-det-fail",
        detach=True,
        hf_token_all_phases=True,
        repo_root=tmp_path,
        runner=fake,
    )
    assert rc == 1
    assert ("stop_session", "sess-det-fail") in fake.calls


def test_status_attach_pull_and_stop_lifecycle(tmp_path, capsys):
    sess_info, hw = _good_a100_session_and_hw("sess-life")
    other_sess = colab.ColabSessionInfo(
        name="my-personal-notebook", endpoint="ep-other", hardware="T4", shape="Standard", variant="GPU"
    )
    run_dir = tmp_path / "runs/m/r1"
    run_dir.mkdir(parents=True)
    (run_dir / "colab_job.log").write_bytes(b"already-have-")
    (run_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-life",
                "model": "org/m",
                "run_dir": "runs/m/r1",
                "detached": True,
                "self_unassign": True,
                "keep_session": False,
                "pull_artifacts": True,
                "usage_before": {"balance_cu": 1000.0},
            }
        ),
        encoding="utf-8",
    )

    # 1. status (specific session, stale heartbeat warning, and skipping non-ablator session SSH probe)
    stale_probe = {
        "alive": True,
        "pid": 4321,
        "runner_alive": True,
        "runner_pid": 4300,
        "heartbeat_age_seconds": 250.0,
        "exit_code": None,
        "status": {"state": "running", "execution_mode": "kernel"},
        "log_bytes": 128,
        "log_tail": "extracting...",
    }
    fake_stale = _DetachFakeRunner(session_info=sess_info, hw=hw, probe_state=stale_probe)
    assert colab.colab_status(session_name="sess-life", repo_root=tmp_path, runner=fake_stale) == 0
    captured_stale = capsys.readouterr()
    assert "heartbeat_age=250.0s" in captured_stale.out
    assert "appears dead/stale" in captured_stale.err

    fake_list = _DetachFakeRunner(session_info=sess_info, hw=hw, extra_sessions=[other_sess])
    assert colab.colab_status(repo_root=tmp_path, runner=fake_list) == 0
    list_out = capsys.readouterr().out
    assert "non-ablator session; skipping SSH probe" in list_out
    assert not any(c[0] == "ssh_run" and c[1] == "my-personal-notebook" for c in fake_list.calls)

    # 2. --run-dir without colab_session.json must NEVER guess an unrelated active session!
    empty_dir = tmp_path / "runs/m/no-record"
    empty_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="refusing to guess"):
        colab.colab_stop(run_dir=str(empty_dir), repo_root=tmp_path, runner=_DetachFakeRunner(session_info=sess_info, hw=hw))

    with pytest.raises(ValueError, match="does not match"):
        colab.colab_stop(session_name="wrong-sess", run_dir=str(run_dir), repo_root=tmp_path, runner=fake_stale)

    # 3. attach interrupted mid-poll detaches WITHOUT stopping session
    fake_int = _DetachFakeRunner(session_info=sess_info, hw=hw, interrupt_on_poll=True)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_int) == 0
    assert not any(c[0] == "stop_session" for c in fake_int.calls)
    capsys.readouterr()

    # 3b. attach interrupted MID-PULL clears per-pull marker AND returns 130 (not 0)!
    fake_int_pull = _DetachFakeRunner(session_info=sess_info, hw=hw, interrupt_during_pull=True)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_int_pull) == 130
    int_pull_err = capsys.readouterr().err
    assert "Interrupted during artifact pull" in int_pull_err
    assert "continues running" not in int_pull_err
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_int_pull.calls)
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_int_pull.calls)

    # 4. attach with FAILED pull must NOT touch pull_done, clears per-pull marker, and returns non-zero!
    fake_pull_fail = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0, fail_pull=True)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_pull_fail) == 1
    assert any(c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull_fail.calls)
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull_fail.calls)
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_pull_fail.calls)

    # 5. attach with pull_artifacts=None MUST inherit rec["pull_artifacts"]=True, resume offset, and touch pull_done!
    fake_done = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0)
    assert colab.colab_attach(session_name="sess-life", poll_seconds=0.01, repo_root=tmp_path, runner=fake_done) == 0
    pull_calls = [c for c in fake_done.calls if c[0] == "pull_run_dir"]
    assert pull_calls and pull_calls[-1][3] is True
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_done.calls)
    assert not any(c[0] == "stop_session" for c in fake_done.calls)
    assert (run_dir / "colab_remote_status.json").is_file()

    # 6. attach on a --detach --keep-session record must NOT stop the session automatically!
    keep_dir = tmp_path / "runs/m/keep"
    keep_dir.mkdir(parents=True)
    (keep_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-keep",
                "model": "org/m",
                "run_dir": "runs/m/keep",
                "detached": True,
                "self_unassign": False,
                "keep_session": True,
            }
        ),
        encoding="utf-8",
    )
    keep_sess, keep_hw = _good_a100_session_and_hw("sess-keep")
    fake_keep = _DetachFakeRunner(session_info=keep_sess, hw=keep_hw, remote_rc=0)
    assert colab.colab_attach(session_name="sess-keep", poll_seconds=0.01, repo_root=tmp_path, runner=fake_keep) == 0
    assert not any(c[0] == "stop_session" for c in fake_keep.calls)

    # 7. standalone pull uses per-pull marker AND discovers remote_run_dir from remote status JSON when no record
    no_rec_sess, no_rec_hw = _good_a100_session_and_hw("sess-norec")
    fake_pull = _DetachFakeRunner(session_info=no_rec_sess, hw=no_rec_hw)
    assert colab.colab_pull(session_name="sess-norec", repo_root=tmp_path, runner=fake_pull) == 0
    assert any(c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull.calls)
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_pull.calls)
    pull_discovered = [c for c in fake_pull.calls if c[0] == "pull_run_dir"]
    assert pull_discovered and pull_discovered[0][1] == "/content/ablator/runs/discovered/r9"

    # 8. stop (active and already-inactive both update local record)
    fake_stop = _DetachFakeRunner(session_info=sess_info, hw=hw)
    assert colab.colab_stop(session_name="sess-life", repo_root=tmp_path, runner=fake_stop) == 0
    assert ("stop_session", "sess-life") in fake_stop.calls
    updated = json.loads((run_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert updated["session_stopped"] is True

    fake_stop_gone = _DetachFakeRunner(session_info=None, hw=hw)
    assert colab.colab_stop(session_name="sess-life", repo_root=tmp_path, runner=fake_stop_gone) == 0


def test_run_colab_sh_detach_dry_run_and_subcommands():
    proc = subprocess.run(
        [
            "bash", str(RUN_COLAB_SH), "meta-models/Muse-Glimmer-1.5-30B",
            "--detach",
            "--hf-token-all-phases",
            "--reasoning-effort", "low",
            "--capability-tasks", "leaderboard_mmlu_pro",
            "--capability-limit", "500",
            "--drive-backup-dir", "/content/drive/MyDrive/ablator-runs",
            "--cu-budget", "1000",
            "--dry-run",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "detached Jupyter kernel (--detach)" in proc.stdout
    assert "Remote self-unassign: True" in proc.stdout
    assert "Drive backup target: /content/drive/MyDrive/ablator-runs/" in proc.stdout

    for subcmd in ("status", "attach", "pull", "stop"):
        p_help = subprocess.run(
            ["bash", str(RUN_COLAB_SH), subcmd, "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_help.returncode == 0, p_help.stderr


def test_remote_kernel_runner_preserves_vm_on_publish_failure_and_respects_cu_budget(tmp_path):
    import os
    import sys

    # 1. Without --cu-budget: publish failure with exported weights skips self-unassign and records recovery state.
    fake_pkg = tmp_path / "fake_site_1"
    unassign_marker = tmp_path / "unassigned_1.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    remote_run_dir = tmp_path / "run_pubfail"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    driver_fail = tmp_path / "driver_pubfail.sh"
    driver_fail.write_text("#!/usr/bin/env bash\necho 'publish 403'\nexit 2\n", encoding="utf-8")
    driver_fail.chmod(0o700)

    drive_backup = tmp_path / "drive_pubfail"
    status_file = tmp_path / "status_1.json"
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pubfail-det",
        driver_script_path=str(driver_fail),
        log_file=str(tmp_path / "job_1.log"),
        rc_file=str(tmp_path / "job_1.rc"),
        pid_file=str(tmp_path / "job_1.pid"),
        env_file=str(tmp_path / ".env_1"),
        status_file=str(status_file),
        pull_in_progress_file=str(tmp_path / "pip_1"),
        pull_done_file=str(tmp_path / "pd_1"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_dir=str(drive_backup),
        will_publish=True,
        discard_artifacts=False,
        cu_budget_enforced=False,
    )
    runner_py = tmp_path / "runner_pubfail.py"
    runner_py.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run([sys.executable, str(runner_py)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert proc.returncode == 0, proc.stderr
    assert not unassign_marker.is_file(), "VM must be preserved when publish fails with exported weights"
    st = json.loads(status_file.read_text(encoding="utf-8"))
    assert st["state"] == "preserved_for_publish_recovery"
    assert st["preserved_for_publish_recovery"] is True
    backed_st = json.loads((drive_backup / "sess-pubfail-det" / "status_1.json").read_text(encoding="utf-8"))
    assert backed_st["state"] == "preserved_for_publish_recovery"
    assert backed_st["drive_backup_ok"] is True

    # 2. With --cu-budget enforced: holds VM until budget deadline (or pull_done), then unassigns cleanly.
    fake_pkg2 = tmp_path / "fake_site_2"
    unassign_marker2 = tmp_path / "unassigned_2.flag"
    _install_fake_colab_pkgs(fake_pkg2, unassign_marker2)
    script2 = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pubfail-budget",
        driver_script_path=str(driver_fail),
        log_file=str(tmp_path / "job_2.log"),
        rc_file=str(tmp_path / "job_2.rc"),
        pid_file=str(tmp_path / "job_2.pid"),
        env_file=str(tmp_path / ".env_2"),
        status_file=str(tmp_path / "status_2.json"),
        pull_in_progress_file=str(tmp_path / "pip_2"),
        pull_done_file=str(tmp_path / "pd_2"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.8,
        will_publish=True,
        discard_artifacts=False,
        cu_budget_enforced=True,
    )
    runner_py2 = tmp_path / "runner_pubfail_budget.py"
    runner_py2.write_text(script2, encoding="utf-8")
    env2 = dict(os.environ)
    env2["PYTHONPATH"] = f"{fake_pkg2}:{env2.get('PYTHONPATH', '')}"
    proc2 = subprocess.run([sys.executable, str(runner_py2)], capture_output=True, text=True, env=env2, timeout=15, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert unassign_marker2.is_file(), "Budget-enforced recovery wait must unassign once budget deadline hits"


def test_launch_kernel_runner_streams_and_detaches_immediately_on_handshake(tmp_path):
    import sys
    import time

    # Spawn a real Python process simulating `colab exec` that prints the handshake line immediately
    # and then stays open (as `colab exec` does while waiting on a long-running kernel cell) until SIGINT.
    sim_exec = tmp_path / "sim_colab.py"
    sigint_flag = tmp_path / "got_sigint.flag"
    sim_exec.write_text(
        "import signal, sys, time\n"
        f"FLAG = {str(sigint_flag)!r}\n"
        "def _h(s, f):\n"
        "    open(FLAG, 'w').write('sigint\\n')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGINT, _h)\n"
        "sys.stdin.read()\n"
        f"print('{colab.KERNEL_LAUNCH_MARKER} pid=91234', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    def _fake_popen(cmd, **kwargs):
        return subprocess.Popen([sys.executable, str(sim_exec)], **kwargs)

    runner = colab.ColabCliRunner(popen_subprocess=_fake_popen)
    t0 = time.monotonic()
    pid = runner.launch_kernel_runner("sess-stream", handshake_timeout=30.0)
    elapsed = time.monotonic() - t0
    assert pid == 91234
    assert elapsed < 5.0, f"Expected immediate detach on handshake, took {elapsed:.2f}s"
    assert sigint_flag.is_file(), "launch_kernel_runner should send SIGINT for clean colab exec teardown"


def test_attach_no_self_unassign_preserves_vm_on_pull_failure_and_finalization_tolerates_ssh_errors(tmp_path, capsys):
    from datetime import datetime, timezone

    # 1. attach on --no-self-unassign with failed pull must retry 3x and NOT stop the VM (protect unpublished weights!).
    sess_info, hw = _good_a100_session_and_hw("sess-noself")
    run_dir = tmp_path / "runs/m/noself"
    run_dir.mkdir(parents=True)
    (run_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-noself",
                "model": "org/m",
                "run_dir": "runs/m/noself",
                "detached": True,
                "self_unassign": False,
                "keep_session": False,
                "will_publish": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    fake_fail = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0, fail_pull=True)
    rc = colab.colab_attach(session_name="sess-noself", poll_seconds=0.0, repo_root=tmp_path, runner=fake_fail)
    assert rc == 1
    pull_calls = [c for c in fake_fail.calls if c[0] == "pull_run_dir"]
    assert len(pull_calls) == 3
    assert not any(c[0] == "stop_session" for c in fake_fail.calls)
    rec = json.loads((run_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec["session_preserved_for_pull_recovery"] is True

    # 2. standalone colab_pull inherits rec["pull_artifacts"]=True when pull_artifacts=None.
    fake_pull_inh = _DetachFakeRunner(session_info=sess_info, hw=hw)
    assert colab.colab_pull(session_name="sess-noself", repo_root=tmp_path, runner=fake_pull_inh) == 0
    inh_calls = [c for c in fake_pull_inh.calls if c[0] == "pull_run_dir"]
    assert inh_calls and inh_calls[0][3] is True

    # 3. colab_status list mode also emits stale/dead kernel runner WARNING.
    stale_probe = {
        "alive": True,
        "pid": 4321,
        "runner_alive": False,
        "runner_pid": 4300,
        "heartbeat_age_seconds": 300.0,
        "exit_code": None,
        "status": {"state": "running", "execution_mode": "kernel"},
        "log_bytes": 128,
        "log_tail": "running...",
    }
    fake_list_stale = _DetachFakeRunner(session_info=sess_info, hw=hw, probe_state=stale_probe)
    assert colab.colab_status(repo_root=tmp_path, runner=fake_list_stale) == 0
    assert "appears dead/stale" in capsys.readouterr().err

    # 4. monitor_remote_job finalization wait tolerates transient SSH timeouts & failures without counting misses,
    # refreshes proxy tokens via sessions(), and triggers on_finalizing callback.
    class _FlakyFinalizingRunner:
        def __init__(self):
            self.calls = 0
            self.refreshes = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def sessions(self):
            self.refreshes += 1
            return [sess_info]

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=30)
            if self.calls <= 6:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="proxy 401")
            if self.calls == 7:
                st = {
                    "execution_mode": "kernel",
                    "state": "finalizing",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")

    flaky = _FlakyFinalizingRunner()
    finalizing_callbacks: list[bool] = []
    rc_f, exc_f = colab.monitor_remote_job(
        flaky,
        "sess-noself",
        local_log_path=tmp_path / "flaky_fin.log",
        poll_seconds=0.0,
        stream_to_stdout=False,
        on_finalizing=lambda: finalizing_callbacks.append(True),
    )
    assert (rc_f, exc_f) == (0, False)
    assert flaky.refreshes == 6
    assert finalizing_callbacks == [True]



def test_remote_kernel_runner_drive_split_timeouts_and_clean_budget_race(tmp_path):
    import os
    import sys

    fake_pkg = tmp_path / "fake_pkgs"
    remote_run_dir = tmp_path / "remote_run"
    remote_run_dir.mkdir(parents=True, exist_ok=True)
    (remote_run_dir / "manifest.yaml").write_text("model: org/m\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(fake_pkg)

    # 1. Separate Drive copy vs flush timeouts: a slow copy (1.5s of 2.5s copy timeout) still gets
    #    the full flush timeout (2.5s) so a 1.5s flush succeeds (total 3.0s > copy_timeout 2.5s).
    #    Skip host-global os.sync() in the test subprocess so parallel xdist disk I/O never flakes it.
    u_split = tmp_path / "unassigned_split.flag"
    _install_fake_colab_pkgs(fake_pkg, u_split)
    (fake_pkg / "google" / "colab" / "drive.py").write_text(
        "import time\ndef flush_and_unmount():\n    time.sleep(1.5)\n",
        encoding="utf-8",
    )
    driver_ok = tmp_path / "driver_ok_split.sh"
    driver_ok.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok.chmod(0o700)
    st_split = tmp_path / "st_split.json"
    script_split_raw = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-drv-split",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_split.log"),
        rc_file=str(tmp_path / "rc_split"),
        pid_file=str(tmp_path / "pid_split"),
        env_file=str(tmp_path / "env_split"),
        status_file=str(st_split),
        pull_in_progress_file=str(tmp_path / "pip_split"),
        pull_in_progress_dir=str(tmp_path / "pip_split.d"),
        pull_done_file=str(tmp_path / "pd_split"),
        budget_stop_file=str(tmp_path / "bs_split"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_timeout_seconds=2.5,
        drive_flush_timeout_seconds=2.5,
        drive_backup_dir=str(tmp_path / "drv_split"),
    )
    assert script_split_raw.count("os.sync()") == 2
    script_split = (
        script_split_raw.replace('str(drive_dir).startswith("/content/drive/")', "True")
        .replace("os.sync()", "pass")
        .replace(
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
            "time.sleep(1.5); _backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
        )
    )
    runner_split = tmp_path / "runner_split.py"
    runner_split.write_text(script_split, encoding="utf-8")
    p_split = subprocess.run([sys.executable, str(runner_split)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_split.returncode == 0, p_split.stderr
    assert u_split.is_file()
    st_split_obj = json.loads(st_split.read_text(encoding="utf-8"))
    assert st_split_obj["drive_backup_ok"] is True
    assert st_split_obj["drive_flushed"] is True

    # 2. Clean completion (exit_code=0) racing with budget_stop_file preserves reason="completed",
    #    records budget_stop_observed=True, and still forces self-unassign.
    u_race = tmp_path / "unassigned_race.flag"
    _install_fake_colab_pkgs(fake_pkg, u_race)
    bs_race = tmp_path / "bs_race"
    st_race = tmp_path / "st_race.json"
    driver_race = tmp_path / "driver_race.sh"
    driver_race.write_text(f"#!/usr/bin/env bash\ntouch {shlex.quote(str(bs_race))}\nexit 0\n", encoding="utf-8")
    driver_race.chmod(0o700)
    script_race = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-bud-race",
        driver_script_path=str(driver_race),
        log_file=str(tmp_path / "job_race.log"),
        rc_file=str(tmp_path / "rc_race"),
        pid_file=str(tmp_path / "pid_race"),
        env_file=str(tmp_path / "env_race"),
        status_file=str(st_race),
        pull_in_progress_file=str(tmp_path / "pip_race"),
        pull_in_progress_dir=str(tmp_path / "pip_race.d"),
        pull_done_file=str(tmp_path / "pd_race"),
        budget_stop_file=str(bs_race),
        self_unassign=False,
        recovery_hold_seconds=30.0,
    )
    runner_race = tmp_path / "runner_race.py"
    runner_race.write_text(script_race, encoding="utf-8")
    p_race = subprocess.run([sys.executable, str(runner_race)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_race.returncode == 0, p_race.stderr
    assert u_race.is_file(), "budget_stop_file must still force unassign even on exit_code=0"
    st_race_obj = json.loads(st_race.read_text(encoding="utf-8"))
    assert st_race_obj["exit_code"] == 0
    assert st_race_obj["reason"] == "completed"
    assert st_race_obj["budget_stop_observed"] is True


def test_reaper_timeout_missing_pid_and_survivors_fail_closed(tmp_path, monkeypatch):
    import sys

    monkeypatch.setenv("HF_TOKEN", "hf_reaper_secret")
    good_sess, good_hw = _good_a100_session_and_hw("sess-reap-sec")

    # 1. Reaper subprocess TimeoutExpired aborts HF_TOKEN upload, skips pull, and preserves VM.
    class _ReapTimeoutRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_REAP_SURVIVORS__" in (stdin_text or ""):
                raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=timeout or 30)
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_to = _ReapTimeoutRunner(session_info=good_sess, hw=good_hw)
    rc_to = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/reap-timeout",
        session_name="sess-reap-sec",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_to,
    )
    assert rc_to == 1
    assert r_to.written_env is None, "HF_TOKEN MUST NOT be uploaded when reaper times out"
    assert not any(c[0] == "pull_run_dir" for c in r_to.calls)
    assert ("stop_session", "sess-reap-sec") not in r_to.calls
    rec_to = json.loads((tmp_path / "runs/test/reap-timeout/colab_session.json").read_text(encoding="utf-8"))
    assert rec_to["driver_stop_verified"] is False
    assert rec_to["recovery_skipped_unverified_stop"] is True

    # 2. Remote Phase-A reap script fails closed on missing PID file, missing metadata, and live survivors.
    pid_f = tmp_path / "drv.pid"
    pid_meta_f = tmp_path / "drv.pid.meta"
    base_f = tmp_path / "base.json"
    base_f.write_text("[]", encoding="utf-8")
    fake_proc = tmp_path / "proc_view"
    fake_proc.mkdir()
    test_nonce = "reapsecnonce1234567890"
    reap_script = colab._build_remote_phase_a_reap_script(
        driver_nonce=test_nonce,
        pid_file=str(pid_f),
        pid_meta_file=str(pid_meta_f),
        baseline_file=str(base_f),
        term_wait_seconds=0.1,
        kill_wait_seconds=0.1,
        proc_root=str(fake_proc),
    )
    p_miss = subprocess.run([sys.executable, "-c", reap_script], capture_output=True, text=True, check=False)
    assert p_miss.returncode == 1 and "__ABLATOR_REAP_MISSING_PID__" in p_miss.stderr

    # Synthetic unkillable survivor in fake_proc (kill returns cleanly in mock, proc entry stays alive -> exit 1).
    pid_f.write_text("999999\n", encoding="utf-8")
    pid_meta_f.write_text(json.dumps({"pid": 999999, "starttime": 1, "driver_nonce": test_nonce}), encoding="utf-8")
    surv_dir = fake_proc / "888888"
    surv_dir.mkdir()
    (surv_dir / "stat").write_text("888888 (py) S 1 1 1 0 0 0 0 0 0 0 0 0 0 0 20 0 1 0 2 0 0\n", encoding="utf-8")
    (surv_dir / "environ").write_bytes(f"{colab.REMOTE_DRIVER_NONCE_ENV}={test_nonce}\x00".encode())
    mock_reap = "import os\nos.kill = lambda pid, sig: None\n" + reap_script
    p_surv = subprocess.run([sys.executable, "-c", mock_reap], capture_output=True, text=True, check=False)
    assert p_surv.returncode == 1 and "__ABLATOR_REAP_SURVIVORS__" in p_surv.stderr


def test_credential_scrub_verification_and_token_file_0600_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_scrub_secret")
    good_sess, good_hw = _good_a100_session_and_hw("sess-scrub-sec")

    # 1. Real bash execution: upload writes mode 0600 and scrub actually deletes the file.
    env_f = tmp_path / "remote.env"
    env_lock = tmp_path / "remote.env.lock"
    env_cancel = tmp_path / "remote.env.cancel"
    nonce = "scrubnonce123456"
    p_up = subprocess.run(
        [
            "bash",
            "-c",
            colab._build_remote_env_upload_cmd(
                remote_path=str(env_f),
                upload_nonce=nonce,
                env_lock_file=str(env_lock),
                env_cancel_dir=str(env_cancel),
            ),
        ],
        input="export HF_TOKEN=secret\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_up.returncode == 0, p_up.stderr
    assert (env_f.stat().st_mode & 0o777) == 0o600
    scrub_cmd = colab._build_remote_env_scrub_cmd(
        remote_path=str(env_f),
        upload_nonce=nonce,
        env_lock_file=str(env_lock),
        env_cancel_dir=str(env_cancel),
    )
    p_sc = subprocess.run(["bash", "-c", scrub_cmd], capture_output=True, text=True, check=False)
    assert p_sc.returncode == 0, p_sc.stderr
    assert not env_f.exists(), "Credential scrub command must actually delete REMOTE_ENV_FILE"

    # 2. Failed scrub after partial upload records env_scrub_verified=False and token_possibly_resident=True.
    class _ScrubFailRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.scrub_cmds: list[tuple[str, bool]] = []

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_ENV_FILE in remote_cmd and stdin_text is not None:
                raise RuntimeError("partial upload timeout")
            if colab.REMOTE_ENV_FILE in remote_cmd and "rm -f" in remote_cmd:
                self.scrub_cmds.append((remote_cmd, force))
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="permission denied")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    capsys.readouterr()
    r_sf = _ScrubFailRunner(session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/scrub-fail",
        session_name="sess-scrub-sec",
        hf_token_all_phases=True,
        keep_session=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sf,
    ) == 1
    assert r_sf.scrub_cmds and any(force for _, force in r_sf.scrub_cmds)
    rec_sf = json.loads((tmp_path / "runs/test/scrub-fail/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sf["env_scrub_verified"] is False
    assert rec_sf["token_possibly_resident"] is True
    assert "CRITICAL" in capsys.readouterr().err


def test_budget_overrides_keep_session_explicit_session_non_ablator_and_probe_fail_closed(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HF_TOKEN", "hf_budget_sec")
    good_sess, good_hw = _good_a100_session_and_hw("sess-bud-sec")

    # 1. CU budget exhaustion OVERRIDES --keep-session and stops the VM.
    class _KeepBudgetHitRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.u_calls = 0

        def usage(self):
            self.u_calls += 1
            bal = 1000.0 if self.u_calls <= 3 else 940.0
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_kb = _KeepBudgetHitRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/budget-keep",
        session_name="sess-bud-sec",
        cu_budget=50.0,
        keep_session=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kb,
    ) == 124
    assert ("stop_session", "sess-bud-sec") in r_kb.calls
    rec_kb = json.loads((tmp_path / "runs/test/budget-keep/colab_session.json").read_text(encoding="utf-8"))
    assert rec_kb["keep_session_overridden_by_budget"] is True

    # 2. TOCTOU allocation failure on an EXPLICIT --session name MUST NOT stop that session.
    class _ExplicitToctouRunner(_FakeRunner):
        def __init__(self):
            super().__init__()
            self._after_race = False

        def new_session(self, profile, session_name):
            self._after_race = True
            raise RuntimeError("session 'sess-bud-sec' already exists")

        def sessions(self):
            return [good_sess] if self._after_race else []

    r_toctou = _ExplicitToctouRunner()
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/explicit-toctou",
        session_name="sess-bud-sec",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_toctou,
    ) == 1
    assert not any(c[0] == "stop_session" for c in r_toctou.calls)

    # 3. Sole non-ablator session MUST NOT be auto-selected when --session is omitted.
    nb_sess, nb_hw = _good_a100_session_and_hw("my-personal-notebook")
    r_nb = _DetachFakeRunner(session_info=nb_sess, hw=nb_hw)
    with pytest.raises(RuntimeError, match="does not appear to be an ablator session"):
        colab.colab_stop(repo_root=tmp_path, runner=r_nb)
    assert not any(c[0] == "stop_session" for c in r_nb.calls)

    # 4. Artifact probe SSH failure / exception MUST return None (unknown), never False (no weights).
    class _ProbeErrorRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh lost")

    class _ProbeExcRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            raise RuntimeError("network down")

    assert colab._probe_remote_exported_artifacts(_ProbeErrorRunner(), "s", "/x") is None
    assert colab._probe_remote_exported_artifacts(_ProbeExcRunner(), "s", "/x") is None


def test_remote_kernel_runner_killpg_reaps_driver_children(tmp_path):
    import os
    import shlex
    import sys
    import time

    fake_pkg = tmp_path / "fake_pkgs_pg"
    u_pg = tmp_path / "unassigned_pg.flag"
    _install_fake_colab_pkgs(fake_pkg, u_pg)
    remote_run_dir = tmp_path / "remote_run_pg"
    remote_run_dir.mkdir(parents=True, exist_ok=True)
    stubborn_pid_file = tmp_path / "stubborn.pid"
    bs_pg = tmp_path / "bs_pg"
    driver_stubborn = tmp_path / "driver_stubborn.sh"
    driver_stubborn.write_text(
        "#!/usr/bin/env bash\n"
        f'{shlex.quote(sys.executable)} -c "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)" &\n'
        f"echo $! > {shlex.quote(str(stubborn_pid_file))}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    driver_stubborn.chmod(0o700)
    script_pg = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pg-kill",
        driver_script_path=str(driver_stubborn),
        log_file=str(tmp_path / "job_pg.log"),
        rc_file=str(tmp_path / "rc_pg"),
        pid_file=str(tmp_path / "pid_pg"),
        env_file=str(tmp_path / "env_pg"),
        status_file=str(tmp_path / "st_pg.json"),
        pull_in_progress_file=str(tmp_path / "pip_pg"),
        pull_in_progress_dir=str(tmp_path / "pip_pg.d"),
        pull_done_file=str(tmp_path / "pd_pg"),
        budget_stop_file=str(bs_pg),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
    ).replace("grace_sec=15.0", "grace_sec=0.3")
    runner_pg = tmp_path / "runner_pg.py"
    runner_pg.write_text(script_pg, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(fake_pkg)
    p_pg = subprocess.run([sys.executable, str(runner_pg)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_pg.returncode == 0, p_pg.stderr
    stubborn_pid = int(stubborn_pid_file.read_text(encoding="utf-8").strip())
    try:
        deadline = time.monotonic() + 2.0
        dead = False
        while time.monotonic() < deadline:
            try:
                os.kill(stubborn_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            try:
                if " Z " in Path(f"/proc/{stubborn_pid}/stat").read_text(encoding="utf-8", errors="replace"):
                    dead = True
                    break
            except OSError:
                dead = True
                break
            time.sleep(0.05)
        assert dead, f"driver grandchild pid={stubborn_pid} survived killpg escalation"
    finally:
        try:
            os.kill(stubborn_pid, 9)
        except OSError:
            pass
