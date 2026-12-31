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
    (repo / ".gitignore").write_text(".env\n.venv/\nvendor/*/\n/runs/\nreports/*\n", encoding="utf-8")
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
            "src/app.py",
            "src/runs/helper.py",
        ],
        cwd=str(repo),
        check=True,
    )
    # Tracked files matching .gitignore must still be preserved by list_sync_files.
    subprocess.run(["git", "add", "-f", "reports/sample.json"], cwd=str(repo), check=True)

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


def test_phase_b_fail_closed_reap_exception_recovery_budget_exceeded_pull_and_orphan_warning(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_round4_secret")
    good_sess = colab.ColabSessionInfo(
        name="sess-r4", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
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

    # 1. Phase A reap failure (survivors remain after SIGKILL!) MUST abort HF_TOKEN upload (fail-closed),
    #    MUST NOT pull concurrently while survivors are running, and MUST preserve the session for manual recovery!
    class _ReapFailRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_REAP_SURVIVORS__" in (stdin_text or ""):
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_reap = _ReapFailRunner(session_info=good_sess, hw=good_hw)
    rc_reap = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/reap-fail",
        session_name="sess-r4",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_reap,
    )
    assert rc_reap == 1
    assert r_reap.written_env is None, "HF_TOKEN MUST NOT be uploaded when descendant cleanup fails"
    assert not any(c[0] == "pull_run_dir" for c in r_reap.calls), "Must not pull concurrently while Phase A survivors remain"
    assert ("stop_session", "sess-r4") not in r_reap.calls, "Must preserve session when Phase A stop is unverified"
    rec_reap = json.loads((tmp_path / "runs/test/reap-fail/colab_session.json").read_text(encoding="utf-8"))
    assert rec_reap["recovery_skipped_unverified_stop"] is True
    assert rec_reap["session_preserved_for_pull_recovery"] is True

    # 1b. Phase A reaper ssh_run raising (e.g. subprocess.TimeoutExpired) MUST ALSO be treated as an
    #     unverified Phase A stop (no HF_TOKEN upload, no concurrent pull, session preserved)!
    class _ReapTimeoutRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_REAP_SURVIVORS__" in (stdin_text or ""):
                raise subprocess.TimeoutExpired(cmd="colab ssh", timeout=45)
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_reap_to = _ReapTimeoutRunner(session_info=good_sess, hw=good_hw)
    rc_reap_to = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/reap-timeout",
        session_name="sess-r4",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_reap_to,
    )
    assert rc_reap_to == 1
    assert r_reap_to.written_env is None, "HF_TOKEN MUST NOT be uploaded when reaper times out"
    assert not any(c[0] == "pull_run_dir" for c in r_reap_to.calls), "Must not pull concurrently on reaper timeout"
    assert ("stop_session", "sess-r4") not in r_reap_to.calls, "Must preserve session on unverified reaper timeout"
    rec_reap_to = json.loads((tmp_path / "runs/test/reap-timeout/colab_session.json").read_text(encoding="utf-8"))
    assert rec_reap_to["driver_stop_verified"] is False
    assert "timed out" in rec_reap_to["driver_stop_error"].lower()
    assert rec_reap_to["recovery_skipped_unverified_stop"] is True
    assert rec_reap_to["session_preserved_for_pull_recovery"] is True

    # 2. Exception during Phase B token upload still scrubs REMOTE_ENV_FILE (in case partial write occurred)
    #    AND routes into pull recovery instead of destroying weights!
    class _PhaseBExceptionRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.env_scrub_calls = 0

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_ENV_FILE in remote_cmd and stdin_text is not None:
                raise RuntimeError("transient ssh error uploading token")
            if "rm -f" in remote_cmd and colab.REMOTE_ENV_FILE in remote_cmd:
                self.env_scrub_calls += 1
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_pb = _PhaseBExceptionRunner(session_info=good_sess, hw=good_hw)
    rc_pb = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pb-exc",
        session_name="sess-r4",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pb,
    )
    assert rc_pb == 1
    assert r_pb.env_scrub_calls == 1, "REMOTE_ENV_FILE MUST be scrubbed even if token upload raised/timed out"
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_pb.calls)
    rec_pb = json.loads((tmp_path / "runs/test/pb-exc/colab_session.json").read_text(encoding="utf-8"))
    assert "transient ssh error" in rec_pb["phase_b_error"]

    # 3. CU budget exceeded right after Phase A finishes -> skips HF_TOKEN upload/publish, verifies Phase A stop
    #    BEFORE upgrading pull to recover Phase A's exported weights, and stops the VM to honor --cu-budget!
    #    When Phase A stop cannot be verified on budget cutoff, skips concurrent pull, still stops VM, and records loss.
    class _BudgetHitAfterPhaseARunner(_FakeRunner):
        def __init__(self, *, unverified_stop: bool = False, **kw):
            super().__init__(**kw)
            self.usage_calls = 0
            self.unverified_stop = unverified_stop

        def usage(self):
            self.usage_calls += 1
            # 1=pre-run(1000), 2=post-alloc(999), 3=post-sync_up(999), 4=Phase A completion(999), 5=pre-Phase-B(940 >= 50).
            bal = 1000.0 if self.usage_calls == 1 else (999.0 if self.usage_calls <= 4 else 940.0)
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                if self.unverified_stop:
                    return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__")
                self.calls.append(("reap_stop", session_name))
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_bud = _BudgetHitAfterPhaseARunner(session_info=good_sess, hw=good_hw)
    rc_bud = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/bud-after-a",
        session_name="sess-r4",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_bud,
    )
    assert rc_bud == 124
    assert r_bud.written_env is None
    bud_reap_idx = next(i for i, c in enumerate(r_bud.calls) if c[0] == "reap_stop")
    bud_pull_idx = next(i for i, c in enumerate(r_bud.calls) if c[0] == "pull_run_dir" and c[3] is True)
    assert bud_reap_idx < bud_pull_idx, "Verified Phase A stop MUST run before recovery pull on pre-publish budget cutoff"
    assert ("stop_session", "sess-r4") in r_bud.calls
    rec_bud = json.loads((tmp_path / "runs/test/bud-after-a/colab_session.json").read_text(encoding="utf-8"))
    assert rec_bud["cu_budget_exceeded_stage"] == "pre_publish"
    assert rec_bud["bounded_weight_recovery_attempted"] is True

    r_bud_unv = _BudgetHitAfterPhaseARunner(session_info=good_sess, hw=good_hw, unverified_stop=True)
    rc_bud_unv = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/bud-after-a-unv",
        session_name="sess-r4",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_bud_unv,
    )
    assert rc_bud_unv == 124
    assert r_bud_unv.written_env is None
    assert not any(c[0] == "pull_run_dir" for c in r_bud_unv.calls), "Must not pull concurrently when stop is unverified"
    assert ("stop_session", "sess-r4") in r_bud_unv.calls, "Must still stop VM to honor --cu-budget"
    rec_bud_unv = json.loads((tmp_path / "runs/test/bud-after-a-unv/colab_session.json").read_text(encoding="utf-8"))
    assert rec_bud_unv["driver_stop_verified"] is False
    assert rec_bud_unv["recovery_skipped_unverified_stop"] is True
    assert rec_bud_unv["unpublished_weights_lost_on_budget_stop"] is True

    # 4. monitor_remote_job forces a fresh unthrottled CU budget check on completion and preserves real exit code!
    class _InstantCompleteOverBudgetRunner:
        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:0\n", stderr=b"")

        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    # Even with usage_poll_seconds=300 and recent started_mono, completion check MUST run unthrottled and report (0, True)!
    rc_inst, exc_inst = colab.monitor_remote_job(
        _InstantCompleteOverBudgetRunner(),
        "sess-inst",
        local_log_path=tmp_path / "inst.log",
        poll_seconds=0.0,
        usage_poll_seconds=300.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    )
    assert (rc_inst, exc_inst) == (0, True)

    # 4b. When single-phase [7] publish completes (rc=0) slightly over --cu-budget, publish_succeeded stays True
    # (does NOT waste CU re-pulling already-published weights!) and exit code is 124.
    class _PublishDoneOverBudgetRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.u_calls = 0

        def usage(self):
            self.u_calls += 1
            # 1=pre-run, 2=post-alloc, 3=post-sync_up; 4+=completion over budget.
            bal = 1000.0 if self.u_calls <= 3 else 940.0
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_pub_bud = _PublishDoneOverBudgetRunner(session_info=good_sess, hw=good_hw)
    rc_pb_bud = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pub-done-overbud",
        session_name="sess-r4",
        hf_token_all_phases=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pub_bud,
    )
    assert rc_pb_bud == 124
    assert any(c[0] == "pull_run_dir" and c[3] is False for c in r_pub_bud.calls)
    rec_pb_bud = json.loads((tmp_path / "runs/test/pub-done-overbud/colab_session.json").read_text(encoding="utf-8"))
    assert rec_pb_bud["publish_succeeded"] is True
    assert rec_pb_bud["cu_budget_exceeded"] is True

    # 5. Unconfirmed stop on timed-out indeterminate allocation (auto-generated name) emits explicit user warning.
    class _UnconfirmedInflightRunner(_FakeRunner):
        def new_session(self, profile, session_name):
            raise subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=120)

        def sessions(self):
            return []

        def stop_session(self, session_name: str) -> bool:
            self.calls.append(("stop_session", session_name))
            return False

    capsys.readouterr()
    rc_unc = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/unc-inf",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=_UnconfirmedInflightRunner(),
    )
    assert rc_unc == 1
    assert "idempotent stop was not confirmed" in capsys.readouterr().err

    # 6. _extract_flag_value ignores values of preceding value-taking run.sh flags like --eval-args / --with-vendor.
    assert colab._classify_custom_phase_range(["--eval-args", "--from=x", "--with-vendor", "--until=y"]) == (
        False,
        True,
        True,
        ["--eval-args", "--from=x", "--with-vendor", "--until=y"],
    )

    # 7. _build_remote_phase_a_reap_script fails closed when PID is missing, kills a real setsid()-escaped
    # Phase A grandchild carrying ABLATOR_DRIVER_NONCE (even if it ignores SIGTERM!), and NEVER kills an
    # unrelated new process that does not carry the nonce or belong to Phase A's tree!
    import os
    import sys
    import time

    def _wait_pid_dead_or_zombie(pid: int, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            try:
                raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
                rp = raw.rfind(")")
                if rp != -1 and raw[rp + 2 :].split()[0] == "Z":
                    return True
            except OSError:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    pid_f = tmp_path / "reap.pid"
    pid_meta_f = tmp_path / "reap_meta.json"
    base_f = tmp_path / "reap_base.json"
    fake_proc = tmp_path / "proc_view"
    fake_proc.mkdir()
    test_nonce = "testphaseanonce1234567890"
    reap_script = colab._build_remote_phase_a_reap_script(
        driver_nonce=test_nonce,
        pid_file=str(pid_f),
        pid_meta_file=str(pid_meta_f),
        baseline_file=str(base_f),
        term_wait_seconds=0.6,
        kill_wait_seconds=1.0,
        proc_root=str(fake_proc),
    )
    # Missing PID file -> fails closed (exit 1).
    p_miss = subprocess.run([sys.executable, "-c", reap_script], capture_output=True, text=True, check=False)
    assert p_miss.returncode == 1
    assert "__ABLATOR_REAP_MISSING_PID__" in p_miss.stderr

    # Missing PID identity metadata file -> fails closed (exit 1).
    pid_f.write_text("999999\n", encoding="utf-8")
    p_miss_meta = subprocess.run([sys.executable, "-c", reap_script], capture_output=True, text=True, check=False)
    assert p_miss_meta.returncode == 1
    assert "__ABLATOR_REAP_MISSING_PID_META__" in p_miss_meta.stderr

    # Spawn a Phase-A-like child WITH ABLATOR_DRIVER_NONCE that creates a setsid()-escaped grandchild
    # ignoring SIGTERM (proving SIGTERM -> SIGKILL escalation too!), AND an unrelated process WITHOUT the nonce.
    escaped_pid_file = tmp_path / "escaped.pid"
    phase_a_env = os.environ.copy()
    phase_a_env[colab.REMOTE_DRIVER_NONCE_ENV] = test_nonce
    launcher = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys; "
                "g = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'], "
                "start_new_session=True); "
                f"open({str(escaped_pid_file)!r}, 'w').write(str(g.pid))"
            ),
        ],
        env=phase_a_env,
        start_new_session=True,
    )
    pid_f.write_text(f"{launcher.pid}\n", encoding="utf-8")
    pid_meta_f.write_text(
        json.dumps({"pid": launcher.pid, "starttime": 12345, "driver_nonce": test_nonce}),
        encoding="utf-8",
    )
    launcher.wait(timeout=5)
    escaped_pid = int(escaped_pid_file.read_text(encoding="utf-8").strip())

    unrelated_env = os.environ.copy()
    unrelated_env.pop(colab.REMOTE_DRIVER_NONCE_ENV, None)
    unrelated_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        env=unrelated_env,
        start_new_session=True,
    )
    try:
        # Symlink PID 1, escaped Phase A grandchild, and unrelated new process into fake_proc.
        (fake_proc / "1").symlink_to("/proc/1")
        (fake_proc / str(escaped_pid)).symlink_to(f"/proc/{escaped_pid}")
        (fake_proc / str(unrelated_proc.pid)).symlink_to(f"/proc/{unrelated_proc.pid}")
        base_f.write_text("[[1, 0]]", encoding="utf-8")
        # Both processes are alive before reap.
        os.kill(escaped_pid, 0)
        os.kill(unrelated_proc.pid, 0)
        p_reap = subprocess.run([sys.executable, "-c", reap_script], capture_output=True, text=True, timeout=15, check=False)
        assert p_reap.returncode == 0, p_reap.stderr
        assert "__ABLATOR_REAP_CLEAN__" in p_reap.stdout
        reap_payload = json.loads(p_reap.stdout.split("__ABLATOR_REAP_CLEAN__", 1)[1].strip())
        assert any(p == escaped_pid for p, _c in reap_payload["reaped"])
        assert any(p == unrelated_proc.pid for p, _c in reap_payload["other_new"])
        # Escaped Phase A grandchild MUST be dead (or zombie awaiting init reap)!
        assert _wait_pid_dead_or_zombie(escaped_pid)
        # Unrelated process WITHOUT nonce MUST STILL BE ALIVE!
        assert unrelated_proc.poll() is None
        os.kill(unrelated_proc.pid, 0)

        # 7b. PID reuse safety: even if PID_FILE points directly at unrelated_proc.pid, a mismatched starttime
        #     in PID_META_FILE disables tree/group matching so unrelated_proc is NOT killed!
        pid_f.write_text(f"{unrelated_proc.pid}\n", encoding="utf-8")
        pid_meta_f.write_text(
            json.dumps({"pid": unrelated_proc.pid, "starttime": 1, "driver_nonce": test_nonce}),
            encoding="utf-8",
        )
        p_reuse = subprocess.run([sys.executable, "-c", reap_script], capture_output=True, text=True, timeout=15, check=False)
        assert p_reuse.returncode == 0, p_reuse.stderr
        assert "__ABLATOR_REAP_CLEAN__" in p_reuse.stdout
        reuse_payload = json.loads(p_reuse.stdout.split("__ABLATOR_REAP_CLEAN__", 1)[1].strip())
        assert reuse_payload["reaped"] == []
        assert unrelated_proc.poll() is None
        os.kill(unrelated_proc.pid, 0)

        # 7c. _build_remote_validated_term_script ALSO refuses to signal a reused PID (mismatched starttime)!
        term_script_reuse = colab._build_remote_validated_term_script(
            driver_nonce=test_nonce,
            pid_file=str(pid_f),
            pid_meta_file=str(pid_meta_f),
            proc_root=str(fake_proc),
        )
        p_term_reuse = subprocess.run(
            [sys.executable, "-c", term_script_reuse], capture_output=True, text=True, timeout=15, check=False
        )
        assert p_term_reuse.returncode == 0
        assert unrelated_proc.poll() is None
        os.kill(unrelated_proc.pid, 0)
    finally:
        for proc_pid in (escaped_pid, unrelated_proc.pid):
            try:
                os.kill(proc_pid, 9)
            except OSError:
                pass
        try:
            unrelated_proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            unrelated_proc.kill()

    # 7d. Positive identity-validated paths with REAL /proc/<pid>/stat starttime:
    #     (i) EXITED driver leaving a sanitized-env (`env -i`, NO nonce!) child in its PGID/SID IS still reaped!
    #     (ii) LIVE driver + sanitized-env child IS killed by _build_remote_validated_term_script!
    def _read_real_starttime(pid: int) -> int:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rp = raw.rfind(")")
        return int(raw[rp + 2 :].split()[19])

    # (i) Exited driver + sanitized-env child in same PGID/SID (no nonce in environ!)
    sanitized_child_pid_file = tmp_path / "sanitized_child.pid"
    driver_exiting = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys; "
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], env={}); "
                f"open({str(sanitized_child_pid_file)!r}, 'w').write(str(c.pid))"
            ),
        ],
        env=phase_a_env,
        start_new_session=True,
    )
    exiting_st = _read_real_starttime(driver_exiting.pid)
    driver_exiting.wait(timeout=5)
    sanitized_pid = int(sanitized_child_pid_file.read_text(encoding="utf-8").strip())
    fake_proc_pos = tmp_path / "proc_view_pos"
    fake_proc_pos.mkdir()
    try:
        (fake_proc_pos / "1").symlink_to("/proc/1")
        (fake_proc_pos / str(sanitized_pid)).symlink_to(f"/proc/{sanitized_pid}")
        pid_f.write_text(f"{driver_exiting.pid}\n", encoding="utf-8")
        pid_meta_f.write_text(
            json.dumps({"pid": driver_exiting.pid, "starttime": exiting_st, "driver_nonce": test_nonce}),
            encoding="utf-8",
        )
        reap_pos_script = colab._build_remote_phase_a_reap_script(
            driver_nonce=test_nonce,
            pid_file=str(pid_f),
            pid_meta_file=str(pid_meta_f),
            baseline_file=None,
            term_wait_seconds=0.6,
            kill_wait_seconds=1.0,
            proc_root=str(fake_proc_pos),
        )
        p_pos = subprocess.run([sys.executable, "-c", reap_pos_script], capture_output=True, text=True, timeout=15, check=False)
        assert p_pos.returncode == 0, p_pos.stderr
        assert "__ABLATOR_REAP_CLEAN__" in p_pos.stdout
        pos_payload = json.loads(p_pos.stdout.split("__ABLATOR_REAP_CLEAN__", 1)[1].strip())
        assert any(p == sanitized_pid for p, _c in pos_payload["reaped"])
        assert _wait_pid_dead_or_zombie(sanitized_pid)
    finally:
        try:
            os.kill(sanitized_pid, 9)
        except OSError:
            pass

    # (ii) Live driver + sanitized-env child killed via validated TERM script (real starttime match!)
    live_child_pid_file = tmp_path / "live_child.pid"
    live_driver = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; "
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], env={}); "
                f"open({str(live_child_pid_file)!r}, 'w').write(str(c.pid)); "
                "time.sleep(60)"
            ),
        ],
        env=phase_a_env,
        start_new_session=True,
    )
    live_st = _read_real_starttime(live_driver.pid)
    live_child_pid: int | None = None
    try:
        dl_lc = time.monotonic() + 5.0
        while not live_child_pid_file.is_file() and time.monotonic() < dl_lc:
            time.sleep(0.05)
        live_child_pid = int(live_child_pid_file.read_text(encoding="utf-8").strip())
        fake_proc_live = tmp_path / "proc_view_live"
        fake_proc_live.mkdir()
        (fake_proc_live / "1").symlink_to("/proc/1")
        (fake_proc_live / str(live_driver.pid)).symlink_to(f"/proc/{live_driver.pid}")
        (fake_proc_live / str(live_child_pid)).symlink_to(f"/proc/{live_child_pid}")
        pid_f.write_text(f"{live_driver.pid}\n", encoding="utf-8")
        pid_meta_f.write_text(
            json.dumps({"pid": live_driver.pid, "starttime": live_st, "driver_nonce": test_nonce}),
            encoding="utf-8",
        )
        term_live = colab._build_remote_validated_term_script(
            driver_nonce=test_nonce,
            pid_file=str(pid_f),
            pid_meta_file=str(pid_meta_f),
            proc_root=str(fake_proc_live),
        )
        p_tl = subprocess.run([sys.executable, "-c", term_live], capture_output=True, text=True, timeout=15, check=False)
        assert p_tl.returncode == 0
        live_driver.wait(timeout=5)
        assert _wait_pid_dead_or_zombie(live_child_pid)
    finally:
        for pid_to_kill in (live_driver.pid, live_child_pid):
            if pid_to_kill is not None:
                try:
                    os.kill(pid_to_kill, 9)
                except OSError:
                    pass
        try:
            live_driver.wait(timeout=2)
        except subprocess.TimeoutExpired:
            live_driver.kill()

    # 8. monitor_remote_job preserves real exit code (0, True) when draining a large (>256 KiB) completed log
    # even if CU budget is exceeded mid-drain OR if a subsequent drain poll fails with SSH rc=255!
    class _LargeLogCompletedOverBudgetRunner:
        def __init__(self, *, fail_second_poll: bool = False):
            self.chunk_calls = 0
            self.term_sent = False
            self.fail_second_poll = fail_second_poll

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.chunk_calls += 1
            if self.chunk_calls == 1:
                # 600 bytes total, returning first 300 bytes with rc=0 ALREADY present!
                return subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=b"__ABLATOR_META__:600:0:0\n" + (b"A" * 300), stderr=b""
                )
            if self.fail_second_poll:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"ssh connection reset")
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=b"__ABLATOR_META__:600:0:0\n" + (b"B" * 300), stderr=b""
            )

        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "signal.SIGTERM" in (stdin_text or "") or "kill -TERM" in remote_cmd:
                self.term_sent = True
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    large_log_runner = _LargeLogCompletedOverBudgetRunner()
    large_log_path = tmp_path / "large.log"
    rc_lg, exc_lg = colab.monitor_remote_job(
        large_log_runner,
        "sess-lg",
        local_log_path=large_log_path,
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        initial_last_usage_check=float("-inf"),
        stream_to_stdout=False,
    )
    assert (rc_lg, exc_lg) == (0, True)
    assert large_log_runner.term_sent is False
    assert large_log_path.read_bytes() == (b"A" * 300) + (b"B" * 300)

    # 8b. SSH failure OR malformed header during post-rc trailing drain MUST STILL preserve observed rc=0 without SIGTERM!
    large_log_ssh_fail = _LargeLogCompletedOverBudgetRunner(fail_second_poll=True)
    rc_lg_f, exc_lg_f = colab.monitor_remote_job(
        large_log_ssh_fail,
        "sess-lg-f",
        local_log_path=tmp_path / "large_fail.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        initial_last_usage_check=float("-inf"),
        stream_to_stdout=False,
    )
    assert (rc_lg_f, exc_lg_f) == (0, True)
    assert large_log_ssh_fail.term_sent is False

    class _MalformedSecondHeaderRunner(_LargeLogCompletedOverBudgetRunner):
        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.chunk_calls += 1
            if self.chunk_calls == 1:
                return subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=b"__ABLATOR_META__:600:0:0\n" + (b"A" * 300), stderr=b""
                )
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=b"__ABLATOR_META__:notanint\n", stderr=b""
            )

    malformed_hdr_runner = _MalformedSecondHeaderRunner()
    rc_lg_m, exc_lg_m = colab.monitor_remote_job(
        malformed_hdr_runner,
        "sess-lg-m",
        local_log_path=tmp_path / "large_malformed.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        initial_last_usage_check=float("-inf"),
        stream_to_stdout=False,
    )
    assert (rc_lg_m, exc_lg_m) == (0, True)
    assert malformed_hdr_runner.term_sent is False

    # 9a. Phase B monitoring error where stop verification FAILS must NOT pull concurrently and MUST preserve
    #     the session for manual intervention!
    class _PhaseBMonitorFailStopUnverifiedRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.reap_calls = 0

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                self.reap_calls += 1
                if self.reap_calls == 1:
                    return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)
                # 2nd reap call is Phase B verified stop -> simulate stubborn survivor!
                return subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__:[(4242, 'python3')]"
                )
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            if self.poll_calls >= 1:
                raise RuntimeError("transient Phase B monitor crash")
            return super().ssh_run_bytes(session_name, remote_cmd, force=force, timeout=timeout)

    r_pb_stop = _PhaseBMonitorFailStopUnverifiedRunner(session_info=good_sess, hw=good_hw)
    capsys.readouterr()
    rc_pb_stop = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pb-stop-unverified",
        session_name="sess-r4",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pb_stop,
    )
    assert rc_pb_stop == 1
    assert r_pb_stop.reap_calls == 2
    assert not any(c[0] == "pull_run_dir" for c in r_pb_stop.calls), "Must not pull concurrently when Phase B stop is unverified"
    assert ("stop_session", "sess-r4") not in r_pb_stop.calls, "Session must be preserved for manual intervention"
    rec_pb_stop = json.loads((tmp_path / "runs/test/pb-stop-unverified/colab_session.json").read_text(encoding="utf-8"))
    assert rec_pb_stop["phase_b_stop_verified"] is False
    assert rec_pb_stop["recovery_skipped_unverified_phase_b_stop"] is True
    assert rec_pb_stop["session_preserved_for_pull_recovery"] is True
    assert "__ABLATOR_REAP_SURVIVORS__" in rec_pb_stop["phase_b_stop_error"]
    assert "skipping concurrent artifact pull" in capsys.readouterr().err

    # 9b. Phase B budget cutoff (monitor returns (124, True) without raising) MUST also run the verified
    #     TERM->KILL stop reaper BEFORE recovery pull!
    class _PhaseBBudgetCutoffRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.reap_calls = 0
            self.u_calls = 0

        def usage(self):
            self.u_calls += 1
            # 1=pre-run(1000), 2=post-alloc(990), 3=post-sync_up(990), 4=Phase A completion(990), 5=pre-Phase-B(990), 6=Phase B in-flight(930 >= 50)
            bal = 930.0 if self.u_calls >= 6 else (1000.0 if self.u_calls == 1 else 990.0)
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                self.reap_calls += 1
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.poll_calls += 1
            self.calls.append(("ssh_run_bytes", session_name))
            if self.poll_calls == 1:
                # Phase A completes cleanly.
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:5:0:0\ndone\n", stderr=b"")
            # Phase B is still running when budget check triggers (124, True).
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:5:1:\nwork\n", stderr=b"")

    r_pb_bud = _PhaseBBudgetCutoffRunner(session_info=good_sess, hw=good_hw)
    rc_pb_cut = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pb-budget-cutoff",
        session_name="sess-r4",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pb_bud,
    )
    assert rc_pb_cut == 124
    assert r_pb_bud.reap_calls == 2, "Phase B budget cutoff MUST run verified TERM->KILL stop reaper"
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_pb_bud.calls)
    assert ("stop_session", "sess-r4") in r_pb_bud.calls
    rec_pb_cut = json.loads((tmp_path / "runs/test/pb-budget-cutoff/colab_session.json").read_text(encoding="utf-8"))
    assert rec_pb_cut["phase_b_stop_verified"] is True

    # 9c. Single-phase budget cutoff (--hf-token-all-phases) ALSO runs verified TERM->KILL stop reaper BEFORE pull!
    class _SinglePhaseBudgetCutoffRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.reap_calls = 0
            self.u_calls = 0

        def usage(self):
            self.u_calls += 1
            # 1=pre-run, 2=post-alloc, 3=post-sync_up; 4+=in-flight budget cutoff.
            bal = 930.0 if self.u_calls >= 4 else 1000.0
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                self.reap_calls += 1
                self.calls.append(("reap_stop", session_name))
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.poll_calls += 1
            self.calls.append(("ssh_run_bytes", session_name))
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:5:1:\nwork\n", stderr=b"")

    r_sp_bud = _SinglePhaseBudgetCutoffRunner(session_info=good_sess, hw=good_hw)
    orig_mon_r9 = colab.monitor_remote_job

    def _fast_usage_mon(*args, **kwargs):
        kwargs["initial_last_usage_check"] = float("-inf")
        return orig_mon_r9(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(colab, "monitor_remote_job", _fast_usage_mon)
        rc_sp_cut = colab.run_colab_pipeline(
            model="org/m",
            run_dir="runs/test/sp-budget-cutoff",
            session_name="sess-r4",
            hf_token_all_phases=True,
            cu_budget=50.0,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_sp_bud,
        )
    assert rc_sp_cut == 124
    assert r_sp_bud.reap_calls == 1, "Single-phase budget cutoff MUST run verified TERM->KILL stop reaper"
    reap_idx = next(i for i, c in enumerate(r_sp_bud.calls) if c[0] == "reap_stop")
    pull_idx = next(i for i, c in enumerate(r_sp_bud.calls) if c[0] == "pull_run_dir")
    assert reap_idx < pull_idx, "Verified stop reaper MUST execute BEFORE pull_run_dir"
    rec_sp_cut = json.loads((tmp_path / "runs/test/sp-budget-cutoff/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sp_cut["driver_stop_verified"] is True

    # 9d. Phase A & single-phase monitoring failure (12 malformed headers) routes through verified stop + recovery
    #     (pulling exported artifacts when stop is verified; preserving session when stop is unverified)!
    class _PhaseAMalformedRecoveryRunner(_FakeRunner):
        def __init__(self, *, unverified_stop: bool = False, **kw):
            super().__init__(**kw)
            self.unverified_stop = unverified_stop
            self.reap_calls = 0

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_HAS_ARTIFACTS__\n", stderr="")
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                self.reap_calls += 1
                if self.unverified_stop:
                    return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__")
                self.calls.append(("reap_stop", session_name))
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__::1:\n", stderr=b"")

    r_pa_rec = _PhaseAMalformedRecoveryRunner(session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m", run_dir="runs/test/pa-mf-rec", session_name="sess-r4", poll_seconds=0.0, repo_root=tmp_path, runner=r_pa_rec
    ) == 1
    assert r_pa_rec.reap_calls == 1
    pa_reap_idx = next(i for i, c in enumerate(r_pa_rec.calls) if c[0] == "reap_stop")
    pa_pull_idx = next(i for i, c in enumerate(r_pa_rec.calls) if c[0] == "pull_run_dir" and c[3] is True)
    assert pa_reap_idx < pa_pull_idx, "Verified Phase A stop MUST run before recovery pull"

    r_pa_unv = _PhaseAMalformedRecoveryRunner(session_info=good_sess, hw=good_hw, unverified_stop=True)
    assert colab.run_colab_pipeline(
        model="org/m", run_dir="runs/test/pa-unv", session_name="sess-r4", poll_seconds=0.0, repo_root=tmp_path, runner=r_pa_unv
    ) == 1
    assert r_pa_unv.reap_calls == 1
    assert not any(c[0] == "pull_run_dir" for c in r_pa_unv.calls)
    assert ("stop_session", "sess-r4") not in r_pa_unv.calls
    rec_pa_unv = json.loads((tmp_path / "runs/test/pa-unv/colab_session.json").read_text(encoding="utf-8"))
    assert rec_pa_unv["recovery_skipped_unverified_stop"] is True
    assert rec_pa_unv["session_preserved_for_pull_recovery"] is True

    r_sp_unv = _PhaseAMalformedRecoveryRunner(session_info=good_sess, hw=good_hw, unverified_stop=True)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/sp-unv",
        session_name="sess-r4",
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sp_unv,
    ) == 1
    assert r_sp_unv.reap_calls == 1
    assert not any(c[0] == "pull_run_dir" for c in r_sp_unv.calls)
    assert ("stop_session", "sess-r4") not in r_sp_unv.calls
    rec_sp_unv = json.loads((tmp_path / "runs/test/sp-unv/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sp_unv["recovery_skipped_unverified_stop"] is True
    assert rec_sp_unv["session_preserved_for_pull_recovery"] is True

    # 10. Invalid poll-header alive field is retried instead of aborting a running job, AND 12 consecutive
    #     malformed OR headerless outputs with cu_budget=None fail cleanly with RuntimeError!
    class _BadAliveThenOkRunner:
        def __init__(self):
            self.calls = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.calls += 1
            if self.calls == 1:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:garbage:\n", stderr=b"")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:0\n", stderr=b"")

    bad_alive_r = _BadAliveThenOkRunner()
    assert colab.monitor_remote_job(
        bad_alive_r, "sess-ba", local_log_path=tmp_path / "ba.log", poll_seconds=0.0, stream_to_stdout=False
    ) == (0, False)
    assert bad_alive_r.calls == 2

    for bad_payload in (b"__ABLATOR_META__::1:\n", b"banner without newline or prefix"):
        class _AlwaysMalformedHeaderRunner:
            def __init__(self, payload: bytes):
                self._payload = payload

            def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=self._payload, stderr=b"")

        with pytest.raises(RuntimeError, match="consecutive malformed poll headers"):
            colab.monitor_remote_job(
                _AlwaysMalformedHeaderRunner(bad_payload),
                "sess-mf",
                local_log_path=tmp_path / "mf.log",
                poll_seconds=0.0,
                stream_to_stdout=False,
            )


def test_preexisting_session_not_stopped_and_credential_scrub_verified(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_round12_secret")
    good_sess = colab.ColabSessionInfo(
        name="sess-r12", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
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

    # 1. Pre-existing active session with the same name fails BEFORE allocation and NEVER stops it.
    r_pre = _FakeRunner(preexisting_sessions=[good_sess])
    with pytest.raises(RuntimeError, match="already exists on the server"):
        colab.run_colab_pipeline(
            model="org/m",
            run_dir="runs/test/preexisting",
            session_name="sess-r12",
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_pre,
        )
    assert not any(c[0] == "new_session" for c in r_pre.calls)
    assert not any(c[0] == "stop_session" for c in r_pre.calls)

    # 2. Pre-allocation `sessions()` failure fails closed BEFORE allocation and NEVER stops anything.
    class _PreSessionsFailRunner(_FakeRunner):
        def sessions(self):
            raise RuntimeError("transient list error")

    r_prefail = _PreSessionsFailRunner()
    with pytest.raises(RuntimeError, match="Failed to list existing Colab sessions"):
        colab.run_colab_pipeline(
            model="org/m",
            run_dir="runs/test/pre-sessions-fail",
            session_name="sess-r12",
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_prefail,
        )
    assert not any(c[0] == "new_session" for c in r_prefail.calls)
    assert not any(c[0] == "stop_session" for c in r_prefail.calls)

    # 3. TOCTOU race / ambiguous timeout on an EXPLICIT --session name: another process creates `sess-r12`
    #    between preflight sessions() and new_session() (whether failing with "already exists" or TimeoutExpired)
    #    -> teardown MUST NOT blindly stop the explicit session and MUST emit CRITICAL manual-reconciliation warning!
    class _ToctouConflictRunner(_FakeRunner):
        def __init__(self, *, exc: Exception, **kw):
            super().__init__(**kw)
            self._exc = exc
            self._after_race = False

        def new_session(self, profile, session_name):
            self.calls.append(("new_session", profile.name, session_name))
            self._after_race = True
            raise self._exc

        def sessions(self):
            self.calls.append(("sessions",))
            return [good_sess] if self._after_race else []

    for tag, race_exc in (
        ("toctou-exists", RuntimeError("session 'sess-r12' already exists")),
        ("toctou-timeout", subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=120)),
    ):
        capsys.readouterr()
        r_race = _ToctouConflictRunner(exc=race_exc)
        assert colab.run_colab_pipeline(
            model="org/m",
            run_dir=f"runs/test/{tag}",
            session_name="sess-r12",
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_race,
        ) == 1
        assert not any(c[0] == "stop_session" for c in r_race.calls)
        rec_race = json.loads((tmp_path / f"runs/test/{tag}/colab_session.json").read_text(encoding="utf-8"))
        assert rec_race["ambiguous_orphan_detected"] is True
        assert rec_race["ambiguous_orphan_manual_stop_required"] is True
        assert "CRITICAL: allocation of explicit session" in capsys.readouterr().err

    # 3b. Auto-generated (unique nonce) session failing with internal retry "timed out ... already exists"
    #     IS unambiguously owned by this run and MUST be stopped!
    class _AutoRetryExistsRunner(_FakeRunner):
        def __init__(self):
            super().__init__()
            self.created_name: str | None = None

        def new_session(self, profile, session_name):
            self.created_name = session_name
            self.session_info = colab.ColabSessionInfo(
                name=session_name, endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
            )
            self._session_created = True
            raise RuntimeError(f"attempt 1 timed out; attempt 2: session {session_name!r} already exists")

    r_auto_retry = _AutoRetryExistsRunner()
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/auto-retry-exists",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_auto_retry,
    ) == 1
    assert r_auto_retry.created_name is not None
    assert ("stop_session", r_auto_retry.created_name) in r_auto_retry.calls
    rec_ar = json.loads((tmp_path / "runs/test/auto-retry-exists/colab_session.json").read_text(encoding="utf-8"))
    assert rec_ar["orphaned_allocation_detected"] is True
    assert rec_ar["session_stopped"] is True

    # 4. Credential scrub verifies removal (`rm -f ... && [ ! -e ... ]`, NO `|| true`): when scrub fails
    #    after partial Phase B token upload on a retained (--keep-session) VM, records env_scrub_verified=False,
    #    env_scrub_error, retries once with force=True, and emits CRITICAL warning to stderr!
    class _ScrubFailPhaseBRunner(_FakeRunner):
        def __init__(self, *, scrub_rc: int = 1, **kw):
            super().__init__(**kw)
            self.scrub_rc = scrub_rc
            self.scrub_cmds: list[tuple[str, bool]] = []

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_ENV_FILE in remote_cmd and stdin_text is not None:
                raise RuntimeError("partial upload timeout")
            if "rm -f" in remote_cmd and colab.REMOTE_ENV_FILE in remote_cmd:
                self.scrub_cmds.append((remote_cmd, force))
                return subprocess.CompletedProcess(
                    args=[],
                    returncode=self.scrub_rc,
                    stdout="",
                    stderr="permission denied" if self.scrub_rc else "",
                )
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    capsys.readouterr()
    r_sf = _ScrubFailPhaseBRunner(scrub_rc=1, session_info=good_sess, hw=good_hw)
    rc_sf = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/scrub-fail",
        session_name="sess-r12",
        keep_session=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sf,
    )
    assert rc_sf == 1
    assert r_sf.scrub_cmds, "Scrub command must be attempted"
    assert all("|| true" not in cmd and "[ ! -e " in cmd for cmd, _ in r_sf.scrub_cmds)
    assert any(force for _, force in r_sf.scrub_cmds), "Scrub must retry with force=True on failure"
    rec_sf = json.loads((tmp_path / "runs/test/scrub-fail/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sf["env_scrub_verified"] is False
    assert "permission denied" in rec_sf["env_scrub_error"]
    assert "CRITICAL: failed to verify removal of credential file" in capsys.readouterr().err

    # 5. Single-phase (`hf_token_all_phases=True`) token upload failure ALSO runs verified scrub (both pass & fail)!
    r_sp_ok = _ScrubFailPhaseBRunner(scrub_rc=0, session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/sp-scrub-ok",
        session_name="sess-r12",
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sp_ok,
    ) == 1
    assert len(r_sp_ok.scrub_cmds) == 1
    rec_sp_ok = json.loads((tmp_path / "runs/test/sp-scrub-ok/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sp_ok["env_scrub_verified"] is True

    capsys.readouterr()
    r_sp_fail = _ScrubFailPhaseBRunner(scrub_rc=255, session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/sp-scrub-fail",
        session_name="sess-r12",
        hf_token_all_phases=True,
        keep_session=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sp_fail,
    ) == 1
    rec_sp_fail = json.loads((tmp_path / "runs/test/sp-scrub-fail/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sp_fail["env_scrub_verified"] is False
    assert rec_sp_fail["token_possibly_resident"] is True
    sp_fail_err = capsys.readouterr().err
    assert "CRITICAL: failed to verify removal of credential file" in sp_fail_err
    assert "CRITICAL SECURITY WARNING" in sp_fail_err

    # 6. Successful publish where stop_session() FAILS MUST attempt verified credential scrub and warn if scrub fails!
    class _StopFailAfterPublishRunner(_FakeRunner):
        def __init__(self, *, scrub_rc: int = 0, **kw):
            super().__init__(**kw)
            self.scrub_rc = scrub_rc
            self.scrub_cmds: list[str] = []

        def stop_session(self, session_name: str) -> bool:
            self.calls.append(("stop_session", session_name))
            return False

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "rm -f" in remote_cmd and colab.REMOTE_ENV_FILE in remote_cmd:
                self.scrub_cmds.append(remote_cmd)
                return subprocess.CompletedProcess(
                    args=[], returncode=self.scrub_rc, stdout="", stderr="ssh fail" if self.scrub_rc else ""
                )
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_stop_okscrub = _StopFailAfterPublishRunner(scrub_rc=0, session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/stop-fail-okscrub",
        session_name="sess-r12",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_stop_okscrub,
    ) == 0
    assert len(r_stop_okscrub.scrub_cmds) == 1
    rec_so = json.loads((tmp_path / "runs/test/stop-fail-okscrub/colab_session.json").read_text(encoding="utf-8"))
    assert rec_so["session_stopped"] is False
    assert rec_so["env_scrub_verified"] is True
    assert "token_possibly_resident" not in rec_so

    capsys.readouterr()
    r_stop_badscrub = _StopFailAfterPublishRunner(scrub_rc=1, session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/stop-fail-badscrub",
        session_name="sess-r12",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_stop_badscrub,
    ) == 0
    rec_sb = json.loads((tmp_path / "runs/test/stop-fail-badscrub/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sb["session_stopped"] is False
    assert rec_sb["env_scrub_verified"] is False
    assert rec_sb["token_possibly_resident"] is True
    assert "CRITICAL SECURITY WARNING" in capsys.readouterr().err

    # 7. Single-phase failed publish where artifact probe hits SSH error fails CLOSED -> upgrades pull to artifacts=True!
    class _SinglePhaseProbeFailRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh error")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_spf = _SinglePhaseProbeFailRunner(session_info=good_sess, hw=good_hw, remote_rc=2)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/sp-probe-fail",
        session_name="sess-r12",
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_spf,
    ) == 2
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_spf.calls)

    # 8. Real bash execution of _probe_remote_exported_artifacts: unreadable dir (`ls -A` failure) returns None
    #    (NOT False!), empty dir returns False, non-empty dir returns True, missing-marker stdout returns None!
    class _LocalBashProbeRunner:
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.run(["bash", "-c", remote_cmd], capture_output=True, text=True, check=False)

    bash_probe = _LocalBashProbeRunner()
    empty_run = tmp_path / "probe_empty"
    (empty_run / "artifacts").mkdir(parents=True)
    assert colab._probe_remote_exported_artifacts(bash_probe, "s", str(empty_run)) is False

    nonempty_run = tmp_path / "probe_nonempty"
    (nonempty_run / "artifacts").mkdir(parents=True)
    (nonempty_run / "artifacts" / "weights.safetensors").write_text("w", encoding="utf-8")
    assert colab._probe_remote_exported_artifacts(bash_probe, "s", str(nonempty_run)) is True

    import os

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        unreadable_run = tmp_path / "probe_unreadable"
        art_dir = unreadable_run / "artifacts"
        art_dir.mkdir(parents=True)
        art_dir.chmod(0o000)
        try:
            assert colab._probe_remote_exported_artifacts(bash_probe, "s", str(unreadable_run)) is None
        finally:
            art_dir.chmod(0o755)

    class _NoMarkerProbeRunner:
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    assert colab._probe_remote_exported_artifacts(_NoMarkerProbeRunner(), "s", "/x") is None

    # 9. Explicit --session with failed post-timeout sessions() lookup OR empty inflight sessions() MUST NOT call stop_session!
    for tag, fail_after in (("explicit-lookup-err", True), ("explicit-inflight-empty", False)):
        class _ExplicitTimeoutRunner(_FakeRunner):
            def __init__(self, *, _fail_after: bool = fail_after):
                super().__init__()
                self._started = False
                self._fail_after = _fail_after

            def new_session(self, profile, session_name):
                self._started = True
                raise subprocess.TimeoutExpired(cmd=["colab", "new"], timeout=120)

            def sessions(self):
                if self._started and self._fail_after:
                    raise RuntimeError("sessions transient failure")
                return []

        r_exp = _ExplicitTimeoutRunner()
        assert colab.run_colab_pipeline(
            model="org/m",
            run_dir=f"runs/test/{tag}",
            session_name="sess-r12",
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_exp,
        ) == 1
        assert not any(c[0] == "stop_session" for c in r_exp.calls)
        rec_exp = json.loads((tmp_path / f"runs/test/{tag}/colab_session.json").read_text(encoding="utf-8"))
        assert rec_exp["ambiguous_orphan_manual_stop_required"] is True

    # 10. Single-phase token-bearing driver with unverified stop AND Ctrl-C interruption with --keep-session
    #     both verify driver stop and record token_possibly_resident + CRITICAL SECURITY WARNING when stop fails!
    class _SinglePhaseUnverifiedStopRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="survivor")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    capsys.readouterr()
    r_sp_unv = _SinglePhaseUnverifiedStopRunner(session_info=good_sess, hw=good_hw, remote_rc=2)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/sp-tok-unv",
        session_name="sess-r12",
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sp_unv,
    ) == 2
    rec_sp_u = json.loads((tmp_path / "runs/test/sp-tok-unv/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sp_u["session_preserved_for_pull_recovery"] is True
    assert rec_sp_u["token_possibly_resident"] is True
    assert "CRITICAL SECURITY WARNING" in capsys.readouterr().err

    class _InterruptDuringPublishRunner(_FakeRunner):
        def __init__(self, *, reap_fail: bool = True, **kw):
            super().__init__(**kw)
            self.reap_fail = reap_fail
            self.poll_n = 0
            self.reap_attempts = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.poll_n += 1
            if self.poll_n == 2:
                raise KeyboardInterrupt("user Ctrl-C during Phase B publish")
            return super().ssh_run_bytes(session_name, remote_cmd, force=force, timeout=timeout)

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text and self.poll_n >= 2:
                self.reap_attempts += 1
                if self.reap_fail:
                    return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="still alive")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    capsys.readouterr()
    r_int_pb = _InterruptDuringPublishRunner(reap_fail=True, session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/int-pb-keep",
        session_name="sess-r12",
        keep_session=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_int_pb,
    ) == 130
    assert r_int_pb.reap_attempts == 1
    rec_ipb = json.loads((tmp_path / "runs/test/int-pb-keep/colab_session.json").read_text(encoding="utf-8"))
    assert rec_ipb["token_possibly_resident"] is True
    assert "CRITICAL SECURITY WARNING" in capsys.readouterr().err

    # 11. stop_session() raising OSError MUST NOT abort teardown: still scrubs credentials, warns, and writes record!
    class _StopRaisesOSErrorRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.scrub_called = False

        def stop_session(self, session_name: str) -> bool:
            self.calls.append(("stop_session", session_name))
            raise OSError("colab binary disappeared")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "rm -f" in remote_cmd and colab.REMOTE_ENV_FILE in remote_cmd:
                self.scrub_called = True
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_os = _StopRaisesOSErrorRunner(session_info=good_sess, hw=good_hw)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/stop-oserror",
        session_name="sess-r12",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_os,
    ) == 0
    assert r_os.scrub_called is True
    rec_os = json.loads((tmp_path / "runs/test/stop-oserror/colab_session.json").read_text(encoding="utf-8"))
    assert rec_os["session_stopped"] is False
    assert "colab binary disappeared" in rec_os["session_stop_error"]
    assert rec_os["env_scrub_verified"] is True

    # 12. Successful publish (job_rc == 0) runs descendant reaper BEFORE pull_run_dir for BOTH Phase B and single-phase:
    #     - On a retained (--keep-session) VM or failed stop_session, a survivor skips concurrent pull, returns 1,
    #       and records token_possibly_resident + CRITICAL SECURITY WARNING!
    #     - When publish already succeeded and --keep-session is NOT set, a survivor does NOT preserve the billing VM:
    #       it skips concurrent pull and STOPS the VM (killing any survivor and token)!
    for tag, keep_flag, stop_ok, single_phase in (
        ("pub-ok-keep-survivor", True, True, False),
        ("pub-ok-stopfail-survivor", False, False, False),
        ("sp-ok-keep-survivor", True, True, True),
    ):
        class _SurvivorAfterSuccessRunner(_FakeRunner):
            def __init__(self, *, _stop_ok: bool = stop_ok, _single: bool = single_phase, **kw):
                super().__init__(**kw)
                self._stop_ok = _stop_ok
                self._single = _single
                self.reap_calls = 0

            def stop_session(self, session_name: str) -> bool:
                self.calls.append(("stop_session", session_name))
                return self._stop_ok

            def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
                if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                    self.reap_calls += 1
                    # Let Phase A's pre-publish reap pass (call 1 in two-phase), fail Phase B / single-phase reap!
                    if self._single or self.reap_calls >= 2:
                        return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="bg token child")
                return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        capsys.readouterr()
        r_surv = _SurvivorAfterSuccessRunner(session_info=good_sess, hw=good_hw)
        assert colab.run_colab_pipeline(
            model="org/m",
            run_dir=f"runs/test/{tag}",
            session_name="sess-r12",
            keep_session=keep_flag,
            hf_token_all_phases=single_phase,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_surv,
        ) == 1
        rec_sv = json.loads((tmp_path / f"runs/test/{tag}/colab_session.json").read_text(encoding="utf-8"))
        assert rec_sv["token_possibly_resident"] is True
        assert not any(c[0] == "pull_run_dir" for c in r_surv.calls), "Must not pull concurrently with survivor"
        assert rec_sv["recovery_skipped_unverified_stop"] is True
        assert "CRITICAL SECURITY WARNING" in capsys.readouterr().err

    # When publish already succeeded and --keep-session is False, unverified stop stops the VM instead of preserving it!
    r_pub_stopok = _SurvivorAfterSuccessRunner(session_info=good_sess, hw=good_hw, _stop_ok=True, _single=False)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/pub-ok-stopok-survivor",
        session_name="sess-r12",
        keep_session=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pub_stopok,
    ) == 1
    assert ("stop_session", "sess-r12") in r_pub_stopok.calls
    rec_pso = json.loads((tmp_path / "runs/test/pub-ok-stopok-survivor/colab_session.json").read_text(encoding="utf-8"))
    assert rec_pso.get("session_preserved_for_pull_recovery") is not True
    assert rec_pso["session_stopped"] is True

    # 13. Real flock + per-nonce cancel linearization: when the reaper runs BEFORE an in-flight launcher acquires
    #     the launch lock, the launcher MUST see the cancel marker and abort WITHOUT spawning the driver!
    import sys

    lock_f = tmp_path / "launch.lock"
    cancel_d = tmp_path / "cancel.d"
    marker_ran = tmp_path / "driver_spawned.flag"
    drv_sh = tmp_path / "fake_driver.sh"
    drv_sh.write_text(f"#!/usr/bin/env bash\ntouch {shlex.quote(str(marker_ran))}\n", encoding="utf-8")
    drv_sh.chmod(0o700)
    nonce_cancel = "canceltestnonce123456"

    reap_cancel_py = colab._build_remote_phase_a_reap_script(
        driver_nonce=nonce_cancel,
        pid_file=str(tmp_path / "c.pid"),
        pid_meta_file=str(tmp_path / "c.pid.json"),
        baseline_file=None,
        allow_missing_pid=True,
        launch_lock_file=str(lock_f),
        launch_cancel_dir=str(cancel_d),
    )
    p_reap_c = subprocess.run([sys.executable, "-"], input=reap_cancel_py, capture_output=True, text=True, check=False)
    assert p_reap_c.returncode == 0 and "__ABLATOR_REAP_CLEAN__" in p_reap_c.stdout
    assert (cancel_d / nonce_cancel).is_file()

    launch_cancel_py = colab._build_remote_driver_launch_script(
        driver_script_path=str(drv_sh),
        log_file=str(tmp_path / "c.log"),
        rc_file=str(tmp_path / "c.rc"),
        pid_file=str(tmp_path / "c.pid"),
        pid_meta_file=str(tmp_path / "c.pid.json"),
        extra_env={colab.REMOTE_DRIVER_NONCE_ENV: nonce_cancel},
        launch_lock_file=str(lock_f),
        launch_cancel_dir=str(cancel_d),
    )
    p_launch_c = subprocess.run([sys.executable, "-"], input=launch_cancel_py, capture_output=True, text=True, check=False)
    assert p_launch_c.returncode == 1 and "__ABLATOR_LAUNCH_CANCELLED__" in p_launch_c.stderr
    assert not marker_ran.exists(), "Cancelled in-flight launcher MUST NOT spawn driver"

    # Also verify non-cancelled launcher (with snapshot_procs_file) executes cleanly and spawns driver!
    snap_f = tmp_path / "base_procs.json"
    launch_ok_py = colab._build_remote_driver_launch_script(
        driver_script_path=str(drv_sh),
        log_file=str(tmp_path / "ok.log"),
        rc_file=str(tmp_path / "ok.rc"),
        pid_file=str(tmp_path / "ok.pid"),
        pid_meta_file=str(tmp_path / "ok.pid.json"),
        snapshot_procs_file=str(snap_f),
        extra_env={colab.REMOTE_DRIVER_NONCE_ENV: "oknonce1234567890"},
        launch_lock_file=str(lock_f),
        launch_cancel_dir=str(cancel_d),
    )
    p_launch_ok = subprocess.run([sys.executable, "-"], input=launch_ok_py, capture_output=True, text=True, check=False)
    assert p_launch_ok.returncode == 0, p_launch_ok.stderr
    assert snap_f.is_file() and (tmp_path / "ok.pid").is_file() and (tmp_path / "ok.pid.json").is_file()

    # 14. Unreadable parent directory on _probe_remote_exported_artifacts returns None (NOT False)!
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        unreadable_parent = tmp_path / "probe_unreadable_parent"
        nested_run = unreadable_parent / "run1"
        (nested_run / "artifacts").mkdir(parents=True)
        unreadable_parent.chmod(0o000)
        try:
            assert colab._probe_remote_exported_artifacts(bash_probe, "s", str(nested_run)) is None
        finally:
            unreadable_parent.chmod(0o755)

    # 15. Real flock + cancel linearization for credential upload vs scrub: if scrub runs BEFORE a stalled
    #     in-flight upload acquires the lock, the late upload MUST abort without recreating the credential file!
    env_f = tmp_path / "test_colab_env"
    env_lock = tmp_path / "env.lock"
    env_cancel = tmp_path / "env_cancel.d"
    env_nonce = "envuploadnonce123456"

    scrub_bash = colab._build_remote_env_scrub_cmd(
        remote_path=str(env_f),
        upload_nonce=env_nonce,
        env_lock_file=str(env_lock),
        env_cancel_dir=str(env_cancel),
    )
    p_sc = subprocess.run(["bash", "-c", scrub_bash], capture_output=True, text=True, check=False)
    assert p_sc.returncode == 0, p_sc.stderr
    assert (env_cancel / env_nonce).is_file()

    upload_bash = colab._build_remote_env_upload_cmd(
        remote_path=str(env_f),
        upload_nonce=env_nonce,
        env_lock_file=str(env_lock),
        env_cancel_dir=str(env_cancel),
    )
    p_up_cancelled = subprocess.run(
        ["bash", "-c", upload_bash], input="export HF_TOKEN=secret\n", capture_output=True, text=True, check=False
    )
    assert p_up_cancelled.returncode == 1 and "__ABLATOR_ENV_UPLOAD_CANCELLED__" in p_up_cancelled.stderr
    assert not env_f.exists(), "Late cancelled credential upload MUST NOT recreate REMOTE_ENV_FILE"

    # And a fresh non-cancelled upload writes mode 600 cleanly, then scrub removes it cleanly!
    fresh_nonce = "envfreshnonce123456"
    p_up_ok = subprocess.run(
        [
            "bash",
            "-c",
            colab._build_remote_env_upload_cmd(
                remote_path=str(env_f),
                upload_nonce=fresh_nonce,
                env_lock_file=str(env_lock),
                env_cancel_dir=str(env_cancel),
            ),
        ],
        input="export HF_TOKEN=secret\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_up_ok.returncode == 0, p_up_ok.stderr
    assert env_f.read_text(encoding="utf-8") == "export HF_TOKEN=secret\n"
    assert (env_f.stat().st_mode & 0o777) == 0o600

    p_sc2 = subprocess.run(
        [
            "bash",
            "-c",
            colab._build_remote_env_scrub_cmd(
                remote_path=str(env_f),
                upload_nonce=fresh_nonce,
                env_lock_file=str(env_lock),
                env_cancel_dir=str(env_cancel),
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_sc2.returncode == 0 and not env_f.exists()

    # 16. Successful single-phase run (rc=0) runs verified descendant reap STRICTLY BEFORE pull_run_dir!
    class _SinglePhaseSuccessOrderRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                self.calls.append(("reap_stop", session_name))
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_sp_ord = _SinglePhaseSuccessOrderRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/sp-ok-reap-order",
        session_name="sess-r12",
        no_publish=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sp_ord,
    ) == 0
    sp_reap_idx = next(i for i, c in enumerate(r_sp_ord.calls) if c[0] == "reap_stop")
    sp_pull_idx = next(i for i, c in enumerate(r_sp_ord.calls) if c[0] == "pull_run_dir")
    assert sp_reap_idx < sp_pull_idx, "Single-phase success MUST reap descendants BEFORE pull_run_dir"

    # 17. Transient SSH failure (rc=255) during _stop_driver_verified retries ONCE with force=True after sessions() refresh,
    #     AND session lost on server BEFORE pull_run_dir (even after rc=0) MUST return non-zero (1), NOT 0!
    class _TransientStopRetryRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.reap_attempts: list[bool] = []

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                self.reap_attempts.append(force)
                if len(self.reap_attempts) == 1:
                    return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="401 unauthorized")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_tretry = _TransientStopRetryRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/stop-transient-retry",
        session_name="sess-r12",
        no_publish=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_tretry,
    ) == 0
    assert r_tretry.reap_attempts == [False, True], "Transient SSH error in stop verification must retry once with force=True"

    class _SessionLostBeforePullRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                raise RuntimeError("session is no longer active on the server")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_lost = _SessionLostBeforePullRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/lost-before-pull",
        session_name="sess-r12",
        no_publish=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_lost,
    ) == 1
    assert not any(c[0] == "pull_run_dir" for c in r_lost.calls)
    rec_lost = json.loads((tmp_path / "runs/test/lost-before-pull/colab_session.json").read_text(encoding="utf-8"))
    assert rec_lost["session_lost_on_server"] is True
    assert rec_lost["pull_skipped_session_lost"] is True


def test_budget_overrides_keep_transfer_guards_tokenless_interrupt_reap_and_finite_validation(
    tmp_path, monkeypatch, capsys
):
    import sys
    import time

    good_sess = colab.ColabSessionInfo(
        name="sess-r18", endpoint="ep", hardware="A100", shape="High-RAM", variant="GPU"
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

    # 1. Non-finite --cu-budget / --request-timeout / --poll-seconds are rejected upfront (both pipeline & monitor).
    for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0):
        with pytest.raises(ValueError, match="finite positive"):
            colab.run_colab_pipeline(model="org/m", cu_budget=bad_val, dry_run=True, repo_root=tmp_path)
        with pytest.raises(ValueError, match="finite positive"):
            colab.monitor_remote_job(
                _FakeRunner(session_info=good_sess, hw=good_hw),
                "sess-r18",
                local_log_path=tmp_path / "m.log",
                cu_budget=bad_val,
            )
    for bad_to in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError, match="finite positive"):
            colab.run_colab_pipeline(model="org/m", request_timeout=bad_to, dry_run=True, repo_root=tmp_path)
    for bad_poll in (float("nan"), float("inf"), -0.5):
        with pytest.raises(ValueError, match="finite non-negative"):
            colab.run_colab_pipeline(model="org/m", poll_seconds=bad_poll, dry_run=True, repo_root=tmp_path)

    # 2. --cu-budget exhaustion OVERRIDES --keep-session and stops the VM (and upgrades unpublished weights pull).
    monkeypatch.setenv("HF_TOKEN", "hf_r18_secret")

    class _KeepBudgetHitRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.u_calls = 0

        def usage(self):
            self.u_calls += 1
            # 1=pre-run, 2=post-alloc, 3=post-sync_up, 4=Phase A completion -> over budget!
            bal = 1000.0 if self.u_calls <= 3 else 940.0
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_kb = _KeepBudgetHitRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    rc_kb = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-keep-budget",
        session_name="sess-r18",
        keep_session=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kb,
    )
    assert rc_kb == 124
    assert ("stop_session", "sess-r18") in r_kb.calls, "Budget exhaustion MUST override --keep-session and stop VM"
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_kb.calls), (
        "Must upgrade unpublished-weights pull when budget overrides --keep-session"
    )
    rec_kb = json.loads((tmp_path / "runs/test/r18-keep-budget/colab_session.json").read_text(encoding="utf-8"))
    assert rec_kb["cu_budget_exceeded"] is True
    assert rec_kb["cu_budget_exceeded_stage"] == "monitor"
    assert rec_kb["bounded_weight_recovery_attempted"] is True
    assert rec_kb["keep_session_overridden_by_budget"] is True
    assert rec_kb["session_stopped"] is True

    # If monitor exceeded budget and the initial bounded recovery pull ALSO hits its recovery cap,
    # cu_budget_exceeded_stage stays "monitor" while bounded_weight_recovery_budget_exceeded is True!
    class _KeepBudgetMonitorThenRecoveryAbortRunner(_KeepBudgetHitRunner):
        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            raise colab.ColabBudgetExceededError("bounded recovery timeout reached")

    r_kb_ab = _KeepBudgetMonitorThenRecoveryAbortRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-keep-budget-rec-abort",
        session_name="sess-r18",
        keep_session=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kb_ab,
    ) == 124
    rec_kb_ab = json.loads(
        (tmp_path / "runs/test/r18-keep-budget-rec-abort/colab_session.json").read_text(encoding="utf-8")
    )
    assert rec_kb_ab["cu_budget_exceeded_stage"] == "monitor"
    assert rec_kb_ab["bounded_weight_recovery_attempted"] is True
    assert rec_kb_ab["bounded_weight_recovery_budget_exceeded"] is True
    assert rec_kb_ab["unpublished_weights_lost_on_budget_stop"] is True

    # 3a. Real subprocess abort during ColabCliRunner.sync_up and ColabCliRunner.pull_run_dir when budget_check trips.
    real_runner = colab.ColabCliRunner()
    monkeypatch.setattr(
        real_runner,
        "ssh_run",
        lambda sess, cmd, **kw: subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=""),
    )
    sleep_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    with monkeypatch.context() as mp:
        mp.setattr(colab, "list_sync_files", lambda _p: None)
        mp.setattr(colab, "build_rsync_up_cmd", lambda *_a, **_kw: sleep_cmd)
        ticks = {"n": 0}

        def _trip_up() -> bool:
            ticks["n"] += 1
            return ticks["n"] >= 3

        t0 = time.monotonic()
        with pytest.raises(colab.ColabBudgetExceededError, match="rsync upload"):
            real_runner.sync_up(tmp_path, "sess-r18", budget_check=_trip_up, poll_interval=0.05)
        assert (time.monotonic() - t0) < 5.0, "sync_up must promptly kill subprocess on budget abort"

    with monkeypatch.context() as mp:
        mp.setattr(colab, "build_rsync_pull_cmd", lambda *_a, **_kw: sleep_cmd)
        ticks_p = {"n": 0}

        def _trip_pull() -> bool:
            ticks_p["n"] += 1
            return ticks_p["n"] >= 3

        t0 = time.monotonic()
        with pytest.raises(colab.ColabBudgetExceededError, match="rsync download"):
            real_runner.pull_run_dir(
                "/content/ablator/runs/x", tmp_path / "pull-abort", "sess-r18", budget_check=_trip_pull, poll_interval=0.05
            )
        assert (time.monotonic() - t0) < 5.0, "pull_run_dir must promptly kill subprocess on budget abort"

    # 3b. Budget exceeded during sync_up aborts BEFORE launching remote driver, returns 124, overrides --keep-session.
    class _SyncUpOverBudgetRunner(_FakeRunner):
        def sync_up(self, local_repo, session_name, remote_repo_dir=colab.REMOTE_REPO_DIR, **kwargs):
            self.calls.append(("sync_up", str(local_repo), session_name, remote_repo_dir))
            assert kwargs.get("budget_check") is not None
            assert kwargs.get("timeout") is not None
            raise colab.ColabBudgetExceededError("rsync upload aborted: --cu-budget exceeded during transfer")

    r_sup = _SyncUpOverBudgetRunner(session_info=good_sess, hw=good_hw)
    rc_sup = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-syncup-bud",
        session_name="sess-r18",
        keep_session=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_sup,
    )
    assert rc_sup == 124
    assert not any(c[0] == "ssh_run_bytes" for c in r_sup.calls), "Must not launch driver after sync_up budget abort"
    assert ("stop_session", "sess-r18") in r_sup.calls
    rec_sup = json.loads((tmp_path / "runs/test/r18-syncup-bud/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sup["cu_budget_exceeded"] is True
    assert rec_sup["cu_budget_exceeded_stage"] == "sync_up"
    assert rec_sup["keep_session_overridden_by_budget"] is True

    # 3c. Successful slow pull_run_dir that crosses --cu-budget MUST detect exhaustion, return 124, and stop VM!
    class _SlowPullCrossesBudgetRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pull_done = False

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
            assert kwargs.get("budget_check") is not None
            self.pull_done = True

        def usage(self):
            bal = 940.0 if self.pull_done else 999.0 if self.usage_calls > 0 else 1000.0
            self.usage_calls += 1
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_slow_pull = _SlowPullCrossesBudgetRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    rc_slow_pull = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-slow-pull-bud",
        session_name="sess-r18",
        no_publish=True,
        keep_session=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_slow_pull,
    )
    assert rc_slow_pull == 124, "Slow successful download crossing --cu-budget must return 124, not 0"
    assert ("stop_session", "sess-r18") in r_slow_pull.calls
    pull_flags_sp = [c[3] for c in r_slow_pull.calls if c[0] == "pull_run_dir"]
    assert pull_flags_sp == [False, True], (
        "When --keep-session lightweight pull crosses --cu-budget with unpublished weights, "
        "must upgrade to a bounded weight recovery pull (pull_artifacts=True) before stopping VM"
    )
    rec_sp = json.loads((tmp_path / "runs/test/r18-slow-pull-bud/colab_session.json").read_text(encoding="utf-8"))
    assert rec_sp["cu_budget_exceeded"] is True
    assert rec_sp["cu_budget_exceeded_stage"] == "pull_run_dir"
    assert rec_sp["pull_upgraded_after_budget_override"] is True
    assert rec_sp["bounded_weight_recovery_attempted"] is True
    assert "pull_error" not in rec_sp, "Completed pull should not be recorded as a pull failure"

    # 3d. Under-budget weight pull aborted by tight remaining budget transitions ONCE to bounded weight recovery pull!
    #     - If bounded recovery succeeds, weights are recovered without pull_error and VM stops (rc=124).
    #     - If bounded recovery ALSO aborts on budget, stops immediately (no retries), records loss, stops VM.
    #     - If remote pipeline failed (rc=2) and recovery pull aborts on budget, preserves real exit code 2 (not 124).
    class _UnderBudgetThenBoundedRecoveryRunner(_FakeRunner):
        def __init__(self, *, fail_recovery: bool = False, **kw):
            super().__init__(**kw)
            self.pull_attempts = 0
            self.pull_timeouts: list[float | None] = []
            self.fail_recovery = fail_recovery

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.pull_attempts += 1
            self.pull_timeouts.append(kwargs.get("timeout"))
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
            if self.pull_attempts == 1 or self.fail_recovery:
                raise colab.ColabBudgetExceededError("rsync download aborted: --cu-budget exceeded during transfer")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_HAS_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def usage(self):
            # 1=pre-run(1000), 2=post-alloc(999), 3=post-sync_up(999), 4=job completion(950.1 -> rem=0.1 CU -> ~36s),
            # 5+=pre_pull/recovery(950.1 -> bounded recovery has full 300s cap!).
            self.usage_calls += 1
            bal = 1000.0 if self.usage_calls == 1 else (999.0 if self.usage_calls <= 3 else 950.1)
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_rec_ok = _UnderBudgetThenBoundedRecoveryRunner(session_info=good_sess, hw=good_hw, remote_rc=0, fail_recovery=False)
    rc_rec_ok = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-rec-pull-succeed",
        session_name="sess-r18",
        no_publish=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_rec_ok,
    )
    assert rc_rec_ok == 124
    assert r_rec_ok.pull_attempts == 2, "Must transition ONCE from tight under-budget pull to bounded recovery pull"
    assert r_rec_ok.pull_timeouts[0] is not None and r_rec_ok.pull_timeouts[1] is not None
    assert r_rec_ok.pull_timeouts[1] > r_rec_ok.pull_timeouts[0], (
        "Bounded recovery pull must receive recovery window (> tight 36s remaining normal budget)"
    )
    assert ("stop_session", "sess-r18") in r_rec_ok.calls
    rec_rok = json.loads((tmp_path / "runs/test/r18-rec-pull-succeed/colab_session.json").read_text(encoding="utf-8"))
    assert rec_rok["cu_budget_exceeded"] is True
    assert rec_rok["bounded_weight_recovery_attempted"] is True
    assert "pull_error" not in rec_rok
    assert "unpublished_weights_lost_on_budget_stop" not in rec_rok

    r_rec_ab = _UnderBudgetThenBoundedRecoveryRunner(session_info=good_sess, hw=good_hw, remote_rc=0, fail_recovery=True)
    rc_rec_ab = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-rec-pull-abort",
        session_name="sess-r18",
        no_publish=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_rec_ab,
    )
    assert rc_rec_ab == 124
    assert r_rec_ab.pull_attempts == 2, "1 under-budget abort + 1 bounded recovery abort (no retries after budget abort)"
    assert ("stop_session", "sess-r18") in r_rec_ab.calls
    rec_ra = json.loads((tmp_path / "runs/test/r18-rec-pull-abort/colab_session.json").read_text(encoding="utf-8"))
    assert rec_ra["cu_budget_exceeded"] is True
    assert rec_ra["cu_budget_exceeded_stage"] == "pull_run_dir", "First exceeded stage must not be overwritten"
    assert rec_ra["bounded_weight_recovery_attempted"] is True
    assert rec_ra["bounded_weight_recovery_budget_exceeded"] is True
    assert rec_ra["unpublished_weights_lost_on_budget_stop"] is True
    assert rec_ra.get("session_preserved_for_pull_recovery") is not True

    # 3e. Final pull attempt failing with an ordinary error right after crossing --cu-budget MUST still detect
    #     budget exhaustion (not preserve an over-budget VM!), attempt bounded weight recovery, and stop the VM!
    class _FinalPullErrorOverBudgetRunner(_FakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pull_attempts = 0
            self.over_budget = False

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.pull_attempts += 1
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
            if self.pull_attempts == 3:
                # Cross budget right on the 3rd (final) normal attempt and raise ordinary rsync RuntimeError!
                self.over_budget = True
            raise RuntimeError("transient ssh disconnect")

        def usage(self):
            bal = 940.0 if self.over_budget else (1000.0 if self.usage_calls == 0 else 999.0)
            self.usage_calls += 1
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_fin_err = _FinalPullErrorOverBudgetRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    rc_fin_err = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-final-pull-err-bud",
        session_name="sess-r18",
        no_publish=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_fin_err,
    )
    assert rc_fin_err == 124
    assert ("stop_session", "sess-r18") in r_fin_err.calls, "Final pull failure over budget must stop VM, not preserve"
    rec_fe = json.loads((tmp_path / "runs/test/r18-final-pull-err-bud/colab_session.json").read_text(encoding="utf-8"))
    assert rec_fe["cu_budget_exceeded"] is True
    assert rec_fe["cu_budget_exceeded_stage"] == "pull_run_dir"
    assert rec_fe["bounded_weight_recovery_attempted"] is True
    assert rec_fe["unpublished_weights_lost_on_budget_stop"] is True
    assert rec_fe.get("session_preserved_for_pull_recovery") is not True

    # Non-zero remote job exit code (e.g. rc=2) MUST be preserved even if recovery pull aborts on budget (not masked as 124).
    r_rec_rc2 = _UnderBudgetThenBoundedRecoveryRunner(session_info=good_sess, hw=good_hw, remote_rc=2, fail_recovery=True)
    rc_rec_rc2 = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-rec-pull-rc2",
        session_name="sess-r18",
        no_publish=True,
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_rec_rc2,
    )
    assert rc_rec_rc2 == 2, "Non-zero remote job_rc must be preserved instead of masked as 124 on pull budget abort"
    rec_rc2 = json.loads((tmp_path / "runs/test/r18-rec-pull-rc2/colab_session.json").read_text(encoding="utf-8"))
    assert rec_rc2["remote_exit_code"] == 2
    assert rec_rc2["cu_budget_exceeded"] is True
    assert rec_rc2["unpublished_weights_lost_on_budget_stop"] is True

    # 4. Interrupt (KeyboardInterrupt) during tokenless Phase A AND tokenless single-phase with --keep-session
    #    MUST still reap the launched driver before leaving the session running!
    for label, no_pub in (("phase-a", False), ("single-tokenless", True)):
        class _TokenlessInterruptRunner(_FakeRunner):
            def __init__(self, *, fail_reap: bool = False, **kw):
                super().__init__(**kw)
                self.reap_nonces: list[str] = []
                self.fail_reap = fail_reap

            def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
                raise KeyboardInterrupt("user Ctrl-C during tokenless driver")

            def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
                if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                    self.reap_nonces.append(stdin_text)
                    if self.fail_reap:
                        return subprocess.CompletedProcess(
                            args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__"
                        )
                return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        r_int = _TokenlessInterruptRunner(session_info=good_sess, hw=good_hw)
        rc_int = colab.run_colab_pipeline(
            model="org/m",
            run_dir=f"runs/test/r18-int-{label}",
            session_name="sess-r18",
            no_publish=no_pub,
            keep_session=True,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_int,
        )
        assert rc_int == 130
        assert len(r_int.reap_nonces) == 1, f"Interrupted tokenless {label} with --keep-session must reap driver"
        assert ("stop_session", "sess-r18") not in r_int.calls
        rec_int = json.loads((tmp_path / f"runs/test/r18-int-{label}/colab_session.json").read_text(encoding="utf-8"))
        assert rec_int["driver_stop_verified"] is True

        r_int_fail = _TokenlessInterruptRunner(session_info=good_sess, hw=good_hw, fail_reap=True)
        capsys.readouterr()
        rc_int_fail = colab.run_colab_pipeline(
            model="org/m",
            run_dir=f"runs/test/r18-int-fail-{label}",
            session_name="sess-r18",
            no_publish=no_pub,
            keep_session=True,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_int_fail,
        )
        assert rc_int_fail == 130
        err_int_fail = capsys.readouterr().err
        assert "may still be running" in err_int_fail
        rec_if = json.loads(
            (tmp_path / f"runs/test/r18-int-fail-{label}/colab_session.json").read_text(encoding="utf-8")
        )
        assert rec_if["driver_stop_verified"] is False
        assert rec_if["active_driver_possibly_running"] is True

    # 5. Accurate log wording when publish succeeded, stop verification failed, and --keep-session is set.
    class _KeepPublishUnverifiedStopRunner(_FakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if stdin_text and "__ABLATOR_REAP_CLEAN__" in stdin_text:
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="__ABLATOR_REAP_SURVIVORS__")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_word = _KeepPublishUnverifiedStopRunner(session_info=good_sess, hw=good_hw, remote_rc=0)
    capsys.readouterr()
    rc_word = colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/r18-keep-wording",
        session_name="sess-r18",
        hf_token_all_phases=True,
        keep_session=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_word,
    )
    assert rc_word == 1
    err_word = capsys.readouterr().err
    assert "retained due to --keep-session" in err_word
    assert "stopping session 'sess-r18'" not in err_word


# ---------------------------------------------------------------------------
# Issue #1397: Detached Jupyter-kernel background execution & self-unassign
# ---------------------------------------------------------------------------
