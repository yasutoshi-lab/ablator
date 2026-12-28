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
    import shlex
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


def test_round18_budget_overrides_keep_transfer_guards_tokenless_interrupt_reap_and_finite_validation(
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


def test_round4_detach_budget_self_unassign_guard_attach_grace_none_no_pull_recovery_and_timeouts(
    tmp_path, monkeypatch, capsys
):
    import os
    import signal
    import sys
    import time

    # 1. --detach --cu-budget combined with --no-self-unassign or --keep-session is rejected upfront.
    for kw in ({"self_unassign": False}, {"keep_session": True}):
        with pytest.raises(ValueError, match="cannot be combined with --no-self-unassign or --keep-session"):
            colab.run_colab_pipeline(
                model="org/m",
                detach=True,
                no_publish=True,
                cu_budget=100.0,
                dry_run=True,
                repo_root=tmp_path,
                **kw,
            )

    # 2. --max-wall-hours with large reserve_seconds is capped inside 24h ceiling.
    assert colab.compute_effective_max_wall_seconds(
        max_wall_hours=23.0, cu_budget=None, rate_cu_per_hour=None, detach=True, reserve_seconds=7200.0
    ) == pytest.approx(22.0 * 3600.0)

    # 3. attach on a non-detach (ssh) record with self_unassign_grace_seconds=None does NOT raise TypeError,
    # and attach clamps poll_seconds > grace/3 for self-unassigning sessions.
    sess_info, hw = _good_a100_session_and_hw("sess-r4-att")
    ssh_rec_dir = tmp_path / "runs/m/ssh_rec"
    ssh_rec_dir.mkdir(parents=True)
    (ssh_rec_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r4-att",
                "model": "org/m",
                "run_dir": "runs/m/ssh_rec",
                "detached": False,
                "self_unassign": False,
                "self_unassign_grace_seconds": None,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    fake_ssh_att = _DetachFakeRunner(session_info=sess_info, hw=hw, remote_rc=0)
    assert colab.colab_attach(session_name="sess-r4-att", poll_seconds=60.0, repo_root=tmp_path, runner=fake_ssh_att) == 0

    # Clamp check when self_unassign=True and poll_seconds=60 > grace/3 (15s).
    clamp_dir = tmp_path / "runs/m/clamp"
    clamp_dir.mkdir(parents=True)
    (clamp_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r4-clamp",
                "model": "org/m",
                "run_dir": "runs/m/clamp",
                "detached": True,
                "self_unassign": True,
                "self_unassign_grace_seconds": 45,
            }
        ),
        encoding="utf-8",
    )
    clamp_sess, clamp_hw = _good_a100_session_and_hw("sess-r4-clamp")
    capsys.readouterr()
    assert (
        colab.colab_attach(
            session_name="sess-r4-clamp",
            poll_seconds=60.0,
            repo_root=tmp_path,
            runner=_DetachFakeRunner(session_info=clamp_sess, hw=clamp_hw, remote_rc=0),
        )
        == 0
    )
    assert "Clamping attach poll interval from 60s to 15s" in capsys.readouterr().err

    # 4. attach with --no-pull-artifacts on a preserved publish-failure VM MUST NOT touch pull_done or stop VM!
    pub_rec_dir = tmp_path / "runs/m/pub_rec"
    pub_rec_dir.mkdir(parents=True)
    (pub_rec_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-pub-rec",
                "model": "org/m",
                "run_dir": "runs/m/pub_rec",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    pub_sess, pub_hw = _good_a100_session_and_hw("sess-pub-rec")
    fake_nopull = _DetachFakeRunner(
        session_info=pub_sess,
        hw=pub_hw,
        remote_rc=2,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "exit_code": 2,
            "remote_run_dir": "/content/ablator/runs/m/pub_rec",
        },
    )
    rc_np = colab.colab_attach(
        session_name="sess-pub-rec",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=fake_nopull,
    )
    assert rc_np == 2
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_nopull.calls)
    assert not any(c[0] == "stop_session" for c in fake_nopull.calls)

    # 5. Standalone colab_pull interrupted by SIGTERM cleans up pull_in_progress and returns 143.
    class _SigtermPullRunner(_DetachFakeRunner):
        def pull_run_dir(self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False):
            os.kill(os.getpid(), signal.SIGTERM)

    fake_sig = _SigtermPullRunner(session_info=pub_sess, hw=pub_hw)
    rc_sig = colab.colab_pull(session_name="sess-pub-rec", repo_root=tmp_path, runner=fake_sig)
    assert rc_sig == 128 + int(signal.SIGTERM)
    assert any(c[0] == "ssh_run" and f"rm -f {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2] for c in fake_sig.calls)

    # 6. Budgeted publish-failure recovery uses budget_hard_wall_seconds (not reduced max_wall_seconds)
    # and exits early when pull_done arrives!
    fake_pkg = tmp_path / "fake_site_r4"
    unassign_marker = tmp_path / "unassigned_r4.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker)

    remote_run_dir = tmp_path / "run_r4"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    driver_fail = tmp_path / "driver_r4_fail.sh"
    driver_fail.write_text("#!/usr/bin/env bash\nsleep 0.5\nexit 2\n", encoding="utf-8")
    driver_fail.chmod(0o700)

    pull_done_f = tmp_path / "pd_r4"
    rc_f = tmp_path / "rc_r4"
    status_f = tmp_path / "st_r4.json"
    # Driver takes ~0.5s, max_wall=0.7s, but budget_hard_wall=10.0s -> runner MUST hold past 0.7s until pull_done!
    script = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-r4-hard",
        driver_script_path=str(driver_fail),
        log_file=str(tmp_path / "job_r4.log"),
        rc_file=str(rc_f),
        pid_file=str(tmp_path / "pid_r4"),
        env_file=str(tmp_path / "env_r4"),
        status_file=str(status_f),
        pull_in_progress_file=str(tmp_path / "pip_r4"),
        pull_done_file=str(pull_done_f),
        budget_stop_file=str(tmp_path / "bs_r4"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_timeout_seconds=1.0,
        max_wall_seconds=0.7,
        budget_hard_wall_seconds=10.0,
        drive_backup_dir=str(tmp_path / "drv_r4"),
        will_publish=True,
        discard_artifacts=False,
        cu_budget_enforced=True,
    )
    runner_py = tmp_path / "runner_r4.py"
    runner_py.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen([sys.executable, str(runner_py)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        dl = time.monotonic() + 10.0
        while not rc_f.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_f.is_file()
        # Still alive well past max_wall=0.7s because budget_hard_wall=10.0s preserves recovery window!
        time.sleep(0.8)
        assert proc.poll() is None
        assert not unassign_marker.is_file()
        pull_done_f.write_text("1", encoding="utf-8")
        proc.wait(timeout=10.0)
        assert proc.returncode == 0
        assert unassign_marker.is_file()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # 7. Hung Drive flush_and_unmount() times out via drive_backup_timeout_seconds, preserves drive_backup_ok=True
    # while recording drive_flushed=False + drive_flush_error, and still unassigns!
    unassign_marker_drv = tmp_path / "unassigned_drv.flag"
    _install_fake_colab_pkgs(fake_pkg, unassign_marker_drv)
    (fake_pkg / "google" / "colab" / "drive.py").write_text(
        "import time\ndef flush_and_unmount():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    driver_ok = tmp_path / "driver_ok_r4.sh"
    driver_ok.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok.chmod(0o700)
    st_drv = tmp_path / "st_drv.json"
    script_drv = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-drv-hang",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_drv.log"),
        rc_file=str(tmp_path / "rc_drv"),
        pid_file=str(tmp_path / "pid_drv"),
        env_file=str(tmp_path / "env_drv"),
        status_file=str(st_drv),
        pull_in_progress_file=str(tmp_path / "pip_drv"),
        pull_done_file=str(tmp_path / "pd_drv"),
        budget_stop_file=str(tmp_path / "bs_drv"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        drive_backup_timeout_seconds=1.0,
        drive_flush_timeout_seconds=1.0,
        drive_backup_dir=str(tmp_path / "drv_hang"),
    )
    # Force the /content/drive/ flush path inside the generated test script to exercise hung flush_and_unmount().
    script_drv = script_drv.replace('str(drive_dir).startswith("/content/drive/")', "True")
    runner_drv = tmp_path / "runner_drv.py"
    runner_drv.write_text(script_drv, encoding="utf-8")
    t0 = time.monotonic()
    p_drv = subprocess.run([sys.executable, str(runner_drv)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert p_drv.returncode == 0, p_drv.stderr
    assert time.monotonic() - t0 < 5.0
    assert unassign_marker_drv.is_file(), "runtime.unassign() must still run after Drive flush timeout"
    st_drv_obj = json.loads(st_drv.read_text(encoding="utf-8"))
    assert st_drv_obj["drive_backup_ok"] is True
    assert st_drv_obj["drive_flushed"] is False
    assert "timed out" in st_drv_obj["drive_flush_error"]


def test_round5_external_budget_stop_pgid_kill_no_pull_preserve_recovery_hold_and_pull_marker(tmp_path, capsys):
    import os
    import signal
    import sys
    import time

    fake_pkg = tmp_path / "fake_site_r5"
    remote_run_dir = tmp_path / "run_r5"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    # 1. External attach --cu-budget stop (REMOTE_BUDGET_STOP_FILE + SIGTERM) MUST trigger forced unassign
    # instead of being misclassified as a publish failure!
    u_ext = tmp_path / "unassigned_ext.flag"
    _install_fake_colab_pkgs(fake_pkg, u_ext)
    driver_sleep = tmp_path / "driver_sleep_r5.sh"
    driver_sleep.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver_sleep.chmod(0o700)
    bs_f = tmp_path / "budget_stop_r5"
    pid_f = tmp_path / "pid_ext_r5"
    st_ext = tmp_path / "st_ext_r5.json"
    script_ext = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-ext-bud",
        driver_script_path=str(driver_sleep),
        log_file=str(tmp_path / "job_ext.log"),
        rc_file=str(tmp_path / "rc_ext"),
        pid_file=str(pid_f),
        env_file=str(tmp_path / "env_ext"),
        status_file=str(st_ext),
        pull_in_progress_file=str(tmp_path / "pip_ext"),
        pull_done_file=str(tmp_path / "pd_ext"),
        budget_stop_file=str(bs_f),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        recovery_hold_seconds=30.0,
        will_publish=True,
        cu_budget_enforced=False,
    )
    runner_ext = tmp_path / "runner_ext.py"
    runner_ext.write_text(script_ext, encoding="utf-8")
    p_ext = subprocess.Popen([sys.executable, str(runner_ext)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        dl = time.monotonic() + 10.0
        while not pid_f.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        drv_pid = int(pid_f.read_text(encoding="utf-8").strip())
        bs_f.write_text("1", encoding="utf-8")
        os.killpg(drv_pid, signal.SIGTERM)
        p_ext.wait(timeout=10.0)
        assert p_ext.returncode == 0
        assert u_ext.is_file(), "External budget stop MUST unassign immediately instead of preserving VM"
        st_ext_obj = json.loads(st_ext.read_text(encoding="utf-8"))
        assert st_ext_obj["reason"] == "budget_exceeded_external"
        assert st_ext_obj.get("preserved_for_publish_recovery") is not True
    finally:
        if p_ext.poll() is None:
            p_ext.kill()
            p_ext.wait(timeout=5)

    # 2. _terminate_proc_group kills a surviving child in the process group even after bash exits early!
    u_pg = tmp_path / "unassigned_pg.flag"
    _install_fake_colab_pkgs(fake_pkg, u_pg)
    stubborn_pid_file = tmp_path / "stubborn.pid"
    driver_stubborn = tmp_path / "driver_stubborn.sh"
    driver_stubborn.write_text(
        "#!/usr/bin/env bash\n"
        f"{shlex.quote(sys.executable)} -c \"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\" &\n"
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
        pull_done_file=str(tmp_path / "pd_pg"),
        budget_stop_file=str(tmp_path / "bs_pg"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
    ).replace("grace_sec=15.0", "grace_sec=0.5")
    runner_pg = tmp_path / "runner_pg.py"
    runner_pg.write_text(script_pg, encoding="utf-8")
    p_pg = subprocess.run([sys.executable, str(runner_pg)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_pg.returncode == 0, p_pg.stderr
    stubborn_pid = int(stubborn_pid_file.read_text(encoding="utf-8").strip())
    try:
        deadline_st = time.monotonic() + 2.0
        dead_or_z = False
        while time.monotonic() < deadline_st:
            try:
                os.kill(stubborn_pid, 0)
            except ProcessLookupError:
                dead_or_z = True
                break
            try:
                raw_st = Path(f"/proc/{stubborn_pid}/stat").read_text(encoding="utf-8", errors="replace")
                rp_st = raw_st.rfind(")")
                if rp_st != -1 and raw_st[rp_st + 2 :].split()[0] == "Z":
                    dead_or_z = True
                    break
            except OSError:
                dead_or_z = True
                break
            time.sleep(0.05)
        assert dead_or_z, f"stubborn child pid={stubborn_pid} survived PGID termination"
    finally:
        try:
            os.kill(stubborn_pid, 9)
        except OSError:
            pass

    # 3. recovery_hold_seconds holds for --no-self-unassign with unpublished weights until pull_done,
    #    AND does NOT hold when will_publish=True succeeded (rc=0)!
    u_hold = tmp_path / "unassigned_hold.flag"
    _install_fake_colab_pkgs(fake_pkg, u_hold)
    driver_ok = tmp_path / "driver_ok_r5.sh"
    driver_ok.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok.chmod(0o700)
    pd_hold = tmp_path / "pd_hold"
    rc_hold = tmp_path / "rc_hold"
    script_hold = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-hold",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_hold.log"),
        rc_file=str(rc_hold),
        pid_file=str(tmp_path / "pid_hold"),
        env_file=str(tmp_path / "env_hold"),
        status_file=str(tmp_path / "st_hold.json"),
        pull_in_progress_file=str(tmp_path / "pip_hold"),
        pull_done_file=str(pd_hold),
        budget_stop_file=str(tmp_path / "bs_hold"),
        self_unassign=False,
        recovery_hold_seconds=15.0,
        will_publish=False,
    )
    runner_hold = tmp_path / "runner_hold.py"
    runner_hold.write_text(script_hold, encoding="utf-8")
    p_hold = subprocess.Popen([sys.executable, str(runner_hold)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        dl = time.monotonic() + 10.0
        while not rc_hold.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        time.sleep(0.5)
        assert p_hold.poll() is None, "Expected recovery hold to keep kernel cell alive until pull_done"
        pd_hold.write_text("1", encoding="utf-8")
        p_hold.wait(timeout=10.0)
        assert p_hold.returncode == 0
        assert not u_hold.is_file()
    finally:
        if p_hold.poll() is None:
            p_hold.kill()
            p_hold.wait(timeout=5)

    # When publish succeeded (will_publish=True, rc=0), --no-self-unassign does NOT hold unnecessarily!
    script_nohold = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-nohold",
        driver_script_path=str(driver_ok),
        log_file=str(tmp_path / "job_nh.log"),
        rc_file=str(tmp_path / "rc_nh"),
        pid_file=str(tmp_path / "pid_nh"),
        env_file=str(tmp_path / "env_nh"),
        status_file=str(tmp_path / "st_nh.json"),
        pull_in_progress_file=str(tmp_path / "pip_nh"),
        pull_done_file=str(tmp_path / "pd_nh"),
        budget_stop_file=str(tmp_path / "bs_nh"),
        self_unassign=False,
        recovery_hold_seconds=15.0,
        will_publish=True,
    )
    runner_nh = tmp_path / "runner_nh.py"
    runner_nh.write_text(script_nohold, encoding="utf-8")
    t0 = time.monotonic()
    p_nh = subprocess.run([sys.executable, str(runner_nh)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert p_nh.returncode == 0 and (time.monotonic() - t0) < 4.0

    # 4. Budgeted max_wall_seconds_exceeded forces unassign even when self_unassign=False (defense-in-depth).
    u_force = tmp_path / "unassigned_force.flag"
    _install_fake_colab_pkgs(fake_pkg, u_force)
    script_force = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-force",
        driver_script_path=str(driver_sleep),
        log_file=str(tmp_path / "job_f.log"),
        rc_file=str(tmp_path / "rc_f"),
        pid_file=str(tmp_path / "pid_f"),
        env_file=str(tmp_path / "env_f"),
        status_file=str(tmp_path / "st_f.json"),
        pull_in_progress_file=str(tmp_path / "pip_f"),
        pull_done_file=str(tmp_path / "pd_f"),
        budget_stop_file=str(tmp_path / "bs_f"),
        self_unassign=False,
        max_wall_seconds=0.3,
        cu_budget_enforced=True,
    )
    runner_f = tmp_path / "runner_force.py"
    runner_f.write_text(script_force, encoding="utf-8")
    p_f = subprocess.run([sys.executable, str(runner_f)], capture_output=True, text=True, env=env, timeout=15, check=False)
    assert p_f.returncode == 0
    assert u_force.is_file()

    # 5. attach with --no-pull-artifacts on --no-publish --no-self-unassign preserves VM (does NOT stop/destroy weights)!
    noself_sess, noself_hw = _good_a100_session_and_hw("sess-noself-np")
    noself_dir = tmp_path / "runs/m/noself-np"
    noself_dir.mkdir(parents=True)
    (noself_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-noself-np",
                "model": "org/m",
                "run_dir": "runs/m/noself-np",
                "detached": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    fake_np_ns = _DetachFakeRunner(session_info=noself_sess, hw=noself_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-noself-np", pull_artifacts=False, poll_seconds=0.0, repo_root=tmp_path, runner=fake_np_ns
    ) == 0
    assert not any(c[0] == "stop_session" for c in fake_np_ns.calls)
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_np_ns.calls)

    # 6. Already-inactive attach reads local colab_remote_status.json exit_code=0 -> returns 0!
    done_dir = tmp_path / "runs/m/done-local"
    done_dir.mkdir(parents=True)
    (done_dir / "colab_session.json").write_text(
        json.dumps({"session_name": "sess-done-loc", "model": "org/m", "run_dir": "runs/m/done-local", "detached": True}),
        encoding="utf-8",
    )
    (done_dir / "colab_remote_status.json").write_text(json.dumps({"exit_code": 0, "state": "finished"}), encoding="utf-8")
    assert colab.colab_attach(
        session_name="sess-done-loc", repo_root=tmp_path, runner=_DetachFakeRunner(session_info=None, hw=noself_hw)
    ) == 0

    # 7. Standalone colab_pull on a preserved_for_publish_recovery VM pulls artifacts AND touches pull_done!
    pres_sess, pres_hw = _good_a100_session_and_hw("sess-pres-pull")
    fake_pres_pull = _DetachFakeRunner(
        session_info=pres_sess,
        hw=pres_hw,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "remote_run_dir": "/content/ablator/runs/m/pres",
        },
    )
    assert colab.colab_pull(session_name="sess-pres-pull", repo_root=tmp_path, runner=fake_pres_pull) == 0
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in fake_pres_pull.calls)
    assert any(c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_DONE_FILE}" in c[2] for c in fake_pres_pull.calls)

    # 8. _touch_pull_in_progress_marker creates a unique per-pull marker inside REMOTE_PULL_IN_PROGRESS_DIR,
    #    checks returncode, refreshes sessions(), and retries once!
    class _RetryMarkerRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.marker_attempts = 0

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in remote_cmd:
                self.marker_attempts += 1
                rc_m = 255 if self.marker_attempts == 1 else 0
                return subprocess.CompletedProcess(args=[], returncode=rc_m, stdout="", stderr="401" if rc_m else "")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_mk = _RetryMarkerRunner(session_info=pres_sess, hw=pres_hw)
    mk1 = colab._touch_pull_in_progress_marker(r_mk, "sess-pres-pull")
    assert mk1 is not None and mk1.startswith(f"{colab.REMOTE_PULL_IN_PROGRESS_DIR}/")
    assert r_mk.marker_attempts == 2
    assert any(c[0] == "sessions" for c in r_mk.calls)
    mk2 = colab._touch_pull_in_progress_marker(r_mk, "sess-pres-pull")
    assert mk2 is not None and mk2 != mk1


def test_round6_inflight_pull_done_concurrent_markers_attach_rate_drive_split_and_clean_budget_race(tmp_path, monkeypatch):
    import os
    import sys
    import time
    from datetime import datetime, timedelta, timezone

    fake_pkg = tmp_path / "fake_site_r6"
    remote_run_dir = tmp_path / "run_r6"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    # 1. In-flight colab_pull on a --no-self-unassign session MUST NOT touch REMOTE_PULL_DONE_FILE while job runs!
    inflight_dir = tmp_path / "runs/m/inflight-pull"
    inflight_dir.mkdir(parents=True)
    (inflight_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-inflight-pull",
                "model": "org/m",
                "run_dir": "runs/m/inflight-pull",
                "detached": True,
                "self_unassign": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    inf_sess, inf_hw = _good_a100_session_and_hw("sess-inflight-pull")
    fake_inf_pull = _DetachFakeRunner(
        session_info=inf_sess,
        hw=inf_hw,
        remote_status_json={"state": "running", "remote_run_dir": "/content/ablator/runs/m/inflight-pull"},
    )
    assert colab.colab_pull(session_name="sess-inflight-pull", repo_root=tmp_path, runner=fake_inf_pull) == 0
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_inf_pull.calls)

    # 1b. Kernel runner deletes/ignores a stale pull_done touched while the job was still running and holds
    #     until a fresh post-completion pull_done arrives!
    u_stale = tmp_path / "unassigned_stale.flag"
    _install_fake_colab_pkgs(fake_pkg, u_stale)
    pd_stale = tmp_path / "pd_stale"
    rc_stale = tmp_path / "rc_stale"
    driver_touches_stale = tmp_path / "driver_stale_pd.sh"
    driver_touches_stale.write_text(
        f"#!/usr/bin/env bash\ntouch {shlex.quote(str(pd_stale))}\nsleep 0.2\nexit 0\n",
        encoding="utf-8",
    )
    driver_touches_stale.chmod(0o700)
    script_stale = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-stale-pd",
        driver_script_path=str(driver_touches_stale),
        log_file=str(tmp_path / "job_stale.log"),
        rc_file=str(rc_stale),
        pid_file=str(tmp_path / "pid_stale"),
        env_file=str(tmp_path / "env_stale"),
        status_file=str(tmp_path / "st_stale.json"),
        pull_in_progress_file=str(tmp_path / "pip_stale"),
        pull_in_progress_dir=str(tmp_path / "pip_stale.d"),
        pull_done_file=str(pd_stale),
        budget_stop_file=str(tmp_path / "bs_stale"),
        self_unassign=False,
        recovery_hold_seconds=15.0,
        will_publish=False,
    )
    runner_stale = tmp_path / "runner_stale.py"
    runner_stale.write_text(script_stale, encoding="utf-8")
    p_stale = subprocess.Popen(
        [sys.executable, str(runner_stale)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_stale.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_stale.is_file()
        # Stale pull_done created during job execution MUST have been cleared; runner MUST stay alive in hold!
        time.sleep(0.8)
        assert p_stale.poll() is None, "Runner exited hold due to stale pre-completion pull_done!"
        # Even a backdated pull_done (older than completion_ready_mtime) MUST be ignored!
        pd_stale.write_text("old", encoding="utf-8")
        old_t = os.path.getmtime(rc_stale) - 60.0
        os.utime(pd_stale, (old_t, old_t))
        time.sleep(0.8)
        assert p_stale.poll() is None, "Runner accepted backdated stale pull_done!"
        # Fresh post-completion pull_done releases hold cleanly!
        pd_stale.write_text("fresh", encoding="utf-8")
        p_stale.wait(timeout=8.0)
        assert p_stale.returncode == 0
    finally:
        if p_stale.poll() is None:
            p_stale.kill()
            p_stale.wait(timeout=5)

    # 2. Concurrent pulls: per-pull markers inside pull_in_progress_dir keep VM protected until ALL pulls clear,
    #    even after pull A clears its marker and touches pull_done!
    u_conc = tmp_path / "unassigned_conc.flag"
    _install_fake_colab_pkgs(fake_pkg, u_conc)
    pip_dir = tmp_path / "pip_conc.d"
    rc_conc = tmp_path / "rc_conc"
    pd_conc = tmp_path / "pd_conc"
    driver_conc = tmp_path / "driver_conc.sh"
    driver_conc.write_text(
        f"#!/usr/bin/env bash\nmkdir -p {shlex.quote(str(pip_dir))}\n"
        f"touch {shlex.quote(str(pip_dir / 'pullA'))} {shlex.quote(str(pip_dir / 'pullB'))}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    driver_conc.chmod(0o700)
    script_conc = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-conc",
        driver_script_path=str(driver_conc),
        log_file=str(tmp_path / "job_conc.log"),
        rc_file=str(rc_conc),
        pid_file=str(tmp_path / "pid_conc"),
        env_file=str(tmp_path / "env_conc"),
        status_file=str(tmp_path / "st_conc.json"),
        pull_in_progress_file=str(tmp_path / "pip_conc_legacy"),
        pull_in_progress_dir=str(pip_dir),
        pull_done_file=str(pd_conc),
        budget_stop_file=str(tmp_path / "bs_conc"),
        self_unassign=True,
        self_unassign_grace_seconds=1,
        pull_in_progress_max_seconds=20,
    )
    runner_conc = tmp_path / "runner_conc.py"
    runner_conc.write_text(script_conc, encoding="utf-8")
    p_conc = subprocess.Popen(
        [sys.executable, str(runner_conc)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_conc.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_conc.is_file()
        # Pull A finishes, removes ONLY pullA, and touches pull_done while pullB is STILL active!
        (pip_dir / "pullA").unlink()
        pd_conc.write_text("1", encoding="utf-8")
        time.sleep(2.2)
        assert not u_conc.exists(), "VM self-unassigned while concurrent pullB was still active!"
        assert p_conc.poll() is None
        # Now pullB finishes and removes its marker -> runner immediately unassigns!
        (pip_dir / "pullB").unlink()
        p_conc.wait(timeout=8.0)
        assert p_conc.returncode == 0
        assert u_conc.is_file()
    finally:
        if p_conc.poll() is None:
            p_conc.kill()
            p_conc.wait(timeout=5)

    # 3. colab_attach passes rate_cu_per_hour and started_mono from saved record so transient `colab usage`
    #    failures use rate estimation instead of fail-closing a healthy within-budget job!
    att_dir = tmp_path / "runs/m/att-rate"
    att_dir.mkdir(parents=True)
    started_30m_ago = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    (att_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-att-rate",
                "model": "org/m",
                "run_dir": "runs/m/att-rate",
                "detached": True,
                "self_unassign": True,
                "cu_budget": 100.0,
                "started_at": started_30m_ago,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    att_sess, att_hw = _good_a100_session_and_hw("sess-att-rate")

    class _TransientUsageFailAttachRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.poll_step = 0
            self.term_sent = False

        def usage(self):
            raise RuntimeError("transient 503 on colab usage")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if (
                colab.REMOTE_BUDGET_STOP_FILE in remote_cmd
                or colab.REMOTE_BUDGET_STOP_FILE in (stdin_text or "")
                or "signal.SIGTERM" in (stdin_text or "")
                or "kill -TERM" in remote_cmd
            ):
                self.term_sent = True
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            self.poll_step += 1
            if self.poll_step <= 4:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:1:\n", stderr=b"")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:0\n", stderr=b"")

    r_att_rate = _TransientUsageFailAttachRunner(session_info=att_sess, hw=att_hw)
    captured_mon_kwargs: dict[str, object] = {}
    orig_monitor = colab.monitor_remote_job

    def _spy_monitor(*args, **kwargs):
        captured_mon_kwargs.update(kwargs)
        kwargs["usage_poll_seconds"] = 0.0
        return orig_monitor(*args, **kwargs)

    monkeypatch.setattr(colab, "monitor_remote_job", _spy_monitor)
    rc_att_rate = colab.colab_attach(
        session_name="sess-att-rate",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_att_rate,
    )
    assert rc_att_rate == 0
    assert captured_mon_kwargs.get("rate_cu_per_hour") == pytest.approx(10.0)
    assert isinstance(captured_mon_kwargs.get("started_mono"), float)
    assert 1700.0 <= (time.monotonic() - float(captured_mon_kwargs["started_mono"])) <= 1900.0
    assert r_att_rate.term_sent is False, "attach killed healthy within-budget job when usage() failed transiently!"

    # 4. Separate Drive copy vs flush timeouts: a slow copy (~1.2s of 2.0s copy timeout) STILL gets the full
    #    flush timeout (~2.0s) so a 1.2s flush succeeds (total 2.4s > copy_timeout 2.0s)!
    u_split = tmp_path / "unassigned_split.flag"
    _install_fake_colab_pkgs(fake_pkg, u_split)
    (fake_pkg / "google" / "colab" / "drive.py").write_text(
        "import time\ndef flush_and_unmount():\n    time.sleep(1.2)\n",
        encoding="utf-8",
    )
    driver_ok_s = tmp_path / "driver_ok_split.sh"
    driver_ok_s.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ok_s.chmod(0o700)
    st_split = tmp_path / "st_split.json"
    script_split = (
        colab.build_remote_kernel_runner_script(
            remote_run_dir=str(remote_run_dir),
            session_name="sess-drv-split",
            driver_script_path=str(driver_ok_s),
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
            drive_backup_timeout_seconds=2.0,
            drive_flush_timeout_seconds=2.5,
            drive_backup_dir=str(tmp_path / "drv_split"),
        )
        .replace('str(drive_dir).startswith("/content/drive/")', "True")
        .replace(
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
            "time.sleep(1.2); _backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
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

    # 5. Clean completion (exit_code=0) racing with budget_stop_file preserves reason="completed" and exit_code=0,
    #    records budget_stop_observed=True, AND still forces unassign!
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


def test_round7_overlap_pull_repeat_marker_retries_ttl_and_dynamic_finalize_timeout(tmp_path, monkeypatch, capsys):
    import os
    import sys
    import time

    fake_pkg = tmp_path / "fake_site_r7"
    remote_run_dir = tmp_path / "run_r7"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    # 1. If the remote job finishes DURING an in-flight colab_pull transfer, colab_pull MUST run a second
    #    post-completion incremental pull pass BEFORE touching REMOTE_PULL_DONE_FILE!
    ov_dir = tmp_path / "runs/m/overlap"
    ov_dir.mkdir(parents=True)
    (ov_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-overlap",
                "model": "org/m",
                "run_dir": "runs/m/overlap",
                "detached": True,
                "self_unassign": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    ov_sess, ov_hw = _good_a100_session_and_hw("sess-overlap")

    class _OverlapPullRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pull_count = 0

        def pull_run_dir(self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False):
            self.pull_count += 1
            super().pull_run_dir(remote_run_dir, local_run_dir, session_name, pull_artifacts=pull_artifacts)
            # Simulate remote job completing during the first in-flight transfer!
            if self.pull_count == 1:
                self.remote_status_json = {
                    "state": "finished",
                    "exit_code": 0,
                    "remote_run_dir": "/content/ablator/runs/m/overlap",
                }

    r_ov = _OverlapPullRunner(
        session_info=ov_sess,
        hw=ov_hw,
        remote_status_json={"state": "running", "remote_run_dir": "/content/ablator/runs/m/overlap"},
    )
    assert colab.colab_pull(session_name="sess-overlap", repo_root=tmp_path, runner=r_ov) == 0
    assert r_ov.pull_count == 2, "Must repeat pull after observing mid-transfer completion before touching pull_done"
    # Verify pull_done was touched ONLY AFTER the second pull_run_dir!
    pull_idxs = [i for i, c in enumerate(r_ov.calls) if c[0] == "pull_run_dir"]
    done_idxs = [i for i, c in enumerate(r_ov.calls) if c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2]]
    assert len(pull_idxs) == 2 and len(done_idxs) == 1 and done_idxs[0] > pull_idxs[1]

    # 2. _clear_pull_in_progress_marker and _touch_pull_done_marker check returncode, refresh sessions(),
    #    retry once with force=True, and emit WARNING with stop instructions when retries fail!
    class _FlakyMarkerRunner(_DetachFakeRunner):
        def __init__(self, *, fail_always: bool = False, **kw):
            super().__init__(**kw)
            self.fail_always = fail_always
            self.attempts: list[tuple[str, bool]] = []

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_PULL_IN_PROGRESS_DIR in remote_cmd or colab.REMOTE_PULL_DONE_FILE in remote_cmd:
                self.attempts.append((remote_cmd, force))
                should_fail = self.fail_always or (len(self.attempts) == 1)
                return subprocess.CompletedProcess(
                    args=[], returncode=255 if should_fail else 0, stdout="", stderr="401 expired" if should_fail else ""
                )
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_clr = _FlakyMarkerRunner(session_info=ov_sess, hw=ov_hw)
    assert colab._clear_pull_in_progress_marker(r_clr, "sess-overlap", f"{colab.REMOTE_PULL_IN_PROGRESS_DIR}/abc") is True
    assert len(r_clr.attempts) == 2 and r_clr.attempts[1][1] is True
    assert any(c[0] == "sessions" for c in r_clr.calls)

    r_done_fail = _FlakyMarkerRunner(session_info=ov_sess, hw=ov_hw, fail_always=True)
    capsys.readouterr()
    assert colab._touch_pull_done_marker(r_done_fail, "sess-overlap") is False
    assert len(r_done_fail.attempts) == 2
    assert "stop --session sess-overlap" in capsys.readouterr().err

    # 3. Kernel runner marker TTL is anchored to max(marker_mtime, completion_ready_mtime):
    #    (a) a marker created BEFORE job completion (backdated 120s with 60s TTL) is NOT prematurely expired
    #        when grace wait starts (runner waits instead of unassigning after 1s grace!), AND
    #    (b) an orphaned marker whose post-completion age exceeds marker_ttl_seconds IS expired!
    u_pre = tmp_path / "unassigned_pre_ttl.flag"
    _install_fake_colab_pkgs(fake_pkg, u_pre)
    pip_pre_dir = tmp_path / "pip_pre_ttl.d"
    rc_pre = tmp_path / "rc_pre_ttl"
    pd_pre = tmp_path / "pd_pre_ttl"
    driver_pre = tmp_path / "driver_pre_ttl.sh"
    driver_pre.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_pre.chmod(0o700)
    script_pre = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-pre-ttl",
        driver_script_path=str(driver_pre),
        log_file=str(tmp_path / "job_pre_ttl.log"),
        rc_file=str(rc_pre),
        pid_file=str(tmp_path / "pid_pre_ttl"),
        pid_meta_file=str(tmp_path / "pid_meta_pre_ttl.json"),
        env_file=str(tmp_path / "env_pre_ttl"),
        status_file=str(tmp_path / "st_pre_ttl.json"),
        pull_in_progress_file=str(tmp_path / "pip_pre_legacy"),
        pull_in_progress_dir=str(pip_pre_dir),
        pull_done_file=str(pd_pre),
        budget_stop_file=str(tmp_path / "bs_pre_ttl"),
        self_unassign=True,
        self_unassign_grace_seconds=1,
        pull_in_progress_max_seconds=60,
    )
    runner_pre = tmp_path / "runner_pre_ttl.py"
    runner_pre.write_text(script_pre, encoding="utf-8")
    p_pre = subprocess.Popen(
        [sys.executable, str(runner_pre)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_pre.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_pre.is_file()
        # Plant a marker with mtime 120s BEFORE completion_ready_mtime (simulating an in-flight pull or
        # Drive-finalization marker created before completion): TTL must NOT expire it prematurely!
        pip_pre_dir.mkdir(parents=True, exist_ok=True)
        pre_marker = pip_pre_dir / "inflight_client"
        pre_marker.write_text("active", encoding="utf-8")
        pre_t = os.path.getmtime(rc_pre) - 120.0
        os.utime(pre_marker, (pre_t, pre_t))
        time.sleep(2.2)
        assert not u_pre.exists(), "Pre-completion pull marker was prematurely expired during grace wait!"
        assert p_pre.poll() is None
        pre_marker.unlink()
        pd_pre.write_text("1", encoding="utf-8")
        p_pre.wait(timeout=8.0)
        assert p_pre.returncode == 0
        assert u_pre.is_file()
    finally:
        if p_pre.poll() is None:
            p_pre.kill()
            p_pre.wait(timeout=5)

    # 3b. Post-completion orphaned marker DOES expire once post-completion age > marker_ttl_seconds!
    u_ttl = tmp_path / "unassigned_ttl.flag"
    _install_fake_colab_pkgs(fake_pkg, u_ttl)
    pip_ttl_dir = tmp_path / "pip_ttl.d"
    rc_ttl = tmp_path / "rc_ttl"
    pd_ttl = tmp_path / "pd_ttl"
    driver_ttl = tmp_path / "driver_ttl.sh"
    driver_ttl.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    driver_ttl.chmod(0o700)
    script_ttl = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-ttl",
        driver_script_path=str(driver_ttl),
        log_file=str(tmp_path / "job_ttl.log"),
        rc_file=str(rc_ttl),
        pid_file=str(tmp_path / "pid_ttl"),
        pid_meta_file=str(tmp_path / "pid_meta_ttl.json"),
        env_file=str(tmp_path / "env_ttl"),
        status_file=str(tmp_path / "st_ttl.json"),
        pull_in_progress_file=str(tmp_path / "pip_ttl_legacy"),
        pull_in_progress_dir=str(pip_ttl_dir),
        pull_done_file=str(pd_ttl),
        budget_stop_file=str(tmp_path / "bs_ttl"),
        self_unassign=True,
        self_unassign_grace_seconds=5,
        pull_in_progress_max_seconds=60,
    ).replace("marker_ttl_seconds = float(max(60, raw_pull_max) if raw_pull_max > 0 else 1800)", "marker_ttl_seconds = 1.0")
    runner_ttl = tmp_path / "runner_ttl.py"
    runner_ttl.write_text(script_ttl, encoding="utf-8")
    p_ttl = subprocess.Popen(
        [sys.executable, str(runner_ttl)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_ttl.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_ttl.is_file()
        pip_ttl_dir.mkdir(parents=True, exist_ok=True)
        orphan = pip_ttl_dir / "orphaned_client"
        orphan.write_text("stale", encoding="utf-8")
        pd_ttl.write_text("1", encoding="utf-8")
        p_ttl.wait(timeout=8.0)
        assert p_ttl.returncode == 0
        assert u_ttl.is_file()
        assert not orphan.exists()
    finally:
        if p_ttl.poll() is None:
            p_ttl.kill()
            p_ttl.wait(timeout=5)

    # 3c. Non-budget --max-wall-hours timeout stopping [7] publish with exported weights present MUST preserve
    #     the VM for publish recovery instead of self-unassigning and destroying weights!
    u_nb_wall = tmp_path / "unassigned_nb_wall.flag"
    _install_fake_colab_pkgs(fake_pkg, u_nb_wall)
    rc_nb_wall = tmp_path / "rc_nb_wall"
    st_nb_wall = tmp_path / "st_nb_wall.json"
    pd_nb_wall = tmp_path / "pd_nb_wall"
    driver_slow_wall = tmp_path / "driver_slow_wall.sh"
    driver_slow_wall.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver_slow_wall.chmod(0o700)
    script_nb_wall = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-nb-wall",
        driver_script_path=str(driver_slow_wall),
        log_file=str(tmp_path / "job_nb_wall.log"),
        rc_file=str(rc_nb_wall),
        pid_file=str(tmp_path / "pid_nb_wall"),
        pid_meta_file=str(tmp_path / "pid_meta_nb_wall.json"),
        env_file=str(tmp_path / "env_nb_wall"),
        status_file=str(st_nb_wall),
        pull_in_progress_file=str(tmp_path / "pip_nb_wall"),
        pull_in_progress_dir=str(tmp_path / "pip_nb_wall.d"),
        pull_done_file=str(pd_nb_wall),
        budget_stop_file=str(tmp_path / "bs_nb_wall"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.4,
        recovery_hold_seconds=15.0,
        will_publish=True,
        cu_budget_enforced=False,
    )
    runner_nb_wall = tmp_path / "runner_nb_wall.py"
    runner_nb_wall.write_text(script_nb_wall, encoding="utf-8")
    p_nb_wall = subprocess.Popen(
        [sys.executable, str(runner_nb_wall)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_nb_wall.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_nb_wall.is_file()
        time.sleep(0.8)
        assert not u_nb_wall.exists(), "Non-budget wall timeout with unpublished weights must preserve VM!"
        assert p_nb_wall.poll() is None
        st_nb = json.loads(st_nb_wall.read_text(encoding="utf-8"))
        assert st_nb["state"] == "preserved_for_publish_recovery"
        assert st_nb["preserved_for_publish_recovery"] is True
        assert st_nb["reason"] == "max_wall_seconds_exceeded"
        assert st_nb["cu_budget_enforced"] is False
        pd_nb_wall.write_text("1", encoding="utf-8")
        p_nb_wall.wait(timeout=8.0)
        assert p_nb_wall.returncode == 0
        # Receiving fresh pull_done on a self_unassign=True preserved VM MUST now unassign!
        assert u_nb_wall.is_file()
    finally:
        if p_nb_wall.poll() is None:
            p_nb_wall.kill()
            p_nb_wall.wait(timeout=5)

    # 3d. Explicit --no-pull-artifacts on a preserved_for_publish_recovery VM emits clear WARNING on stderr.
    pres_warn_sess, pres_warn_hw = _good_a100_session_and_hw("sess-pres-warn")
    fake_pres_warn = _DetachFakeRunner(
        session_info=pres_warn_sess,
        hw=pres_warn_hw,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "remote_run_dir": "/content/ablator/runs/m/presw",
        },
    )
    capsys.readouterr()
    assert colab.colab_pull(
        session_name="sess-pres-warn", pull_artifacts=False, repo_root=tmp_path, runner=fake_pres_warn
    ) == 0
    assert "pull excluded exported weights" in capsys.readouterr().err
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in fake_pres_warn.calls)

    # 4. colab_attach passes dynamic finalize_timeout_seconds computed from recorded Drive copy + flush timeouts!
    fin_dir = tmp_path / "runs/m/dyn-fin"
    fin_dir.mkdir(parents=True)
    (fin_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-dyn-fin",
                "model": "org/m",
                "run_dir": "runs/m/dyn-fin",
                "detached": True,
                "self_unassign": True,
                "drive_backup_timeout_seconds": 600.0,
                "drive_flush_timeout_seconds": 120.0,
            }
        ),
        encoding="utf-8",
    )
    fin_sess, fin_hw = _good_a100_session_and_hw("sess-dyn-fin")
    captured_fin: dict[str, object] = {}
    orig_mon = colab.monitor_remote_job

    def _spy_fin(*args, **kwargs):
        captured_fin.update(kwargs)
        return orig_mon(*args, **kwargs)

    monkeypatch.setattr(colab, "monitor_remote_job", _spy_fin)
    assert colab.colab_attach(
        session_name="sess-dyn-fin", poll_seconds=0.0, repo_root=tmp_path, runner=_DetachFakeRunner(session_info=fin_sess, hw=fin_hw)
    ) == 0
    assert captured_fin.get("finalize_timeout_seconds") == pytest.approx(840.0)


def test_round9_custom_run_dir_index_attach_budget_override_wall_vs_budget_and_remote_will_publish(tmp_path):
    import os
    import sys
    import time

    # 1. Custom --run-dir OUTSIDE runs/ is indexed and discoverable by attach --session and pull --session!
    cust_sess, cust_hw = _good_a100_session_and_hw("sess-custom-dir")
    fake_cust_launch = _DetachFakeRunner(session_info=cust_sess, hw=cust_hw, active_before_alloc=False)
    rc_launch = colab.run_colab_pipeline(
        model="org/m",
        run_dir="custom_experiments/exp1",
        session_name="sess-custom-dir",
        detach=True,
        no_publish=True,
        self_unassign=False,
        repo_root=tmp_path,
        runner=fake_cust_launch,
    )
    assert rc_launch == 0
    assert (tmp_path / "custom_experiments/exp1/colab_session.json").is_file()
    found_path, found_rec = colab.find_session_record(tmp_path, session_name="sess-custom-dir")
    assert found_path == (tmp_path / "custom_experiments/exp1/colab_session.json").resolve()
    assert isinstance(found_rec, dict) and found_rec["pull_artifacts"] is True

    # Pull by --session alone inherits pull_artifacts=True and targets custom_experiments/exp1!
    fake_cust_pull = _DetachFakeRunner(
        session_info=cust_sess,
        hw=cust_hw,
        remote_status_json={"state": "finished", "exit_code": 0, "remote_run_dir": "/content/ablator/custom_experiments/exp1"},
    )
    assert colab.colab_pull(session_name="sess-custom-dir", repo_root=tmp_path, runner=fake_cust_pull) == 0
    pull_c = [c for c in fake_cust_pull.calls if c[0] == "pull_run_dir"]
    assert pull_c and pull_c[-1][3] is True
    assert Path(pull_c[-1][2]) == (tmp_path / "custom_experiments/exp1").resolve()

    # 2. attach --cu-budget override on a non-budget run that preserved unpublished weights MUST NOT
    #    destroy weights (with pull_artifacts=False, neither touches pull_done nor stops VM; with
    #    pull_artifacts=None, upgrades pull to rescue weights first!).
    pres_ov_dir = tmp_path / "runs/m/pres-override"
    pres_ov_dir.mkdir(parents=True)
    (pres_ov_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-pres-ov",
                "model": "org/m",
                "run_dir": "runs/m/pres-override",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "cu_budget": None,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    pov_sess, pov_hw = _good_a100_session_and_hw("sess-pres-ov")

    class _PreservedOverrideRunner(_DetachFakeRunner):
        def usage(self):
            # Over the attach override --cu-budget=50 (spent=100 >= 50).
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_pov_nopull = _PreservedOverrideRunner(
        session_info=pov_sess,
        hw=pov_hw,
        remote_rc=124,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "reason": "max_wall_seconds_exceeded",
            "cu_budget_enforced": False,
            "max_wall_bound_by_budget": False,
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/pres-override",
        },
    )
    rc_pov_np = colab.colab_attach(
        session_name="sess-pres-ov",
        cu_budget=50.0,
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pov_nopull,
    )
    assert rc_pov_np == 124
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pov_nopull.calls)
    assert not any(c[0] == "stop_session" for c in r_pov_nopull.calls), "attach --cu-budget must NOT destroy preserved weights"

    # With pull_artifacts=None, attach rescues weights (pull_artifacts=True) before stopping!
    r_pov_rescue = _PreservedOverrideRunner(
        session_info=pov_sess,
        hw=pov_hw,
        remote_rc=124,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "reason": "max_wall_seconds_exceeded",
            "cu_budget_enforced": False,
            "max_wall_bound_by_budget": False,
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/pres-override",
        },
    )
    assert colab.colab_attach(
        session_name="sess-pres-ov",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pov_rescue,
    ) == 124
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_pov_rescue.calls)

    # 3. --cu-budget 1000 + shorter --max-wall-hours 2 sets max_wall_bound_by_budget=False so a wall timeout
    #    during publish still holds for budgeted recovery instead of immediately unassigning!
    fake_pkg = tmp_path / "fake_site_r9"
    remote_run_dir = tmp_path / "run_r9"
    (remote_run_dir / "artifacts").mkdir(parents=True)
    (remote_run_dir / "artifacts" / "model.safetensors").write_text("weights", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{fake_pkg}:{env.get('PYTHONPATH', '')}"

    u_wb = tmp_path / "unassigned_wb.flag"
    _install_fake_colab_pkgs(fake_pkg, u_wb)
    rc_wb = tmp_path / "rc_wb"
    st_wb = tmp_path / "st_wb.json"
    pd_wb = tmp_path / "pd_wb"
    driver_wb = tmp_path / "driver_wb.sh"
    driver_wb.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    driver_wb.chmod(0o700)
    script_wb = colab.build_remote_kernel_runner_script(
        remote_run_dir=str(remote_run_dir),
        session_name="sess-wall-under-bud",
        driver_script_path=str(driver_wb),
        log_file=str(tmp_path / "job_wb.log"),
        rc_file=str(rc_wb),
        pid_file=str(tmp_path / "pid_wb"),
        pid_meta_file=str(tmp_path / "pid_meta_wb.json"),
        env_file=str(tmp_path / "env_wb"),
        status_file=str(st_wb),
        pull_in_progress_file=str(tmp_path / "pip_wb"),
        pull_in_progress_dir=str(tmp_path / "pip_wb.d"),
        pull_done_file=str(pd_wb),
        budget_stop_file=str(tmp_path / "bs_wb"),
        self_unassign=True,
        self_unassign_grace_seconds=0,
        pull_in_progress_max_seconds=0,
        max_wall_seconds=0.4,
        budget_hard_wall_seconds=15.0,
        will_publish=True,
        cu_budget_enforced=True,
        max_wall_bound_by_budget=False,
    )
    runner_wb = tmp_path / "runner_wb.py"
    runner_wb.write_text(script_wb, encoding="utf-8")
    p_wb = subprocess.Popen(
        [sys.executable, str(runner_wb)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        dl = time.monotonic() + 10.0
        while not rc_wb.is_file() and time.monotonic() < dl:
            time.sleep(0.05)
        assert rc_wb.is_file()
        time.sleep(0.8)
        assert not u_wb.exists(), "Shorter --max-wall-hours under --cu-budget must hold for recovery!"
        st_wb_obj = json.loads(st_wb.read_text(encoding="utf-8"))
        assert st_wb_obj["preserved_for_publish_recovery"] is True
        assert st_wb_obj["max_wall_bound_by_budget"] is False
        assert st_wb_obj["will_publish"] is True
        pd_wb.write_text("1", encoding="utf-8")
        p_wb.wait(timeout=8.0)
        assert p_wb.returncode == 0
        assert u_wb.is_file()
    finally:
        if p_wb.poll() is None:
            p_wb.kill()
            p_wb.wait(timeout=5)

    # 4. Attach without local session record uses remote status JSON will_publish=True so a completed published
    #    run does NOT unnecessarily upgrade to pulling 60GB of already-published weights!
    norec_pub_sess, norec_pub_hw = _good_a100_session_and_hw("sess-norec-pub")
    fake_norec_pub = _DetachFakeRunner(
        session_info=norec_pub_sess,
        hw=norec_pub_hw,
        remote_rc=0,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "will_publish": True,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/norec-pub",
        },
    )
    assert colab.colab_attach(
        session_name="sess-norec-pub", poll_seconds=0.0, repo_root=tmp_path, runner=fake_norec_pub
    ) == 0
    pull_np_calls = [c for c in fake_norec_pub.calls if c[0] == "pull_run_dir"]
    assert pull_np_calls and pull_np_calls[-1][3] is False

    # 5. Completion-time --cu-budget overage on a normally finished (rc=0) non-publish run with
    #    --no-pull-artifacts MUST NOT destroy unrecovered weights (must neither touch pull_done nor stop VM)!
    keep_ov_dir = tmp_path / "runs/m/keep-ov"
    keep_ov_dir.mkdir(parents=True)
    (keep_ov_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-keep-ov",
                "model": "org/m",
                "run_dir": "runs/m/keep-ov",
                "detached": True,
                "self_unassign": False,
                "keep_session": True,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": None,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    kov_sess, kov_hw = _good_a100_session_and_hw("sess-keep-ov")
    r_kov = _PreservedOverrideRunner(
        session_info=kov_sess,
        hw=kov_hw,
        remote_rc=0,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "remote_run_dir": "/content/ablator/runs/m/keep-ov",
        },
    )
    assert colab.colab_attach(
        session_name="sess-keep-ov",
        cu_budget=50.0,
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kov,
    ) == 124
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_kov.calls)
    assert not any(c[0] == "stop_session" for c in r_kov.calls)

    # 6. _is_remote_job_finished treats state="finalizing" as NOT yet finished even when preserved_for_publish_recovery=True,
    #    AND kernel runner retains a pull_done written during Drive backup instead of deleting it after backup!
    assert colab._is_remote_job_finished(
        fake_norec_pub,
        "sess-norec-pub",
        {"state": "finalizing", "preserved_for_publish_recovery": True},
    ) is False

    u_drv_pd = tmp_path / "unassigned_drv_pd.flag"
    _install_fake_colab_pkgs(fake_pkg, u_drv_pd)
    pd_drv_ack = tmp_path / "pd_drv_ack"
    driver_fail_drv = tmp_path / "driver_fail_drv.sh"
    driver_fail_drv.write_text("#!/usr/bin/env bash\nexit 2\n", encoding="utf-8")
    driver_fail_drv.chmod(0o700)
    # Simulate a client writing pull_done WHILE Drive backup is executing after the driver already exited!
    script_drv_ack = (
        colab.build_remote_kernel_runner_script(
            remote_run_dir=str(remote_run_dir),
            session_name="sess-drv-ack",
            driver_script_path=str(driver_fail_drv),
            log_file=str(tmp_path / "job_drv_ack.log"),
            rc_file=str(tmp_path / "rc_drv_ack"),
            pid_file=str(tmp_path / "pid_drv_ack"),
            pid_meta_file=str(tmp_path / "pid_meta_drv_ack.json"),
            env_file=str(tmp_path / "env_drv_ack"),
            status_file=str(tmp_path / "st_drv_ack.json"),
            pull_in_progress_file=str(tmp_path / "pip_drv_ack"),
            pull_in_progress_dir=str(tmp_path / "pip_drv_ack.d"),
            pull_done_file=str(pd_drv_ack),
            budget_stop_file=str(tmp_path / "bs_drv_ack"),
            self_unassign=True,
            self_unassign_grace_seconds=0,
            pull_in_progress_max_seconds=0,
            recovery_hold_seconds=30.0,
            drive_backup_dir=str(tmp_path / "drv_ack_backup"),
            will_publish=True,
            cu_budget_enforced=False,
        ).replace(
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
            f"Path({str(pd_drv_ack)!r}).write_text('1', encoding='utf-8'); "
            "_backup_lightweight_artifacts(src_dir, target, excludes, log_file)",
        )
    )
    runner_drv_ack = tmp_path / "runner_drv_ack.py"
    runner_drv_ack.write_text(script_drv_ack, encoding="utf-8")
    t_ack0 = time.monotonic()
    p_ack = subprocess.run([sys.executable, str(runner_drv_ack)], capture_output=True, text=True, env=env, timeout=10, check=False)
    assert p_ack.returncode == 0, p_ack.stderr
    assert time.monotonic() - t_ack0 < 6.0, "Runner lost pull_done acknowledgment written during Drive backup!"
    assert u_drv_pd.is_file()


def test_round11_finalization_budget_overage_and_attach_no_self_unassign_stop_on_exit(tmp_path, monkeypatch, capsys):
    # 1. Budget overage detected DURING monitor_remote_job Drive finalization after driver exited 0
    #    MUST NOT touch REMOTE_BUDGET_STOP_FILE, MUST NOT send SIGTERM, MUST preserve exit_code=0,
    #    and in colab_attach with pull_artifacts=False MUST preserve unrecovered weights (no pull_done, no stop)!
    fin_status = {
        "execution_mode": "kernel",
        "state": "finalizing",
        "exit_code": 0,
        "reason": "completed",
        "will_publish": False,
        "remote_run_dir": "/content/ablator/runs/m/fin-ov",
    }

    class _FinalizingOverBudgetRunner(_DetachFakeRunner):
        def __init__(self, *, finish_after_polls: int | None = 2, **kw):
            super().__init__(**kw)
            self.finish_after_polls = finish_after_polls
            self.finalizing_polls = 0
            self.budget_stop_cmds: list[str] = []

        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            # Driver exited (alive=0), RC file not written yet because Drive backup is finalizing.
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if colab.REMOTE_BUDGET_STOP_FILE in remote_cmd or (stdin_text and "SIGTERM" in stdin_text):
                self.budget_stop_cmds.append(remote_cmd)
            if "__ST__:" in remote_cmd:
                self.finalizing_polls += 1
                if self.finish_after_polls is not None and self.finalizing_polls > self.finish_after_polls:
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")
                return subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=f"__ST__:{json.dumps(fin_status)}\n",
                    stderr="",
                )
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_HAS_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    fin_sess, fin_hw = _good_a100_session_and_hw("sess-fin-ov")
    r_fin_mon = _FinalizingOverBudgetRunner(session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status)
    rc_fm, exc_fm = colab.monitor_remote_job(
        r_fin_mon,
        "sess-fin-ov",
        local_log_path=tmp_path / "fin_mon.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    )
    assert (rc_fm, exc_fm) == (0, True), "Finalization budget overage must preserve real exit_code=0"
    assert r_fin_mon.finalizing_polls == 3, "Must wait for Drive finalization to write __RC__ before returning"
    assert not r_fin_mon.budget_stop_cmds, "Finalization budget overage must not write budget_stop or send SIGTERM"

    # Also verify hung finalization reaching finalize_timeout_seconds returns (0, True) cleanly without killing.
    r_fin_hung = _FinalizingOverBudgetRunner(
        finish_after_polls=None, session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status
    )
    assert colab.monitor_remote_job(
        r_fin_hung,
        "sess-fin-ov",
        local_log_path=tmp_path / "fin_hung.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        finalize_timeout_seconds=0.0,
        stream_to_stdout=False,
    ) == (0, True)
    assert not r_fin_hung.budget_stop_cmds

    fin_dir = tmp_path / "runs/m/fin-ov"
    fin_dir.mkdir(parents=True)
    (fin_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-fin-ov",
                "model": "org/m",
                "run_dir": "runs/m/fin-ov",
                "detached": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    r_fin_att = _FinalizingOverBudgetRunner(session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status)
    assert colab.colab_attach(
        session_name="sess-fin-ov",
        cu_budget=50.0,
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_fin_att,
    ) == 124
    assert not r_fin_att.budget_stop_cmds
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_fin_att.calls)
    assert not any(c[0] == "stop_session" for c in r_fin_att.calls)
    rec_fin = json.loads((fin_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_fin["remote_exit_code"] == 0
    assert rec_fin["cu_budget_exceeded"] is True
    assert rec_fin["session_preserved_for_pull_recovery"] is True

    # 1b. Even if monitor_remote_job returns (124, True) before reading __ST__ (e.g. first finalization SSH poll failed),
    #     colab_attach reconciles exit_code=0 from remote status JSON and protects unrecovered weights!
    r_fin_rec = _FinalizingOverBudgetRunner(session_info=fin_sess, hw=fin_hw, remote_status_json=fin_status)
    with monkeypatch.context() as mp:
        mp.setattr(colab, "monitor_remote_job", lambda *a, **kw: (124, True))
        assert colab.colab_attach(
            session_name="sess-fin-ov",
            cu_budget=50.0,
            pull_artifacts=False,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_fin_rec,
        ) == 124
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_fin_rec.calls)
    assert not any(c[0] == "stop_session" for c in r_fin_rec.calls)
    rec_fin_rec = json.loads((fin_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_fin_rec["remote_exit_code"] == 0

    # 2. colab_attach on a --no-self-unassign session MUST NOT stop the VM unless --stop-on-exit is explicitly passed
    #    (both for normal completion and for preserved_for_publish_recovery after pulling weights)!
    ns_dir = tmp_path / "runs/m/ns-attach"
    ns_dir.mkdir(parents=True)
    (ns_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-ns-att",
                "model": "org/m",
                "run_dir": "runs/m/ns-attach",
                "detached": True,
                "self_unassign": False,
                "keep_session": False,
                "will_publish": False,
                "pull_artifacts": True,
            }
        ),
        encoding="utf-8",
    )
    ns_sess, ns_hw = _good_a100_session_and_hw("sess-ns-att")
    capsys.readouterr()
    r_ns_nostop = _DetachFakeRunner(session_info=ns_sess, hw=ns_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-ns-att",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ns_nostop,
    ) == 0
    assert not any(c[0] == "stop_session" for c in r_ns_nostop.calls), (
        "--no-self-unassign session must remain running when attach is invoked without --stop-on-exit"
    )
    ns_err = capsys.readouterr().err
    assert "--no-self-unassign" in ns_err and "--stop-on-exit" in ns_err

    # Preserved publish failure on a --no-self-unassign session also respects stop_on_exit=False.
    r_ns_pubfail = _DetachFakeRunner(
        session_info=ns_sess,
        hw=ns_hw,
        remote_rc=1,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "exit_code": 1,
            "reason": "driver_failed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/ns-attach",
        },
    )
    assert colab.colab_attach(
        session_name="sess-ns-att",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ns_pubfail,
    ) == 1
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_ns_pubfail.calls)
    assert not any(c[0] == "stop_session" for c in r_ns_pubfail.calls)

    # With explicit --stop-on-exit, attach DOES stop the --no-self-unassign session after pulling artifacts.
    r_ns_stop = _DetachFakeRunner(session_info=ns_sess, hw=ns_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-ns-att",
        stop_on_exit=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ns_stop,
    ) == 0
    assert ("stop_session", "sess-ns-att") in r_ns_stop.calls


def test_round12_drive_finalizing_pull_fail_and_three_state_artifact_probe(tmp_path, monkeypatch, capsys):
    # 1. If local pull fails while remote status is still `state="finalizing"` (Drive backup/flush in progress),
    #    even when publish succeeded (`has_unpublished_weights=False`) and budget was exceeded, attach MUST NOT
    #    stop the VM mid-flush so logs/reports can still complete their Drive backup!
    fin_pub_dir = tmp_path / "runs/m/fin-pub"
    fin_pub_dir.mkdir(parents=True)
    (fin_pub_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-fin-pub",
                "model": "org/m",
                "run_dir": "runs/m/fin-pub",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    fp_sess, fp_hw = _good_a100_session_and_hw("sess-fin-pub")
    r_fp = _DetachFakeRunner(
        session_info=fp_sess,
        hw=fp_hw,
        remote_rc=0,
        fail_pull=True,
        remote_status_json={
            "execution_mode": "kernel",
            "state": "finalizing",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/fin-pub",
        },
    )
    capsys.readouterr()
    with monkeypatch.context() as mp:
        mp.setattr(colab, "monitor_remote_job", lambda *a, **kw: (0, True))
        assert colab.colab_attach(
            session_name="sess-fin-pub",
            cu_budget=50.0,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_fp,
        ) == 1
    assert not any(c[0] == "stop_session" for c in r_fp.calls), "Must not stop VM mid-Drive-flush when pull failed"
    assert "Drive backup is still finalizing" in capsys.readouterr().err

    # 2. _probe_remote_exported_artifacts is 3-state (True / False / None):
    #    SSH failure during artifact probe fails CLOSED (`None`), protecting weights on failed publish!
    probe_dir = tmp_path / "runs/m/probe-fail"
    probe_dir.mkdir(parents=True)
    (probe_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-probe-fail",
                "model": "org/m",
                "run_dir": "runs/m/probe-fail",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    pf_sess, pf_hw = _good_a100_session_and_hw("sess-probe-fail")

    class _ProbeErrorRunner(_DetachFakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_HAS_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh glitch")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_pe = _ProbeErrorRunner(
        session_info=pf_sess,
        hw=pf_hw,
        remote_rc=1,
        remote_status_json={
            "state": "finished",
            "exit_code": 1,
            "reason": "driver_failed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/probe-fail",
        },
    )
    assert colab._probe_remote_exported_artifacts(r_pe, "sess-probe-fail", "/content/ablator/runs/m/probe-fail") is None
    assert colab.colab_attach(
        session_name="sess-probe-fail",
        pull_artifacts=False,
        stop_on_exit=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pe,
    ) == 1
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pe.calls)
    assert not any(c[0] == "stop_session" for c in r_pe.calls)

    # 3. When SSH explicitly confirms `__ABLATOR_NO_ARTIFACTS__` on `--keep-session --no-publish` (non-export run),
    #    attach does NOT emit misleading "unpublished weights remain" warning and touches pull_done cleanly!
    noart_dir = tmp_path / "runs/m/noart"
    noart_dir.mkdir(parents=True)
    (noart_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-noart",
                "model": "org/m",
                "run_dir": "runs/m/noart",
                "detached": True,
                "self_unassign": False,
                "keep_session": True,
                "will_publish": False,
                "pull_artifacts": False,
            }
        ),
        encoding="utf-8",
    )
    na_sess, na_hw = _good_a100_session_and_hw("sess-noart")

    class _NoArtifactsRunner(_DetachFakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_NO_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    capsys.readouterr()
    r_na = _NoArtifactsRunner(
        session_info=na_sess,
        hw=na_hw,
        remote_rc=0,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "remote_run_dir": "/content/ablator/runs/m/noart",
        },
    )
    assert colab._probe_remote_exported_artifacts(r_na, "sess-noart", "/content/ablator/runs/m/noart") is False
    assert colab.colab_attach(
        session_name="sess-noart",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_na,
    ) == 0
    na_err = capsys.readouterr().err
    assert "unpublished weights remain" not in na_err
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_na.calls)
    assert not any(c[0] == "stop_session" for c in r_na.calls)


def test_round13_pull_unpublished_recovery_remote_self_unassign_finalize_unassign_and_detach_scrub(
    tmp_path, monkeypatch, capsys
):
    # 1. colab_pull WITHOUT a local session record on a completed `--detach --no-publish --no-self-unassign` run
    #    MUST automatically include unpublished exported weights AND fall back to remote status `self_unassign=False`
    #    to touch REMOTE_PULL_DONE_FILE and release the kernel recovery hold!
    rp_sess, rp_hw = _good_a100_session_and_hw("sess-r13-norec")
    r_rp = _DetachFakeRunner(
        session_info=rp_sess,
        hw=rp_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/r13-norec",
        },
    )
    assert colab.colab_pull(session_name="sess-r13-norec", repo_root=tmp_path, runner=r_rp) == 0
    pull_calls = [c for c in r_rp.calls if c[0] == "pull_run_dir"]
    assert pull_calls and pull_calls[-1][3] is True, "Default recovery pull must include unpublished weights"
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_rp.calls), (
        "Must touch pull_done using remote status self_unassign=False when local record is absent"
    )

    # 1b. Explicitly passing --no-pull-artifacts (pull_artifacts=False) on that completed --no-publish session
    #     MUST NOT touch pull_done AND MUST emit an explicit warning that unpublished weights remain on the VM!
    capsys.readouterr()
    r_rp_excl = _DetachFakeRunner(
        session_info=rp_sess,
        hw=rp_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/r13-norec",
        },
    )
    assert colab.colab_pull(
        session_name="sess-r13-norec", pull_artifacts=False, repo_root=tmp_path, runner=r_rp_excl
    ) == 0
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_rp_excl.calls)
    assert "pull excluded exported weights" in capsys.readouterr().err

    # 2. If the VM self-unassigns during monitor_remote_job finalization AFTER finalizing_exit_code (e.g. 124)
    #    is already known from __ST__:, monitor_remote_job returns (124, True) instead of raising RuntimeError!
    class _SelfUnassignedDuringFinalizationRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.recheck_calls = 0

        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def sessions(self):
            return []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ST__:" in remote_cmd:
                self.recheck_calls += 1
                if self.recheck_calls == 1:
                    st = {
                        "execution_mode": "kernel",
                        "state": "finalizing",
                        "exit_code": 124,
                        "reason": "max_wall_seconds_exceeded",
                        "max_wall_bound_by_budget": True,
                    }
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
                return subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="connection refused")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_fin_gone = _SelfUnassignedDuringFinalizationRunner(session_info=rp_sess, hw=rp_hw)
    assert colab.monitor_remote_job(
        r_fin_gone,
        "sess-r13-norec",
        local_log_path=tmp_path / "fin_gone.log",
        poll_seconds=0.0,
        usage_poll_seconds=0.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    ) == (124, True)

    # 3. Detached launch failing AFTER uploading REMOTE_ENV_FILE (e.g. launch_kernel_runner fails) MUST run
    #    verified credential scrub BEFORE calling stop_session!
    monkeypatch.setenv("HF_TOKEN", "hf_r13_detach_secret")
    ds_sess, ds_hw = _good_a100_session_and_hw("sess-det-scrub")
    r_det_fail = _DetachFakeRunner(
        session_info=ds_sess,
        hw=ds_hw,
        fail_kernel_launch=True,
        active_before_alloc=False,
    )
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/det-fail-scrub",
        session_name="sess-det-scrub",
        detach=True,
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_det_fail,
    ) == 1
    scrub_idx = next(
        i for i, c in enumerate(r_det_fail.calls) if c[0] == "ssh_run" and "rm -f" in c[2] and colab.REMOTE_ENV_FILE in c[2]
    )
    stop_idx = next(i for i, c in enumerate(r_det_fail.calls) if c == ("stop_session", "sess-det-scrub"))
    assert scrub_idx < stop_idx, "Credential scrub MUST run BEFORE stop_session on failed detached launch"
    rec_df = json.loads((tmp_path / "runs/test/det-fail-scrub/colab_session.json").read_text(encoding="utf-8"))
    assert rec_df["env_scrub_verified"] is True


def test_round14_tail_probe_non_ablator_guard_normal_poll_unassign_and_missing_rc_terminal_status(
    tmp_path, monkeypatch
):
    import sys
    from datetime import datetime, timedelta, timezone

    # 1. _probe_remote_job_state reads only a bounded tail via seek (NOT read_bytes()) and reports exact log_bytes!
    big_log = tmp_path / "big_job.log"
    lines_data = [f"line-{i:06d} " + ("x" * 120) for i in range(4000)]
    big_log.write_text("\n".join(lines_data) + "\n", encoding="utf-8")
    expected_size = big_log.stat().st_size

    captured_probe_scripts: list[str] = []

    class _LocalProbeExecRunner:
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            assert stdin_text is not None
            captured_probe_scripts.append(stdin_text)
            script = stdin_text.replace(repr(colab.REMOTE_LOG_FILE), repr(str(big_log)))
            script = script.replace(repr(colab.REMOTE_PID_FILE), repr(str(tmp_path / "no_pid")))
            script = script.replace(repr(colab.REMOTE_RC_FILE), repr(str(tmp_path / "no_rc")))
            script = script.replace(repr(colab.REMOTE_STATUS_FILE), repr(str(tmp_path / "no_st")))
            return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    probe_out = colab._probe_remote_job_state(_LocalProbeExecRunner(), "sess-tail", log_tail_lines=5)
    assert probe_out["log_bytes"] == expected_size
    assert probe_out["log_tail"].splitlines() == lines_data[-5:]
    assert captured_probe_scripts and "read_bytes()" not in captured_probe_scripts[0] and ".seek(" in captured_probe_scripts[0]

    # 2. _resolve_target_session MUST NOT auto-target an unrelated non-ablator session when --session is omitted!
    nb_sess, nb_hw = _good_a100_session_and_hw("my-personal-notebook")
    r_nb = _DetachFakeRunner(session_info=nb_sess, hw=nb_hw)
    with pytest.raises(RuntimeError, match="does not appear to be an ablator session"):
        colab.colab_stop(repo_root=tmp_path, runner=r_nb)
    assert not any(c[0] == "stop_session" for c in r_nb.calls)

    # An `ablator-*` session IS auto-targeted cleanly when it is the single active session.
    ab_sess, ab_hw = _good_a100_session_and_hw("ablator-a100-12281200-abcd1234")
    r_ab = _DetachFakeRunner(session_info=ab_sess, hw=ab_hw)
    assert colab.colab_stop(repo_root=tmp_path, runner=r_ab) == 0
    assert ("stop_session", "ablator-a100-12281200-abcd1234") in r_ab.calls

    # 3. Normal poll loop VM disappearance under CU budget overage returns (124, True), AND colab_attach
    #    infers budget-wall cutoff (exit code 124) when VM self-unassigns between polls after max_wall_bound_by_budget!
    class _DisappearedOverBudgetRunner(_DetachFakeRunner):
        def usage(self):
            return colab.ColabUsage(balance_cu=900.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def sessions(self):
            return []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"connection refused")

    assert colab.monitor_remote_job(
        _DisappearedOverBudgetRunner(session_info=ab_sess, hw=ab_hw),
        "sess-gone-bud",
        local_log_path=tmp_path / "gone_bud.log",
        poll_seconds=0.0,
        usage_poll_seconds=300.0,
        start_balance_cu=1000.0,
        cu_budget=50.0,
        stream_to_stdout=False,
    ) == (124, True)

    wall_dir = tmp_path / "runs/m/wall-gone"
    wall_dir.mkdir(parents=True)
    started_past = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    (wall_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-wall-gone",
                "model": "org/m",
                "run_dir": "runs/m/wall-gone",
                "detached": True,
                "self_unassign": True,
                "started_at": started_past,
                "max_wall_seconds": 3600.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    wg_sess, wg_hw = _good_a100_session_and_hw("sess-wall-gone")

    class _DisappearedAfterWallRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.sess_calls = 0

        def usage(self):
            # Spent 94 CU (< 100 CU due to 5% safety margin on max_wall_bound_by_budget).
            return colab.ColabUsage(balance_cu=906.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def sessions(self):
            self.sess_calls += 1
            # Active on initial _resolve_target_session, then gone when monitor polls!
            return [self.session_info] if self.sess_calls == 1 else []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"connection refused")

    r_wg = _DisappearedAfterWallRunner(session_info=wg_sess, hw=wg_hw)
    assert colab.colab_attach(
        session_name="sess-wall-gone",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_wg,
    ) == 124
    rec_wg = json.loads((wall_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_wg["remote_exit_code"] == 124
    assert rec_wg["cu_budget_exceeded"] is True
    assert rec_wg["session_lost_on_server"] is True
    assert "finished_at" in rec_wg

    # 4. Terminal kernel status JSON (state="preserved_for_publish_recovery", exit_code=2) when REMOTE_RC_FILE
    #    failed to write (e.g. ENOSPC) MUST return (2, False) promptly instead of hanging or raising RuntimeError!
    fresh_ts = datetime.now(timezone.utc).isoformat()

    class _MissingRcTerminalStatusRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.st_polls = 0
            self.recheck_cmds: list[str] = []

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ST__:" in remote_cmd:
                self.recheck_cmds.append(remote_cmd)
                self.st_polls += 1
                st = {
                    "execution_mode": "kernel",
                    "state": "preserved_for_publish_recovery",
                    "exit_code": 2,
                    "reason": "driver_failed",
                    "updated_at": fresh_ts,
                }
                return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    r_norc = _MissingRcTerminalStatusRunner(session_info=ab_sess, hw=ab_hw)
    assert colab.monitor_remote_job(
        r_norc,
        "ablator-a100-12281200-abcd1234",
        local_log_path=tmp_path / "norc.log",
        poll_seconds=0.0,
        stream_to_stdout=False,
    ) == (2, False)
    assert r_norc.st_polls == 2

    # 5. colab_pull creates per-pull marker BEFORE reading REMOTE_STATUS_FILE (no pre-marker status race)!
    r_ord = _DetachFakeRunner(
        session_info=ab_sess,
        hw=ab_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "will_publish": False,
            "self_unassign": False,
            "remote_run_dir": "/content/ablator/runs/m/ord",
        },
    )
    assert colab.colab_pull(session_name="ablator-a100-12281200-abcd1234", repo_root=tmp_path, runner=r_ord) == 0
    mk_idx = next(i for i, c in enumerate(r_ord.calls) if c[0] == "ssh_run" and f"touch {colab.REMOTE_PULL_IN_PROGRESS_DIR}/" in c[2])
    st_idx = next(i for i, c in enumerate(r_ord.calls) if c[0] == "ssh_run" and colab.REMOTE_STATUS_FILE in c[2])
    assert mk_idx < st_idx, "Per-pull marker MUST be created before reading REMOTE_STATUS_FILE"

    # 6. Budget-wall cutoff inference anchors to `detached_at` (when kernel runner started counting max_wall_seconds),
    #    NOT pre-allocation `started_at`: if `started_at` exceeds max_wall_seconds due to setup time while `detached_at`
    #    is well within budget, preemption MUST record rc=1 + error (NOT false 124 / cu_budget_exceeded)!
    preempt_dir = tmp_path / "runs/m/preempt-setup"
    preempt_dir.mkdir(parents=True)
    (preempt_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-preempt-setup",
                "model": "org/m",
                "run_dir": "runs/m/preempt-setup",
                "detached": True,
                "self_unassign": True,
                "started_at": (datetime.now(timezone.utc) - timedelta(minutes=65)).isoformat(),
                "detached_at": (datetime.now(timezone.utc) - timedelta(minutes=50)).isoformat(),
                "max_wall_seconds": 3600.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    ps_sess, ps_hw = _good_a100_session_and_hw("sess-preempt-setup")
    r_ps = _DisappearedAfterWallRunner(session_info=ps_sess, hw=ps_hw)
    assert colab.colab_attach(
        session_name="sess-preempt-setup",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ps,
    ) == 1
    rec_ps = json.loads((preempt_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_ps["remote_exit_code"] is None
    assert rec_ps["exit_code_unknown"] is True
    assert rec_ps["cu_budget_exceeded"] is False
    assert "no longer active" in rec_ps["error"]

    # Naive ISO timestamp (without tzinfo) in detached_at/started_at is normalized to UTC cleanly!
    naive_dir = tmp_path / "runs/m/wall-naive"
    naive_dir.mkdir(parents=True)
    naive_past = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(tzinfo=None).isoformat()
    (naive_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-wall-naive",
                "model": "org/m",
                "run_dir": "runs/m/wall-naive",
                "detached": True,
                "self_unassign": True,
                "detached_at": naive_past,
                "max_wall_seconds": 3600.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 0.0, "active_assignments": 0, "raw_output": ""},
                "usage_allocated": {"balance_cu": 999.0, "rate_cu_per_hour": 10.0, "active_assignments": 1, "raw_output": ""},
            }
        ),
        encoding="utf-8",
    )
    nv_sess, nv_hw = _good_a100_session_and_hw("sess-wall-naive")
    assert colab.colab_attach(
        session_name="sess-wall-naive",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=_DisappearedAfterWallRunner(session_info=nv_sess, hw=nv_hw),
    ) == 124
    rec_nv = json.loads((naive_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_nv["remote_exit_code"] == 124
    assert rec_nv["cu_budget_exceeded"] is True

    # And finalization recheck checks `-s` (non-empty RC) rather than `-f`, so empty RC falls through to __ST__!
    assert any(f"[ -s {colab.REMOTE_RC_FILE} ]" in cmd for cmd in r_norc.recheck_cmds)


def test_round17_preserved_attach_defers_stop_naive_hb_detach_keep_warning_and_stale_flags_cleared(
    tmp_path, monkeypatch, capsys
):
    from datetime import datetime, timezone

    # 1. On preserved_for_publish_recovery with self_unassign=True and stop_on_exit=False, attach touches
    #    pull_done and does NOT eagerly call stop_session (so concurrent recovery pulls are not killed mid-transfer),
    #    AND clears any stale session_lost_on_server / exit_code_unknown / error keys on completion!
    pr_dir = tmp_path / "runs/m/pr-coord"
    pr_dir.mkdir(parents=True)
    (pr_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-pr-coord",
                "model": "org/m",
                "run_dir": "runs/m/pr-coord",
                "detached": True,
                "self_unassign": True,
                "will_publish": True,
                "pull_artifacts": False,
                "session_lost_on_server": True,
                "exit_code_unknown": True,
                "error": "stale transient API glitch",
            }
        ),
        encoding="utf-8",
    )
    pr_sess, pr_hw = _good_a100_session_and_hw("sess-pr-coord")
    r_pr = _DetachFakeRunner(
        session_info=pr_sess,
        hw=pr_hw,
        remote_rc=2,
        remote_status_json={
            "state": "preserved_for_publish_recovery",
            "preserved_for_publish_recovery": True,
            "exit_code": 2,
            "reason": "driver_failed",
            "will_publish": True,
            "remote_run_dir": "/content/ablator/runs/m/pr-coord",
        },
    )
    assert colab.colab_attach(
        session_name="sess-pr-coord",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_pr,
    ) == 2
    assert any(c[0] == "pull_run_dir" and c[3] is True for c in r_pr.calls)
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pr.calls)
    assert not any(c[0] == "stop_session" for c in r_pr.calls), (
        "Must let kernel runner coordinate shutdown via pull_done + per-pull markers instead of eager stop_session"
    )
    rec_pr = json.loads((pr_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_pr["remote_exit_code"] == 2
    assert "session_lost_on_server" not in rec_pr
    assert "exit_code_unknown" not in rec_pr
    assert "error" not in rec_pr

    # 2. monitor_remote_job finalization handles naive ISO updated_at (no tzinfo) cleanly without TypeError!
    naive_now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    class _NaiveHeartbeatRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.n = 0

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout=b"__ABLATOR_META__:0:0:\n", stderr=b"")

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ST__:" in remote_cmd:
                self.n += 1
                if self.n == 1:
                    st = {"execution_mode": "kernel", "state": "running", "updated_at": naive_now}
                    return subprocess.CompletedProcess(args=[], returncode=0, stdout=f"__ST__:{json.dumps(st)}\n", stderr="")
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__RC__:0\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    assert colab.monitor_remote_job(
        _NaiveHeartbeatRunner(session_info=pr_sess, hw=pr_hw),
        "sess-pr-coord",
        local_log_path=tmp_path / "naive_hb.log",
        poll_seconds=0.0,
        stream_to_stdout=False,
    ) == (0, False)

    # 3. --detach --keep-session --hf-token-all-phases with failed launch_kernel_runner records
    #    kernel_launch_unconfirmed=True, token_possibly_resident=True, and emits CRITICAL SECURITY WARNING!
    monkeypatch.setenv("HF_TOKEN", "hf_r17_detach_keep_secret")
    dk_sess, dk_hw = _good_a100_session_and_hw("sess-det-keep-fail")
    r_dk = _DetachFakeRunner(
        session_info=dk_sess,
        hw=dk_hw,
        fail_kernel_launch=True,
        active_before_alloc=False,
    )
    capsys.readouterr()
    assert colab.run_colab_pipeline(
        model="org/m",
        run_dir="runs/test/det-keep-fail",
        session_name="sess-det-keep-fail",
        detach=True,
        keep_session=True,
        hf_token_all_phases=True,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_dk,
    ) == 1
    assert not any(c[0] == "stop_session" for c in r_dk.calls)
    rec_dk = json.loads((tmp_path / "runs/test/det-keep-fail/colab_session.json").read_text(encoding="utf-8"))
    assert rec_dk["kernel_launch_unconfirmed"] is True
    assert rec_dk["token_possibly_resident"] is True
    assert "CRITICAL SECURITY WARNING" in capsys.readouterr().err


def test_round18_probe_timeout_attach_budget_clears_stale_flags_finite_validation_and_attach_pull_budget(
    tmp_path, capsys
):
    from datetime import datetime, timedelta, timezone

    # 1. _probe_remote_job_state catches TimeoutExpired/exceptions cleanly so multi-session colab_status continues.
    s1, hw1 = _good_a100_session_and_hw("ablator-timeout-1")
    s2, _hw2 = _good_a100_session_and_hw("ablator-healthy-2")

    class _MultiStatusTimeoutRunner(_DetachFakeRunner):
        def sessions(self):
            return [s1, s2]

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if session_name == "ablator-timeout-1":
                raise subprocess.TimeoutExpired(cmd="colab ssh", timeout=45)
            return subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps({"alive": True, "pid": 42, "runner_alive": True, "exit_code": None, "log_bytes": 12}),
                stderr="",
            )

    r_ms = _MultiStatusTimeoutRunner(session_info=s1, hw=hw1)
    st_res = colab._probe_remote_job_state(r_ms, "ablator-timeout-1")
    assert "ssh_error" in st_res and "timed out" in st_res["ssh_error"]
    capsys.readouterr()
    assert colab.colab_status(repo_root=tmp_path, runner=r_ms) == 0
    out_ms = capsys.readouterr().out
    assert "ablator-timeout-1" in out_ms and "probe_error:" in out_ms
    assert "ablator-healthy-2" in out_ms and "alive=True pid=42" in out_ms

    # 2. colab_attach budget-wall disappearance clears stale exit_code_unknown and error from prior transient failure!
    bw_sess, bw_hw = _good_a100_session_and_hw("sess-r18-bw-clear")
    bw_dir = tmp_path / "runs/m/bw-clear"
    bw_dir.mkdir(parents=True)
    old_det = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()
    (bw_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r18-bw-clear",
                "run_dir": "runs/m/bw-clear",
                "detached": True,
                "detached_at": old_det,
                "max_wall_seconds": 1800.0,
                "max_wall_bound_by_budget": True,
                "cu_budget": 100.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
                "exit_code_unknown": True,
                "error": "prior transient disconnect",
            }
        ),
        encoding="utf-8",
    )

    class _DisappearBudgetClearRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.sess_calls = 0

        def sessions(self):
            self.sess_calls += 1
            return [self.session_info] if self.sess_calls == 1 else []

        def usage(self):
            # Below 100 CU so monitor_remote_job hits server disappearance -> attach infers budget-wall cutoff.
            return colab.ColabUsage(balance_cu=906.0, rate_cu_per_hour=10.0, active_assignments=0, raw_output="")

        def ssh_run_bytes(self, session_name, remote_cmd, *, force=False, timeout=None):
            return subprocess.CompletedProcess(args=[], returncode=255, stdout=b"", stderr=b"connection refused")

    r_bw = _DisappearBudgetClearRunner(session_info=bw_sess, hw=bw_hw)
    assert colab.colab_attach(
        session_name="sess-r18-bw-clear", poll_seconds=0.0, repo_root=tmp_path, runner=r_bw
    ) == 124
    rec_bw = json.loads((bw_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_bw["remote_exit_code"] == 124
    assert rec_bw["cu_budget_exceeded"] is True
    assert "exit_code_unknown" not in rec_bw
    assert "error" not in rec_bw

    # 3. Non-finite float validation across detach options, compute_effective_max_wall_seconds, and colab_attach.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            colab.compute_effective_max_wall_seconds(
                max_wall_hours=bad, cu_budget=None, rate_cu_per_hour=10.0, detach=True
            )
        with pytest.raises(ValueError, match="finite"):
            colab.compute_effective_max_wall_seconds(
                max_wall_hours=None, cu_budget=bad, rate_cu_per_hour=10.0, detach=True
            )
        with pytest.raises(ValueError, match="finite"):
            colab.run_colab_pipeline(
                model="org/m", detach=True, max_wall_hours=bad, discard_artifacts=True, dry_run=True, repo_root=tmp_path
            )
        with pytest.raises(ValueError, match="finite"):
            colab.run_colab_pipeline(
                model="org/m",
                detach=True,
                kernel_handshake_timeout=bad,
                discard_artifacts=True,
                dry_run=True,
                repo_root=tmp_path,
            )
        with pytest.raises(ValueError, match="finite"):
            colab.colab_attach(session_name="sess-r18-bw-clear", cu_budget=bad, repo_root=tmp_path, runner=r_bw)
        with pytest.raises(ValueError, match="finite"):
            colab.colab_attach(session_name="sess-r18-bw-clear", poll_seconds=bad, repo_root=tmp_path, runner=r_bw)

    # 4a. colab_attach under-budget pull aborted by ColabBudgetExceededError transitions ONCE to bounded
    #     recovery pull; if bounded recovery also aborts, stops immediately (no retries), stops VM, returns 124.
    #     Also preserves non-zero job_rc (e.g. 2) instead of masking it as 124!
    ap_sess, ap_hw = _good_a100_session_and_hw("sess-r18-attach-pull-abort")
    ap_dir = tmp_path / "runs/m/attach-pull-abort"
    ap_dir.mkdir(parents=True)
    (ap_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r18-attach-pull-abort",
                "run_dir": "runs/m/attach-pull-abort",
                "detached": True,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )

    class _AttachPullAbortRunner(_DetachFakeRunner):
        def __init__(self, *, fail_recovery: bool = True, **kw):
            super().__init__(**kw)
            self.pull_attempts = 0
            self.fail_recovery = fail_recovery

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.pull_attempts += 1
            assert kwargs.get("budget_check") is not None
            if self.pull_attempts == 1 or self.fail_recovery:
                raise colab.ColabBudgetExceededError("rsync download aborted: --cu-budget exceeded during transfer")

    r_apa = _AttachPullAbortRunner(session_info=ap_sess, hw=ap_hw, remote_rc=0, fail_recovery=True)
    assert colab.colab_attach(
        session_name="sess-r18-attach-pull-abort", poll_seconds=0.0, repo_root=tmp_path, runner=r_apa
    ) == 124
    assert r_apa.pull_attempts == 2, "Attach must transition ONCE to bounded recovery pull and stop on budget abort"
    assert ("stop_session", "sess-r18-attach-pull-abort") in r_apa.calls
    rec_apa = json.loads((ap_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_apa["cu_budget_exceeded"] is True
    assert rec_apa["bounded_weight_recovery_attempted"] is True
    assert rec_apa["unpublished_weights_lost_on_budget_stop"] is True

    r_apa_rc2 = _AttachPullAbortRunner(session_info=ap_sess, hw=ap_hw, remote_rc=2, fail_recovery=True)
    assert colab.colab_attach(
        session_name="sess-r18-attach-pull-abort", poll_seconds=0.0, repo_root=tmp_path, runner=r_apa_rc2
    ) == 2

    # 4b/4c. When --keep-session/--no-self-unassign holds the VM and --no-pull-artifacts excludes unpublished weights
    #        past --cu-budget, colab_attach logs CRITICAL warning about ongoing CU burn and sets
    #        session_preserved_for_pull_recovery=True + session_preserved_over_budget=True.
    #        When a subsequent attach pulls weights successfully past --cu-budget, it stops the VM, returns 124,
    #        and CLEARS stale session_preserved_for_pull_recovery and session_preserved_over_budget!
    as_sess, as_hw = _good_a100_session_and_hw("sess-r18-attach-slow-pull")
    as_dir = tmp_path / "runs/m/attach-slow-pull"
    as_dir.mkdir(parents=True)
    (as_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r18-attach-slow-pull",
                "run_dir": "runs/m/attach-slow-pull",
                "detached": True,
                "keep_session": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )

    class _AttachSlowPullBudgetRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pulled = False

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))
            self.pulled = True

        def usage(self):
            bal = 940.0 if self.pulled else 999.0
            return colab.ColabUsage(balance_cu=bal, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

    r_asp_nopull = _AttachSlowPullBudgetRunner(session_info=as_sess, hw=as_hw, remote_rc=0)
    capsys.readouterr()
    assert colab.colab_attach(
        session_name="sess-r18-attach-slow-pull",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_asp_nopull,
    ) == 124
    assert ("stop_session", "sess-r18-attach-slow-pull") not in r_asp_nopull.calls
    err_nopull = capsys.readouterr().err
    assert "CRITICAL: --cu-budget was exceeded" in err_nopull
    assert "continuing to consume CU" in err_nopull
    rec_np = json.loads((as_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_np["cu_budget_exceeded"] is True
    assert rec_np["session_preserved_for_pull_recovery"] is True
    assert rec_np["session_preserved_over_budget"] is True

    # Subsequent attach that recovers weights clears BOTH stale preservation flags and stops the VM!
    r_asp = _AttachSlowPullBudgetRunner(session_info=as_sess, hw=as_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-r18-attach-slow-pull", poll_seconds=0.0, repo_root=tmp_path, runner=r_asp
    ) == 124
    assert ("stop_session", "sess-r18-attach-slow-pull") in r_asp.calls
    rec_asp = json.loads((as_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_asp["cu_budget_exceeded"] is True
    assert "pull_error" not in rec_asp
    assert "session_preserved_for_pull_recovery" not in rec_asp
    assert "session_preserved_over_budget" not in rec_asp

    # 4d. On a self_unassign=True non-preserved session, --no-pull-artifacts does NOT falsely claim VM is kept alive:
    #     - Under budget: warns accurately about grace-window self-unassign and omits session_preserved_for_pull_recovery.
    #     - Over budget: stops VM immediately and records unpublished_weights_lost_on_budget_stop=True.
    su_sess, su_hw = _good_a100_session_and_hw("sess-r20-su-nopull")
    su_dir = tmp_path / "runs/m/su-nopull"
    su_dir.mkdir(parents=True)
    (su_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r20-su-nopull",
                "run_dir": "runs/m/su-nopull",
                "detached": True,
                "self_unassign": True,
                "self_unassign_grace_seconds": 45,
                "will_publish": False,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )
    r_su_under = _DetachFakeRunner(session_info=su_sess, hw=su_hw, remote_rc=0)
    capsys.readouterr()
    assert colab.colab_attach(
        session_name="sess-r20-su-nopull",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_su_under,
    ) == 0
    err_su_u = capsys.readouterr().err
    assert "grace window (~45s)" in err_su_u
    assert "keeping VM alive" not in err_su_u
    rec_su_u = json.loads((su_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert "session_preserved_for_pull_recovery" not in rec_su_u

    r_su_over = _AttachSlowPullBudgetRunner(session_info=su_sess, hw=su_hw, remote_rc=0)
    capsys.readouterr()
    assert colab.colab_attach(
        session_name="sess-r20-su-nopull",
        pull_artifacts=False,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_su_over,
    ) == 124
    assert ("stop_session", "sess-r20-su-nopull") in r_su_over.calls
    rec_su_o = json.loads((su_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_su_o["unpublished_weights_lost_on_budget_stop"] is True
    assert "session_preserved_over_budget" not in rec_su_o

    # 4e. Over-budget attach pull failing with ordinary rsync RuntimeError (even with --keep-session!) MUST stop VM
    #     and record unpublished_weights_lost_on_budget_stop=True, matching foreground PR #1399!
    err_sess, err_hw = _good_a100_session_and_hw("sess-r20-overbud-rsync-fail")
    err_dir = tmp_path / "runs/m/overbud-rsync-fail"
    err_dir.mkdir(parents=True)
    (err_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r20-overbud-rsync-fail",
                "run_dir": "runs/m/overbud-rsync-fail",
                "detached": True,
                "keep_session": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "cu_budget": 50.0,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )

    class _OverBudgetOrdinaryPullFailRunner(_DetachFakeRunner):
        def usage(self):
            return colab.ColabUsage(balance_cu=940.0, rate_cu_per_hour=10.0, active_assignments=1, raw_output="")

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            raise RuntimeError("ordinary rsync network error")

    r_ob_err = _OverBudgetOrdinaryPullFailRunner(session_info=err_sess, hw=err_hw, remote_rc=0)
    assert colab.colab_attach(
        session_name="sess-r20-overbud-rsync-fail",
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_ob_err,
    ) == 124
    assert ("stop_session", "sess-r20-overbud-rsync-fail") in r_ob_err.calls
    rec_obe = json.loads((err_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_obe["cu_budget_exceeded"] is True
    assert rec_obe["unpublished_weights_lost_on_budget_stop"] is True
    assert "session_preserved_for_pull_recovery" not in rec_obe
    assert "session_preserved_over_budget" not in rec_obe

    # 5a. Long recovery pull refreshes its per-pull marker periodically via `touch -c <marker>`
    #     (atomically never recreating a cleared marker!) in BOTH colab_pull and colab_attach!
    import threading

    hb_sess, hb_hw = _good_a100_session_and_hw("sess-r21-marker-hb")
    hb_dir = tmp_path / "runs/m/marker-hb"
    hb_dir.mkdir(parents=True)
    (hb_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r21-marker-hb",
                "run_dir": "runs/m/marker-hb",
                "detached": True,
                "self_unassign": True,
                "pull_artifacts": True,
                "will_publish": False,
                "pull_in_progress_max_seconds": 60,
            }
        ),
        encoding="utf-8",
    )

    class _SlowMarkerHeartbeatRunner(_DetachFakeRunner):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.refresh_cmds: list[str] = []
            self._refreshed_twice = threading.Event()

        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if remote_cmd.startswith("touch -c ") and colab.REMOTE_PULL_IN_PROGRESS_DIR in remote_cmd:
                self.refresh_cmds.append(remote_cmd)
                if len(self.refresh_cmds) >= 2:
                    self._refreshed_twice.set()
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

        def pull_run_dir(
            self, remote_run_dir, local_run_dir, session_name, *, pull_artifacts=False, **kwargs
        ):
            self._refreshed_twice.wait(timeout=5.0)
            self.calls.append(("pull_run_dir", remote_run_dir, str(local_run_dir), pull_artifacts))

    orig_refresh = colab.DEFAULT_PULL_MARKER_REFRESH_SECONDS
    try:
        colab.DEFAULT_PULL_MARKER_REFRESH_SECONDS = 0.02
        r_hb_pull = _SlowMarkerHeartbeatRunner(session_info=hb_sess, hw=hb_hw, remote_rc=0)
        assert colab.colab_pull(
            session_name="sess-r21-marker-hb",
            pull_artifacts=True,
            repo_root=tmp_path,
            runner=r_hb_pull,
        ) == 0
        assert len(r_hb_pull.refresh_cmds) >= 2, (
            f"colab_pull must refresh per-pull marker periodically during long transfer; got {r_hb_pull.refresh_cmds}"
        )
        assert all(cmd.startswith("touch -c ") and "mkdir" not in cmd for cmd in r_hb_pull.refresh_cmds), (
            "Heartbeat refresh must use atomic `touch -c` so it can never recreate a deleted marker"
        )

        r_hb_att = _SlowMarkerHeartbeatRunner(session_info=hb_sess, hw=hb_hw, remote_rc=0)
        assert colab.colab_attach(
            session_name="sess-r21-marker-hb",
            pull_artifacts=True,
            poll_seconds=0.0,
            repo_root=tmp_path,
            runner=r_hb_att,
        ) == 0
        assert len(r_hb_att.refresh_cmds) >= 2, (
            f"colab_attach must refresh per-pull marker periodically during long transfer; got {r_hb_att.refresh_cmds}"
        )
    finally:
        colab.DEFAULT_PULL_MARKER_REFRESH_SECONDS = orig_refresh

    # 5b. --keep-session / --no-self-unassign session attached with --cu-budget whose Drive backup is still
    #     state="finalizing" when pull fails MUST stop the VM (not leak billing past --cu-budget)!
    fin_keep_sess, fin_keep_hw = _good_a100_session_and_hw("sess-r21-keep-fin-bud")
    fin_keep_dir = tmp_path / "runs/m/keep-fin-bud"
    fin_keep_dir.mkdir(parents=True)
    (fin_keep_dir / "colab_session.json").write_text(
        json.dumps(
            {
                "session_name": "sess-r21-keep-fin-bud",
                "run_dir": "runs/m/keep-fin-bud",
                "detached": True,
                "keep_session": True,
                "self_unassign": False,
                "will_publish": False,
                "pull_artifacts": True,
                "usage_before": {"balance_cu": 1000.0, "rate_cu_per_hour": 10.0},
            }
        ),
        encoding="utf-8",
    )
    r_kf = _OverBudgetOrdinaryPullFailRunner(
        session_info=fin_keep_sess,
        hw=fin_keep_hw,
        remote_rc=0,
        remote_status_json={
            "execution_mode": "kernel",
            "state": "finalizing",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "remote_run_dir": "/content/ablator/runs/m/keep-fin-bud",
        },
    )
    assert colab.colab_attach(
        session_name="sess-r21-keep-fin-bud",
        cu_budget=50.0,
        poll_seconds=0.0,
        repo_root=tmp_path,
        runner=r_kf,
    ) == 124
    assert ("stop_session", "sess-r21-keep-fin-bud") in r_kf.calls, (
        "Over-budget attach on --keep-session/--no-self-unassign must stop VM even if Drive is finalizing on pull fail"
    )
    rec_kf = json.loads((fin_keep_dir / "colab_session.json").read_text(encoding="utf-8"))
    assert rec_kf["cu_budget_exceeded"] is True
    assert rec_kf["unpublished_weights_lost_on_budget_stop"] is True
    assert "session_preserved_for_pull_recovery" not in rec_kf

    # 5c. Remote kernel runner publishes pull_in_progress_max_seconds in status JSON so clients without
    #     a local colab_session.json still compute a refresh interval well below a tight budget TTL!
    kr_script = colab.build_remote_kernel_runner_script(
        remote_run_dir="/content/ablator/runs/m/r",
        session_name="sess-r23-ttl",
        pull_in_progress_max_seconds=90,
    )
    assert '"pull_in_progress_max_seconds": int(CFG["pull_in_progress_max_seconds"])' in kr_script
    assert colab._compute_pull_marker_refresh_interval(None, {"pull_in_progress_max_seconds": 90}) == pytest.approx(30.0)
    assert colab._compute_pull_marker_refresh_interval(None, {"pull_in_progress_max_seconds": 60}) == pytest.approx(20.0)
    assert colab._compute_pull_marker_refresh_interval(
        {"pull_in_progress_max_seconds": 1800},
        {"pull_in_progress_max_seconds": 90},
    ) == pytest.approx(30.0)

    # 5d. Standalone colab_pull on a completed `--no-publish --no-self-unassign` run with NO exported weights
    #     (e.g. `--only report` / `--until eval`) MUST still touch REMOTE_PULL_DONE_FILE to release the remote
    #     kernel runner's recovery hold (and must fail closed when will_publish is omitted and weights exist).
    class _PullNoArtifactsRunner(_DetachFakeRunner):
        def ssh_run(self, session_name, remote_cmd, *, stdin_text=None, force=False, timeout=None):
            if "__ABLATOR_NO_ARTIFACTS__" in remote_cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="__ABLATOR_NO_ARTIFACTS__\n", stderr="")
            return super().ssh_run(session_name, remote_cmd, stdin_text=stdin_text, force=force, timeout=timeout)

    na_pull_sess, na_pull_hw = _good_a100_session_and_hw("sess-r24-pull-noart")
    capsys.readouterr()
    r_pna = _PullNoArtifactsRunner(
        session_info=na_pull_sess,
        hw=na_pull_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "reason": "completed",
            "will_publish": False,
            "self_unassign": False,
            "discard_artifacts": False,
            "remote_run_dir": "/content/ablator/runs/m/r24-noart",
        },
    )
    assert colab.colab_pull(session_name="sess-r24-pull-noart", repo_root=tmp_path, runner=r_pna) == 0
    assert any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_pna.calls), (
        "colab_pull must touch pull_done to release recovery hold when no exported weights exist"
    )
    assert "pull excluded exported weights" not in capsys.readouterr().err

    # Also verify fail-closed when will_publish is omitted from remote status and weights exist with pull_artifacts=False.
    unk_sess, unk_hw = _good_a100_session_and_hw("sess-r24-pull-unk")
    r_unk = _DetachFakeRunner(
        session_info=unk_sess,
        hw=unk_hw,
        remote_status_json={
            "state": "finished",
            "exit_code": 0,
            "self_unassign": False,
            "remote_run_dir": "/content/ablator/runs/m/r24-unk",
        },
    )
    assert colab.colab_pull(
        session_name="sess-r24-pull-unk", pull_artifacts=False, repo_root=tmp_path, runner=r_unk
    ) == 0
    assert not any(c[0] == "ssh_run" and colab.REMOTE_PULL_DONE_FILE in c[2] for c in r_unk.calls), (
        "colab_pull must fail closed and not touch pull_done when will_publish is unknown and weights exist"
    )
