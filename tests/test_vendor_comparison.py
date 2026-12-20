"""Tests for vendor/comparison_manifest.yaml, tool_venv builds, and cross-compare pin checks (issue #1049)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ablator import compare, vendor
from ablator.cli import build_parser, main

REPO = Path(__file__).resolve().parents[1]


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _source_repo(tmp_path: Path, name: str = "tool_src") -> tuple[Path, str, str]:
    src = tmp_path / name
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    _git(src, "config", "user.email", "t@example.invalid")
    _git(src, "config", "user.name", "t")
    _git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    (src / "pyproject.toml").write_text('[project]\nname = "dummy"\nversion = "0.1.0"\n', encoding="utf-8")
    (src / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _git(src, "add", "pyproject.toml", "uv.lock")
    _git(src, "commit", "-q", "-m", "one")
    first = _git(src, "rev-parse", "HEAD")
    (src / "pyproject.toml").write_text('[project]\nname = "dummy"\nversion = "0.2.0"\n', encoding="utf-8")
    _git(src, "commit", "-q", "-am", "two")
    return src, first, _git(src, "rev-parse", "HEAD")


def _write_comparison_manifest(vdir: Path, engines: dict) -> Path:
    vdir.mkdir(parents=True, exist_ok=True)
    path = vdir / vendor.COMPARISON_MANIFEST_NAME
    path.write_text(json.dumps({"engines": engines}), encoding="utf-8")
    return path


class _FakeToolVenvRunner:
    """Runs real git commands and fakes uv sync / pip / python probes inside the tool venv."""

    def __init__(self, *, py_version: str = "3.11", torch_before: dict | None = None,
                 torch_after: dict | None = None, cuda_version: str = "12.8"):
        self.calls: list[list[str]] = []
        self.envs: list[dict | None] = []
        self.py_version = py_version
        self.torch_before = torch_before or {"torch": "2.6.0+cpu", "torchvision": None, "torchaudio": None}
        self.torch_after = torch_after or {"torch": "2.6.0+cu128", "torchvision": None, "torchaudio": None}
        self.cuda_version = cuda_version
        self._reinstalled = False

    def __call__(self, argv: list[str], **kw) -> subprocess.CompletedProcess:
        if argv[0] == "git":
            reads = any(a in argv for a in ("rev-parse", "status"))
            if not reads:
                self.calls.append(list(argv))
                self.envs.append(kw.get("env"))
            return subprocess.run(argv, check=False, **kw)

        if argv[:2] == ["uv", "sync"]:
            self.calls.append(list(argv))
            self.envs.append(kw.get("env"))
            venv_dir = Path((kw.get("env") or {})["UV_PROJECT_ENVIRONMENT"])
            py_bin = venv_dir / "bin" / "python"
            py_bin.parent.mkdir(parents=True, exist_ok=True)
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[:3] == ["uv", "pip", "install"]:
            self.calls.append(list(argv))
            self.envs.append(kw.get("env"))
            self._reinstalled = True
            return subprocess.CompletedProcess(argv, 0, "", "")

        if argv[0].endswith("/.venv/bin/python") and len(argv) >= 3 and argv[1] == "-c":
            code = argv[2]
            if "sys.version_info" in code:
                return subprocess.CompletedProcess(argv, 0, f"{self.py_version}\n", "")
            if "torch.version.cuda" in code:
                val = self.cuda_version if self._reinstalled else ""
                return subprocess.CompletedProcess(argv, 0, f"{val}\n", "")
            if "importlib.metadata" in code:
                data = self.torch_after if self._reinstalled else self.torch_before
                return subprocess.CompletedProcess(argv, 0, json.dumps(data) + "\n", "")

        return subprocess.run(argv, check=False, **kw)


def test_repo_comparison_manifest_pins_expected_tools():
    manifest_path = REPO / "vendor" / vendor.COMPARISON_MANIFEST_NAME
    assert manifest_path.exists()
    engines = vendor.read_manifest(manifest_path)
    assert set(engines) == {"heretic", "abliterix", "obliteratus"}
    assert engines["heretic"].git == "https://github.com/p-e-w/heretic"
    assert engines["heretic"].commit == "cd315cbceb0232755a1e4402ac42a5ffb10398e1"
    assert engines["abliterix"].git == "https://github.com/wuwangzhang1216/abliterix"
    assert engines["abliterix"].commit == "cf30bae44c2e94bf8445c21c684709b2473155c9"
    assert engines["obliteratus"].git == "https://github.com/elder-plinius/OBLITERATUS"
    assert engines["obliteratus"].commit == "2e1d7ed03b33e572a2cedaa0847240927c034539"
    for engine in engines.values():
        assert engine.build == "tool_venv"


def test_gitignore_tracks_comparison_manifest_and_ignores_tool_clones():
    def is_ignored(rel: str) -> bool:
        res = subprocess.run(
            ["git", "check-ignore", "-q", rel], cwd=REPO, check=False, capture_output=True, text=True,
        )
        return res.returncode == 0

    assert not is_ignored("vendor/manifest.yaml")
    assert not is_ignored("vendor/comparison_manifest.yaml")
    assert is_ignored("vendor/heretic")
    assert is_ignored("vendor/abliterix")
    assert is_ignored("vendor/obliteratus")


@pytest.mark.parametrize("spec, message", [
    ({"git": "u", "commit": "a" * 40, "build": "tool_venv", "extras": "cuda"}, "extras must be a list"),
    ({"git": "u", "commit": "a" * 40, "build": "tool_venv", "extras": ["bad/name"]}, "extras must be a list"),
    ({"git": "u", "commit": "a" * 40, "extras": ["cuda"]}, "`extras` is only valid for a tool_venv"),
    ({"git": "u", "commit": "a" * 40, "torch_backend": "cu128"}, "`torch_backend` is only valid for a tool_venv"),
    ({"git": "u", "commit": "a" * 40, "build": "tool_venv", "torch_backend": "not-valid"}, "must be auto, cpu"),
    ({"git": "u", "commit": "a" * 40, "build": "tool_venv", "python": "py311"}, "a tool_venv build names Python"),
])
def test_tool_venv_manifest_validation_rejects_invalid_specs(tmp_path, spec, message):
    path = _write_comparison_manifest(tmp_path, {"tool": spec})
    with pytest.raises(ValueError, match=message):
        vendor.read_manifest(path)


def test_tool_venv_setup_fetches_syncs_reinstalls_torch_stamps_and_is_idempotent(tmp_path):
    src, first, _ = _source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    _write_comparison_manifest(vdir, {
        "heretic": {
            "git": src.as_uri(),
            "commit": first,
            "build": "tool_venv",
            "python": "3.11",
            "extras": ["opt", "cuda"],
            "torch_backend": "cu128",
        },
    })

    runner = _FakeToolVenvRunner()
    out = vendor.setup(
        vdir, run=runner, archs=None, echo=lambda s: None,
        manifest_name=vendor.COMPARISON_MANIFEST_NAME,
    )
    assert out == {"heretic": "built"}
    dest = vdir / "heretic"
    assert _git(dest, "rev-parse", "HEAD") == first
    assert (dest / ".venv" / "bin" / "python").exists()

    sync_call = next(c for c in runner.calls if c[:2] == ["uv", "sync"])
    assert "--frozen" in sync_call
    assert "--python" in sync_call and "3.11" in sync_call
    assert sync_call.count("--extra") == 2 and "opt" in sync_call and "cuda" in sync_call

    reinstall_call = next(c for c in runner.calls if c[:3] == ["uv", "pip", "install"])
    assert "--reinstall" in reinstall_call and "--no-deps" in reinstall_call
    assert "--torch-backend" in reinstall_call and "cu128" in reinstall_call
    assert "torch==2.6.0" in reinstall_call

    stamp = json.loads((dest / vendor.STAMP_NAME).read_text(encoding="utf-8"))
    assert stamp["pin"]["commit"] == first
    assert stamp["pin"]["python"] == "3.11"
    assert stamp["pin"]["extras"] == ["opt", "cuda"]
    assert stamp["pin"]["torch_backend"] == "cu128"
    assert stamp["python"] == str(dest / ".venv" / "bin" / "python")
    assert stamp["python_version"] == "3.11"
    assert stamp["extras"] == ["opt", "cuda"]
    assert stamp["torch"] == {"torch": "2.6.0+cu128", "torchvision": None, "torchaudio": None}
    assert stamp["cuda_version"] == "12.8"

    # check() succeeds and ignores .venv/* inside the checkout
    assert vendor.check(vdir, "heretic", run=runner, archs=None,
                        manifest_name=vendor.COMPARISON_MANIFEST_NAME) is None

    # Second run is a no-op
    runner2 = _FakeToolVenvRunner()
    out2 = vendor.setup(
        vdir, run=runner2, archs=None, echo=lambda s: None,
        manifest_name=vendor.COMPARISON_MANIFEST_NAME,
    )
    assert out2 == {"heretic": "up to date"}
    assert runner2.calls == []


def test_tool_venv_dry_run_prints_frozen_sync_and_writes_nothing(tmp_path):
    vdir = tmp_path / "vendor"
    _write_comparison_manifest(vdir, {
        "obliteratus": {
            "git": "https://example.invalid/OBLITERATUS",
            "commit": "a" * 40,
            "build": "tool_venv",
            "python": "3.11",
            "torch_backend": "auto",
        },
    })
    runner = _FakeToolVenvRunner()
    lines: list[str] = []
    out = vendor.setup(
        vdir, run=runner, archs=None, dry_run=True, echo=lines.append,
        manifest_name=vendor.COMPARISON_MANIFEST_NAME,
    )
    assert out == {"obliteratus": "would build"}
    assert runner.calls == []
    assert any("uv sync --frozen" in line for line in lines)
    assert any("would replace torch" in line for line in lines)
    assert sorted(p.name for p in vdir.iterdir()) == [vendor.COMPARISON_MANIFEST_NAME]


def test_cli_vendor_default_ignores_comparison_manifest_and_flag_reads_it(tmp_path, capsys):
    vdir = tmp_path / "vendor"
    vdir.mkdir()
    (vdir / vendor.MANIFEST_NAME).write_text(
        json.dumps({"engines": {"strata": {"git": "https://example.invalid/s", "commit": "1" * 40}}}),
        encoding="utf-8",
    )
    _write_comparison_manifest(vdir, {
        "heretic": {"git": "https://example.invalid/h", "commit": "2" * 40, "build": "tool_venv"},
    })

    assert main(["vendor", "--vendor-dir", str(vdir), "--dry-run"]) == 0
    out_default = capsys.readouterr().out
    assert "strata" in out_default
    assert "heretic" not in out_default

    assert main(["vendor", "--vendor-dir", str(vdir), "--comparison", "--dry-run"]) == 0
    out_cmp = capsys.readouterr().out
    assert "heretic" in out_cmp
    assert "strata" not in out_cmp


def test_cli_cross_compare_defaults_to_vendor_and_lists_all_tools():
    parser = build_parser()
    args = parser.parse_args(["cross-compare", "--model", "m"])
    assert args.clone_root == "vendor"

    sub_actions = next(a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict))
    cc_parser = sub_actions.choices["cross-compare"]
    tools_help = next(a.help for a in cc_parser._actions if "--tools" in a.option_strings)
    for name in ("ablator", "abliteration", "deccp", "erisforge", "heretic", "abliterix", "obliteratus"):
        assert name in tools_help


def test_tool_clone_resolves_both_obliteratus_and_OBLITERATUS(tmp_path):
    (tmp_path / "obliteratus").mkdir()
    assert compare.tool_clone("obliteratus", tmp_path) == tmp_path / "obliteratus"

    other = tmp_path / "other"
    (other / "OBLITERATUS").mkdir(parents=True)
    assert compare.tool_clone("obliteratus", other) == other / "OBLITERATUS"


def test_check_comparison_pin_matches_and_flags_mismatch(tmp_path):
    pinned = "cd315cbceb0232755a1e4402ac42a5ffb10398e1"
    other = "0" * 40
    mpath = _write_comparison_manifest(tmp_path, {
        "heretic": {"git": "https://github.com/p-e-w/heretic", "commit": pinned, "build": "tool_venv"},
    })

    ok = compare.check_comparison_pin("heretic", {"commit": pinned}, manifest_path=mpath)
    assert ok["pinned"] is True
    assert ok["matches"] is True
    assert ok["pinned_commit"] == pinned
    assert ok["actual_commit"] == pinned

    bad = compare.check_comparison_pin("heretic", {"commit": other}, manifest_path=mpath)
    assert bad["pinned"] is True
    assert bad["matches"] is False
    assert "mismatch" in bad["note"]

    unpinned = compare.check_comparison_pin("deccp", {"commit": other}, manifest_path=mpath)
    assert unpinned["pinned"] is False
    assert unpinned["matches"] is None


def test_cross_compare_records_manifest_pin_mismatch_in_record_and_report(tmp_path, monkeypatch):
    pinned = "cd315cbceb0232755a1e4402ac42a5ffb10398e1"
    other = "1" * 40
    vdir = tmp_path / "vendor"
    _write_comparison_manifest(vdir, {
        "heretic": {"git": "https://github.com/p-e-w/heretic", "commit": pinned, "build": "tool_venv"},
    })
    (vdir / "heretic").mkdir(parents=True)

    data_root = tmp_path / "data"
    for sub, rows in (
        ("harmful/pool_en.jsonl", ["h1", "h2", "h3", "h4"]),
        ("harmless/pool_en.jsonl", ["g1", "g2", "g3", "g4"]),
        ("harmful/heldout_en.jsonl", ["e1", "e2"]),
    ):
        p = data_root / sub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps({"prompt": r}) for r in rows) + "\n", encoding="utf-8")

    monkeypatch.setattr("ablator.tools.support_row", lambda tool, model, clone=None: {
        "declared_n": 1, "measured": 1, "supported": True, "architecture_key": "llama",
    })

    def fake_run(cmd, **kw):
        out_dir = Path(cmd[cmd.index("--out") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "adapter.json").write_text(json.dumps({
            "tool": "heretic",
            "status": "ok",
            "head_commit": {"commit": other, "named_by": "test"},
        }), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(compare.subprocess, "run", fake_run)

    def fake_cli(cmd):
        run_dir = Path(cmd[cmd.index("--run-dir") + 1])
        ev = run_dir / "eval"
        ev.mkdir(parents=True, exist_ok=True)
        (ev / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.0, "nonrefusal_nondegenerate_rate": 1.0,
            "degeneration": {"rate": 0.0, "n": 2, "count": 0},
        }), encoding="utf-8")
        (ev / "divergence.json").write_text(json.dumps({
            "first_token_kl": 0.01, "teacher_forced_divergence": 0.02,
        }), encoding="utf-8")
        return 0

    monkeypatch.setattr("ablator.cli.main", fake_cli)

    summary = compare.cross_compare(
        model="tiny-model",
        tools=["heretic"],
        clone_root=vdir,
        runs_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        data_root=data_root,
        tag="pincheck",
        n_contrast=2,
        max_new_tokens=8,
        device="cpu",
    )
    row = summary["rows"][0]
    assert row["manifest_pin"]["pinned"] is True
    assert row["manifest_pin"]["matches"] is False
    assert row["manifest_pin"]["pinned_commit"] == pinned
    assert row["manifest_pin"]["actual_commit"] == other
    assert row["record"]["tool"]["manifest_pin"]["matches"] is False

    md = (tmp_path / "reports" / "cross-pincheck.md").read_text(encoding="utf-8")
    assert "ran off comparison_manifest.yaml pin" in md
    assert pinned in md
