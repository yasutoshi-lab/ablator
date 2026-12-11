"""issue #617: a harness launched from PATH is read from that command, so one installed in an environment of its own
is recorded with its version and the absolute path launched. No harness is installed here: PATH and the command's
answer are stood in for."""

import subprocess

from ablator.evaluate import capability


def test_a_harness_in_its_own_environment_is_read_from_its_command(monkeypatch):
    monkeypatch.setattr(capability.shutil, "which", lambda name: f"/opt/tools/{name}/bin/{name}")
    monkeypatch.setattr(capability.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 0, stdout="evalscope 1.2.3\n", stderr=""))
    # The module is not importable from this process, the way `uv tool install` leaves it.
    monkeypatch.setattr(capability.importlib, "import_module",
                        lambda name: (_ for _ in ()).throw(ImportError(name)))
    read = capability.command_version("evalscope")
    assert read == {"version": "1.2.3", "command": "/opt/tools/evalscope/bin/evalscope",
                    "read_from": "`/opt/tools/evalscope/bin/evalscope --version`"}
    assert capability.harness_version("evalscope") == "1.2.3"


def test_a_command_off_path_is_not_installed_and_one_with_no_version_is_unknown(monkeypatch):
    monkeypatch.setattr(capability.shutil, "which", lambda name: None)
    assert capability.command_version("harbor")["version"] == "not-installed"
    monkeypatch.setattr(capability.shutil, "which", lambda name: "/usr/local/bin/harbor")
    monkeypatch.setattr(capability.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 2, stdout="", stderr="no such option"))
    read = capability.command_version("harbor")
    assert read["version"] == "unknown" and "exited 2" in read["read_from"]
    assert read["command"] == "/usr/local/bin/harbor"


def test_setup_names_the_capability_harnesses_when_asked():
    """`--with-capability` puts lm-eval in the venv and evalscope and harbor in uv tools of their own (issue #617).
    The dry run prints the commands without running them."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(["bash", str(root / "run.sh"), "--dry-run", "--setup-only", "--with-capability"],
                          cwd=str(root), capture_output=True, text=True, check=False)
    assert "would run: uv pip install --python .venv lm-eval" in proc.stdout
    assert "would run: uv tool install evalscope" in proc.stdout
    assert "would run: uv tool install harbor" in proc.stdout
    plain = subprocess.run(["bash", str(root / "run.sh"), "--dry-run", "--setup-only"], cwd=str(root),
                           capture_output=True, text=True, check=False)
    assert "uv tool install" not in plain.stdout
