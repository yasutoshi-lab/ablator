"""issue #617: a harness launched from PATH is read from that command, so one installed in an environment of its own
is recorded with its version and the absolute path launched. No harness is installed here: PATH and the command's
answer are stood in for."""

import subprocess
import sys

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
    """`--with-capability` puts lm-eval in the venv, from the checkout vendor/manifest.yaml pins with transformers
    (issue #817), and evalscope and harbor in uv tools of their own (issue #617). The dry run prints the commands
    without running them."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(["bash", str(root / "run.sh"), "--dry-run", "--setup-only", "--with-capability"],
                          cwd=str(root), capture_output=True, text=True, check=False)
    assert "would run: uv run --no-sync ablator vendor --only transformers,lm-evaluation-harness" in proc.stdout
    assert "would run: uv tool install 'evalscope[sandbox]'" in proc.stdout
    assert "would run: uv tool install harbor" in proc.stdout
    # the plugin reads the cap through lm-eval's own code (issue #817)
    assert "would run: uv pip install --python .venv -e plugin" in proc.stdout
    plain = subprocess.run(["bash", str(root / "run.sh"), "--dry-run", "--setup-only"], cwd=str(root),
                           capture_output=True, text=True, check=False)
    assert "uv tool install" not in plain.stdout


def _fake_uv(tmp_path, tool_bin):
    """A `uv` that installs nothing and names `tool_bin` as the tool directory, with both harnesses in it."""
    import os

    fake = tmp_path / "fakebin"
    fake.mkdir()
    tool_bin.mkdir(parents=True, exist_ok=True)
    for name in ("evalscope", "harbor"):
        (tool_bin / name).write_text("#!/bin/sh\necho 1.0.0\n")
        os.chmod(tool_bin / name, 0o755)
    # It answers what the environment check asks: a pip that takes --torch-backend, and a Python to find.
    (fake / "uv").write_text(
        "#!/bin/sh\n"
        f'if [ "$1 $2 $3" = "tool dir --bin" ]; then echo "{tool_bin}"; fi\n'
        'if [ "$1 $2 $3" = "pip install --help" ]; then echo "--torch-backend"; fi\n'
        f'if [ "$1 $2" = "python find" ]; then echo "{sys.executable}"; fi\n'
        "exit 0\n")
    os.chmod(fake / "uv", 0o755)
    return fake


def test_setup_puts_the_tool_directory_first_and_names_it(tmp_path):
    """The installed tools are found by name for the run, and a tool directory off the caller's PATH is named
    (review round 1)."""
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    fake = _fake_uv(tmp_path, tmp_path / "tools")
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
    proc = subprocess.run(["bash", str(root / "run.sh"), "--setup-only", "--with-capability"], cwd=str(root),
                          capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert f"note: {tmp_path / 'tools'} is not on PATH" in proc.stdout


def test_setup_stops_when_a_name_resolves_elsewhere(tmp_path):
    """An older copy earlier on PATH would be launched instead, so setup stops (review round 1)."""
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    fake = _fake_uv(tmp_path, tmp_path / "tools")
    # The tool directory names no harbor, so the name resolves to the older copy.
    (tmp_path / "tools" / "harbor").unlink()
    older = tmp_path / "older"
    older.mkdir()
    (older / "harbor").write_text("#!/bin/sh\necho 0.1\n")
    os.chmod(older / "harbor", 0o755)
    env = {**os.environ, "PATH": f"{fake}:{older}:{os.environ['PATH']}"}
    proc = subprocess.run(["bash", str(root / "run.sh"), "--setup-only", "--with-capability"], cwd=str(root),
                          capture_output=True, text=True, env=env, check=False)
    assert proc.returncode != 0 and "harbor resolves to" in proc.stderr
