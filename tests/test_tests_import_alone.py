"""A test file that reads another test's helpers as `tests.<module>` runs alone, from any directory (issue #739)."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_a_file_importing_tests_as_a_package_passes_when_run_alone(tmp_path):
    # run from a directory that is not the repo, in one process (no xdist), so nothing but the repo's own pytest
    # settings puts the repo root on the path
    target = REPO / "tests" / "test_hub_card.py"
    assert "from tests." in target.read_text(encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-n0", "-p", "no:cacheprovider",
                           "--rootdir", str(REPO), "-c", str(REPO / "pyproject.toml"), str(target)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


def test_an_installed_tests_package_does_not_shadow_this_one(tmp_path):
    # another distribution's regular `tests` package earlier on the path (a site-packages that ships one)
    other = tmp_path / "elsewhere" / "tests"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("", encoding="utf-8")
    target = REPO / "tests" / "test_hub_card.py"
    env = {**os.environ, "PYTHONPATH": str(other.parent)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-n0", "-p", "no:cacheprovider",
                           "--rootdir", str(REPO), "-c", str(REPO / "pyproject.toml"), str(target)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
