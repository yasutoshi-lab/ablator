"""A test file that reads another test's helpers as `tests.<module>` runs alone, from any directory (issue #739)."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_a_file_importing_tests_as_a_package_passes_when_run_alone(tmp_path):
    # run from a directory that is not the repo, in one process (no xdist), so nothing but the repo's own pytest
    # settings puts the repo root on the path
    target = REPO / "tests" / "test_restore.py"
    assert "from tests." in target.read_text(encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-n0", "-p", "no:cacheprovider",
                           "--rootdir", str(REPO), "-c", str(REPO / "pyproject.toml"), str(target)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
