"""Regression tests for headless matplotlib Agg import under Jupyter/Colab MPLBACKEND (issue #1456)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ablator import colab
from ablator.environment import import_matplotlib_pyplot
from tests.test_run_sh import MODEL, records_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_import_matplotlib_pyplot_ignores_jupyter_inline_mplbackend(tmp_path):
    """Fresh Python subprocess inheriting Colab's MPLBACKEND must still render plots via Agg."""
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed")
    out_norm = tmp_path / "norms.png"
    out_spec = tmp_path / "spectrum.png"
    out_cmp = tmp_path / "compare.png"
    out_bud = tmp_path / "budget.png"
    code = f"""
import os
from pathlib import Path
from ablator.environment import import_matplotlib_pyplot
from ablator.report import plot_layer_direction_norms
from ablator.extract.spectrum import plot_spectrum
from ablator.compare import plot_cross_tradeoff
from ablator.evaluate.budget_curve import plot_budget_curve

assert os.environ.get("MPLBACKEND") == "module://matplotlib_inline.backend_inline"
plt = import_matplotlib_pyplot()
assert plt is not None
import matplotlib
assert matplotlib.get_backend().lower() == "agg"

assert plot_layer_direction_norms([1.0, 2.5, 1.8], Path({str(out_norm)!r})) == Path({str(out_norm)!r})
assert plot_spectrum([{{"singular_values": [3.0, 1.5, 0.5]}}], Path({str(out_spec)!r}), layer=0) == Path({str(out_spec)!r})
assert plot_cross_tradeoff(
    [{{"tool": "ablator", "first_token_kl": 0.02, "residual_refusal_rate": 0.01}}],
    Path({str(out_cmp)!r}),
    model="org/m",
) == Path({str(out_cmp)!r})
assert plot_budget_curve(
    {{
        "objective": "refusal_rate",
        "refusal_target": 0.05,
        "points": [{{"cumulative_trials": 1, "has_feasible": True, "best_refusal_rate": 0.02, "best_score": 0.02}}],
    }},
    Path({str(out_bud)!r}),
) == Path({str(out_bud)!r})
"""
    src_path = str(PROJECT_ROOT / "src")
    prev_pypath = os.environ.get("PYTHONPATH", "")
    pypath = f"{src_path}{os.pathsep}{prev_pypath}" if prev_pypath else src_path
    env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline", PYTHONPATH=pypath)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    for path in (out_norm, out_spec, out_cmp, out_bud):
        assert path.is_file() and path.stat().st_size > 100


def test_import_matplotlib_pyplot_returns_none_when_matplotlib_missing(monkeypatch):
    # Preserve every matplotlib.* module loaded in this worker so ValueError recovery cleanup
    # inside the mocked test never leaves subsequent plotting tests in the same worker broken.
    saved_mpl = {k: v for k, v in sys.modules.items() if k == "matplotlib" or k.startswith("matplotlib.")}
    try:
        monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
        monkeypatch.setitem(sys.modules, "matplotlib", None)
        assert import_matplotlib_pyplot() is None
        assert os.environ.get("MPLBACKEND") == "module://matplotlib_inline.backend_inline"

        import builtins

        real_import = builtins.__import__

        # 1. ValueError on stale broken MPLBACKEND replaces it with Agg and retries cleanly.
        attempts_replace = 0

        def _broken_then_missing_import(name, *args, **kwargs):
            nonlocal attempts_replace
            if name == "matplotlib":
                attempts_replace += 1
                if attempts_replace == 1:
                    raise ValueError("Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value")
                raise ImportError("simulated missing matplotlib on retry")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _broken_then_missing_import)
        assert import_matplotlib_pyplot() is None
        assert attempts_replace == 2
        assert os.environ.get("MPLBACKEND") == "Agg"

        # 2. Concurrent MPLBACKEND change during a ValueError recovery must NOT be clobbered.
        monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
        attempts_race = 0

        def _racing_import(name, *args, **kwargs):
            nonlocal attempts_race
            if name == "matplotlib":
                attempts_race += 1
                if attempts_race == 1:
                    os.environ["MPLBACKEND"] = "pdf"
                    raise ValueError("Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value")
                raise ImportError("simulated missing matplotlib on retry")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _racing_import)
        assert import_matplotlib_pyplot() is None
        assert attempts_race == 2
        assert os.environ.get("MPLBACKEND") == "pdf"
    finally:
        for k in [m for m in sys.modules if m == "matplotlib" or m.startswith("matplotlib.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mpl)


def test_colab_scripts_and_run_sh_force_mplbackend_agg(tmp_path):
    # 1. Colab driver script explicitly exports MPLBACKEND=Agg.
    driver_src = colab.build_remote_driver_script(
        model="org/m",
        run_rel_dir="runs/m/r",
        run_sh_args=[],
    )
    assert "export MPLBACKEND=Agg" in driver_src

    # 2. Detached kernel runner overrides inherited Jupyter MPLBACKEND for the spawned driver.
    driver_file = tmp_path / "driver.sh"
    driver_file.write_text("#!/usr/bin/env bash\necho MPLBACKEND_SEEN=${MPLBACKEND:-unset}\n", encoding="utf-8")
    driver_file.chmod(0o755)
    runner_file = tmp_path / "kernel_runner.py"
    log_file = tmp_path / "job.log"
    rc_file = tmp_path / "job.rc"
    runner_file.write_text(
        colab.build_remote_kernel_runner_script(
            remote_run_dir=str(tmp_path / "run"),
            session_name="sess-mpl",
            driver_script_path=str(driver_file),
            log_file=str(log_file),
            rc_file=str(rc_file),
            pid_file=str(tmp_path / "job.pid"),
            pid_meta_file=str(tmp_path / "job.pid.json"),
            status_file=str(tmp_path / "status.json"),
            env_file=str(tmp_path / "env"),
            pull_in_progress_file=str(tmp_path / "pull_in_progress"),
            pull_in_progress_dir=str(tmp_path / "pull_in_progress.d"),
            pull_done_file=str(tmp_path / "pull_done"),
            self_unassign=False,
            will_publish=True,
            discard_artifacts=True,
        ),
        encoding="utf-8",
    )
    src_path = str(PROJECT_ROOT / "src")
    prev_pypath = os.environ.get("PYTHONPATH", "")
    pypath = f"{src_path}{os.pathsep}{prev_pypath}" if prev_pypath else src_path
    env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline", PYTHONPATH=pypath)
    proc_kr = subprocess.run(
        [sys.executable, str(runner_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc_kr.returncode == 0, proc_kr.stdout + proc_kr.stderr
    assert "MPLBACKEND_SEEN=Agg" in log_file.read_text(encoding="utf-8")

    # 3. run.sh forces MPLBACKEND=Agg for phases and for its summary matplotlib probe
    #    (isolated fake repo with .venv so test does not depend on checkout's own .venv).
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "src" / "ablator").mkdir(parents=True)
    (fake_repo / ".venv").mkdir()
    shutil.copy2(PROJECT_ROOT / "run.sh", fake_repo / "run.sh")
    shutil.copy2(PROJECT_ROOT / "pyproject.toml", fake_repo / "pyproject.toml")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mpl_seen_file = tmp_path / "mpl_seen.txt"
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/bin/sh\n"
        f'echo "$MPLBACKEND:$*" >> "{mpl_seen_file}"\n'
        'case "$*" in\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        '  *"python -c"*) [ "$MPLBACKEND" = "Agg" ] && exit 0 || exit 1 ;;\n'
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    run_env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        MPLBACKEND="module://matplotlib_inline.backend_inline",
    )
    proc_sh = subprocess.run(
        ["bash", str(fake_repo / "run.sh"), MODEL, "--only", "report", "--run-dir", records_dir(tmp_path)],
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sh.returncode == 0, proc_sh.stdout + proc_sh.stderr
    assert "matplotlib is not installed" not in proc_sh.stdout
    seen_lines = mpl_seen_file.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("Agg:") and "ablator report" in line for line in seen_lines)
    assert any(line.startswith("Agg:") and "import matplotlib" in line for line in seen_lines)
