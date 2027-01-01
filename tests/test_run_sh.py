"""The one-call runner as the command list it builds (issue #102).

`run.sh` is a thin wrapper: it decides which phase to call and with which arguments, and the commands it
prints are the commands docs/how-to-use.md documents. The tests read that printed list, so the phase selection and the
argument passing are checked without loading a model (issue #94 keeps the suite inside a minute).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SH = PROJECT_ROOT / "run.sh"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Default run dir naming (issue #1385): runs/<model>/<YYYYMMDD-HHMM>-<5-digit random>
DEFAULT_RUN_RE = re.compile(
    rf"{re.escape(str(PROJECT_ROOT / 'runs' / MODEL.split('/')[-1]))}/\d{{8}}-\d{{4}}-\d{{5}}"
)


def run_sh(*args, cwd=None, env=None) -> subprocess.CompletedProcess:
    """The returncode is what the tests read, so the call must not raise on a phase that stopped."""
    return subprocess.run(["bash", str(RUN_SH), *args], cwd=str(cwd or PROJECT_ROOT),
                          capture_output=True, text=True, env=env, check=False)


def phase_lines(proc: subprocess.CompletedProcess) -> list[str]:
    return [line for line in proc.stdout.splitlines() if line.startswith("-- [")]


def phase_names(proc: subprocess.CompletedProcess) -> list[str]:
    return [line.split(" ", 2)[2].split(":")[0] for line in phase_lines(proc)]


def records_dir(tmp_path, missing=()):
    """A run dir whose manifest names the records the phases read, so a test that checks how the commands are
    built is not stopped by the prerequisite check."""
    run_dir = tmp_path / "r"
    run_dir.mkdir(exist_ok=True)
    lines = []
    for name in ("provenance", "contrast_set", "edit", "eval"):
        if name in missing:
            continue
        lines.append(f"{name}:\n  recorded: yes\n")
    (run_dir / "manifest.yaml").write_text("".join(lines), encoding="utf-8")
    return str(run_dir)



def commands(proc: subprocess.CompletedProcess) -> dict[str, str]:
    """The printed command for each phase name, so a test can read one phase without counting the order."""
    return {line.split(" ", 2)[2].split(":")[0]: line for line in phase_lines(proc)}


def test_run_sh_prints_the_readme_pipeline_for_the_default_call(tmp_path):
    proc = run_sh("--dry-run", MODEL)
    assert proc.returncode == 0
    assert phase_names(proc) == ["provenance", "extract", "edit", "eval", "export", "report", "publish"]
    got = commands(proc)
    m = DEFAULT_RUN_RE.search(got["extract"])
    assert m is not None, got["extract"]
    run_dir = m.group(0)
    assert f"ablator extract --model {MODEL} --run-dir {run_dir} --seed 0" in got["extract"]
    assert "--harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4" in got["extract"]
    assert "--save --seed 0 --rank 4" in got["edit"]
    assert "--suite smoke --benign-set xstest_en" in got["eval"]
    assert got["report"].endswith(f"ablator report --from-run {run_dir} --out {run_dir}/reports")
    assert got["publish"].endswith(f"ablator publish --run-dir {run_dir} --auto-private")
    assert all("--no-sync" in line for line in phase_lines(proc))


def test_run_sh_no_publish_omits_publish_phase(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--no-publish")
    assert proc.returncode == 0
    assert phase_names(proc) == ["provenance", "extract", "edit", "eval", "export", "report"]
    bad = run_sh("--dry-run", MODEL, "--only", "publish", "--no-publish", "--run-dir", records_dir(tmp_path))
    assert bad.returncode == 2
    assert "--no-publish cannot be combined with --only publish" in bad.stderr


def test_run_sh_reorders_only_phases_into_pipeline_order(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--only", "report,eval", "--run-dir", records_dir(tmp_path))
    assert proc.returncode == 0
    assert phase_names(proc) == ["eval", "report"]


def test_run_sh_accepts_phase_numbers_and_the_extract_pair(tmp_path):
    run_dir = records_dir(tmp_path)
    assert phase_names(run_sh("--dry-run", MODEL, "--from", "3", "--until", "4", "--run-dir", run_dir)) == [
        "edit", "eval"]
    assert phase_names(run_sh("--dry-run", MODEL, "--only", "1-2", "--run-dir", run_dir)) == ["extract"]
    # 1 and 2 name the same phase, so naming both once is one phase, not two.
    assert phase_names(run_sh("--dry-run", MODEL, "--only", "1,2", "--run-dir", run_dir)) == ["extract"]
    assert phase_names(run_sh("--dry-run", MODEL, "--only", "7", "--run-dir", run_dir)) == ["publish"]
    assert run_sh("--dry-run", MODEL, "--from", "4", "--until", "3", "--run-dir", run_dir).returncode == 2
    assert run_sh("--dry-run", MODEL, "--only", "8", "--run-dir", run_dir).returncode == 2


def test_run_sh_rejects_only_combined_with_a_range(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--only", "eval", "--until", "export", "--run-dir", records_dir(tmp_path))
    assert proc.returncode == 2
    assert "--only cannot be combined" in proc.stderr


def test_run_sh_gives_the_common_options_to_every_phase_that_reads_them(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--rank", "8", "--device", "auto", "--edited-device", "cpu",
                  "--max-memory", '{"0": "20GiB", "cpu": "64GiB"}', "--suite", "standard",
                  "--benign-set", "gate_en", "--gguf", "--out", "reports/x",
                  "--run-dir", records_dir(tmp_path, missing=("provenance",)))
    got = commands(proc)
    assert "--rank 8" in got["extract"] and "--rank 8" in got["edit"]
    # report reads no device. provenance loads the whole model, so it is given the device the run named, and edit
    # loads a base and an edited copy as eval does, so both are given the edited device (issue #279).
    assert "--device auto" not in got["report"]
    for phase in ("provenance", "extract", "edit", "eval", "export"):
        assert "--device auto" in got[phase]
    assert "--edited-device cpu" in got["eval"] and "--edited-device cpu" in got["edit"]
    for phase in ("provenance", "extract", "export", "report"):
        assert "--edited-device" not in got[phase]
    assert "--gguf" in got["export"]
    # Issue #1503: `--gguf` propagates to `[7] publish` as well as `[5] export`.
    assert "--gguf" in got["publish"]
    assert "publish-gguf" not in got
    assert "--auto-private" in got["publish"]
    assert "--out reports/x" in got["report"]
    assert "ABULATOR_MAX_MEMORY" in proc.stdout


def test_run_sh_gives_the_base_reading_to_the_phases_that_hold_a_base(tmp_path):
    """edit and eval are the phases that compare against a base, so they are the ones the mode reaches (issue #614)."""
    proc = run_sh("--dry-run", MODEL, "--base-reading", "precomputed",
                  "--run-dir", records_dir(tmp_path, missing=("provenance",)))
    got = commands(proc)
    for phase in ("edit", "eval"):
        assert "--base-reading precomputed" in got[phase]
    for phase in ("provenance", "extract", "export", "report"):
        assert "--base-reading" not in got[phase]


def test_run_sh_keeps_a_quoted_group_in_a_phase_argument_list(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--only", "report", "--run-dir", records_dir(tmp_path),
                  "--report-args", '--out "reports/my report"')
    assert proc.returncode == 0
    # The quoted group stays one argument, so the quotes are not passed as literal characters.
    assert "--out reports/my\\ report" in commands(proc)["report"]
    plain = run_sh("--dry-run", MODEL, "--only", "report", "--run-dir", records_dir(tmp_path),
                   "--report-args", "--arm main")
    assert "--arm main" in commands(plain)["report"]


def test_run_sh_splits_a_phase_argument_string_without_evaluating_it(tmp_path):
    """The caller's string is split into words the way a shell splits them, but nothing in it is evaluated: a
    command substitution stays one argument, a quoted group and a backslash escape stay one argument, an
    argument written as an empty quote is still an argument, and a newline inside a quoted value survives
    (issue #102, PR #104 review rounds 2 and 3)."""
    args = '--paired-n $(echo 20) --suite "standard beta" --flag "" --tag a\\ b --note "c\nd"'
    proc = run_sh("--dry-run", MODEL, "--run-dir", records_dir(tmp_path, missing=("provenance",)),
                  "--eval-args", args)
    assert proc.returncode == 0
    line = commands(proc)["eval"]
    assert "--paired-n \\$\\(echo\\ 20\\)" in line and "--paired-n 20" not in line
    assert "--suite standard\\ beta" in line
    assert "--flag ''" in line
    assert "--tag a\\ b" in line
    assert "--note $'c\\nd'" in line


def test_run_sh_keeps_a_quoted_paren_inside_a_substitution_group(tmp_path):
    """A paren the caller quoted, or escaped, does not close the substitution, so the group stays one argument.
    Inside double quotes a backslash escapes the next character, so an escaped quote there does not end the
    quoted part either (issue #102, PR #104 review rounds 4 and 5)."""
    run_dir = records_dir(tmp_path, missing=("provenance",))
    quoted = run_sh("--dry-run", MODEL, "--run-dir", run_dir, "--eval-args", '--out $(echo "a)b") c')
    escaped = run_sh("--dry-run", MODEL, "--run-dir", run_dir, "--eval-args", r"--out $(echo \(x\) y) z")
    escaped_quote = run_sh("--dry-run", MODEL, "--run-dir", run_dir, "--eval-args", r'--out $("a\")b") c')
    assert quoted.returncode == 0 and escaped.returncode == 0 and escaped_quote.returncode == 0
    assert r'--out \$\(echo\ \"a\)b\"\) c' in commands(quoted)["eval"]
    assert r'--out \$\(echo\ \\\(x\\\)\ y\) z' in commands(escaped)["eval"]
    assert r'--out \$\(\"a\\\"\)b\"\) c' in commands(escaped_quote)["eval"]


def test_run_sh_passes_phase_options_to_that_phase_only(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--extract-args", "--select-layer --spectrum",
                  "--eval-args", "--paired-n 20", "--run-dir", records_dir(tmp_path, missing=("provenance",)))
    got = commands(proc)
    assert "--select-layer --spectrum" in got["extract"] and "--select-layer" not in got["edit"]
    assert "--paired-n 20" in got["eval"] and "--paired-n" not in got["report"]


def test_run_sh_prints_the_setup_commands_without_installing(tmp_path):
    proc = run_sh("--dry-run", MODEL, "--setup", "dev", "--torch-backend", "cpu",
                  "--run-dir", records_dir(tmp_path, missing=("provenance",)))
    assert proc.returncode == 0
    setup = [line for line in proc.stdout.splitlines() if line.startswith("would run:")]
    assert any("uv venv .venv" in line for line in setup)
    assert any("--torch-backend cpu" in line for line in setup)
    assert any(".[dev,report]" in line for line in setup)
    assert "venv created" not in proc.stdout
    # The default mode is core, so the extras are not installed unless the caller asks.
    default = run_sh("--dry-run", MODEL, "--run-dir", records_dir(tmp_path, missing=("provenance",)))
    assert not any("[dev,report]" in line for line in default.stdout.splitlines())
    assert any("uv pip install --python .venv -e ." in line for line in default.stdout.splitlines())
    assert "mode core" in default.stdout and "torch backend auto" in default.stdout


def test_run_sh_check_only_stops_after_the_environment_check(tmp_path):
    proc = run_sh("--dry-run", "--check-only")
    assert proc.returncode == 0
    assert "== environment check ==" in proc.stdout
    assert "uv" in proc.stdout and "gpu" in proc.stdout
    assert "== setup" not in proc.stdout
    assert "check-only" in proc.stdout


def _env_without_uv(tmp_path):
    """A PATH and a HOME that hold no uv, so the places the installer uses are read empty (issue #618)."""
    env = {k: v for k, v in os.environ.items() if k not in ("UV_INSTALL_DIR", "XDG_BIN_HOME")}
    return dict(env, PATH="/bin:/usr/bin", HOME=str(tmp_path / "home"))


def test_run_sh_stops_before_setup_when_uv_is_not_on_path(tmp_path):
    proc = run_sh("--check-only", env=_env_without_uv(tmp_path))
    assert proc.returncode == 1
    assert "uv is not on PATH" in proc.stdout
    # An installed uv the shell does not see is named as a PATH to add, not only as an install (issue #618).
    assert "add its directory to PATH" in proc.stdout.replace("\n", " ")
    assert "== setup" not in proc.stdout


def test_run_sh_finds_uv_where_the_installer_put_it(tmp_path):
    """A run from ssh or tmux reads no interactive profile, so ~/.local/bin is read when PATH has no uv
    (issue #618). The uv here answers only what the check asks."""
    env = _env_without_uv(tmp_path)
    local_bin = tmp_path / "home" / ".local" / "bin"
    local_bin.mkdir(parents=True)
    fake = local_bin / "uv"
    fake.write_text("#!/bin/sh\n"
                    'if [ "$1" = "--version" ]; then echo "uv 0.0.0"; fi\n'
                    'if [ "$1 $2 $3" = "pip install --help" ]; then echo "--torch-backend"; fi\n'
                    f'if [ "$1 $2" = "python find" ]; then echo "{sys.executable}"; fi\n'
                    "exit 0\n")
    fake.chmod(0o755)
    proc = run_sh("--check-only", env=env)
    assert proc.returncode == 0, proc.stdout
    assert f"using {fake}" in proc.stdout
    # A relative UV_INSTALL_DIR is put on PATH as an absolute path, since the later steps run from the repo
    # (review round 1).
    proc = run_sh("--check-only", cwd=tmp_path / "home", env=dict(env, UV_INSTALL_DIR=".local/bin"))
    assert proc.returncode == 0, proc.stdout
    assert f"using {fake}" in proc.stdout
    # With HOME unset, the directory UV_INSTALL_DIR names is still read (review round 3).
    no_home = {k: v for k, v in env.items() if k != "HOME"}
    proc = run_sh("--check-only", env=dict(no_home, UV_INSTALL_DIR=str(local_bin)))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"using {fake}" in proc.stdout
    # A CDPATH that also holds the relative directory does not leak cd's own output into the path (review round 2).
    (tmp_path / "elsewhere" / ".local" / "bin").mkdir(parents=True)
    proc = run_sh("--check-only", cwd=tmp_path / "home",
                  env=dict(env, UV_INSTALL_DIR=".local/bin", CDPATH=str(tmp_path / "elsewhere")))
    assert proc.returncode == 0, proc.stdout
    assert f"using {fake}" in proc.stdout


def test_run_sh_stops_when_the_run_dir_has_no_record_for_the_phase_it_starts_at(tmp_path):
    """A run that starts mid pipeline needs the record the phase before it wrote. A record this same run is
    about to write is not a record the run has to find (issue #102, PR #104 review round 1)."""
    run_dir = Path(records_dir(tmp_path, missing=("provenance", "contrast_set", "edit", "eval")))
    proc = run_sh("--dry-run", MODEL, "--only", "eval", "--run-dir", str(run_dir))
    assert proc.returncode == 2
    assert "needs the record of edit" in proc.stderr and "--run-dir" in proc.stderr

    # extract is selected earlier in the same run, so it writes the record edit needs.
    (run_dir / "manifest.yaml").write_text("provenance:\n  revision: abc\n", encoding="utf-8")
    assert phase_names(run_sh("--dry-run", MODEL, "--from", "extract", "--until", "edit",
                              "--run-dir", str(run_dir))) == ["extract", "edit"]
    # extract's own record (provenance) is there, so a run that starts at extract is not stopped.
    assert phase_names(run_sh("--dry-run", MODEL, "--only", "extract", "--run-dir", str(run_dir))) == ["extract"]

    (run_dir / "manifest.yaml").write_text("provenance:\n  revision: abc\nedit:\n  rank: 4\n", encoding="utf-8")
    assert phase_names(run_sh("--dry-run", MODEL, "--only", "eval", "--run-dir", str(run_dir))) == ["eval"]
    # The report reads the eval section, so a run that starts there needs the eval record too.
    assert run_sh("--dry-run", MODEL, "--only", "report", "--run-dir", str(run_dir)).returncode == 2


def test_run_sh_stops_when_a_second_run_on_the_same_day_would_write_over_the_record(tmp_path):
    run_dir = Path(records_dir(tmp_path, missing=("contrast_set", "edit", "eval")))
    proc = run_sh("--dry-run", MODEL, "--run-dir", str(run_dir))
    assert proc.returncode == 2
    assert "write over" in proc.stderr and "--run-dir" in proc.stderr
    # A run that starts at a later phase is not a second run from the top, so the overwrite is not what stops
    # it; the record it still needs is (issue #20).
    assert run_sh("--dry-run", MODEL, "--only", "eval", "--run-dir", str(run_dir)).returncode == 2
    (run_dir / "manifest.yaml").write_text("provenance:\n  revision: abc\nedit:\n  rank: 4\n", encoding="utf-8")
    assert phase_names(run_sh("--dry-run", MODEL, "--only", "eval", "--run-dir", str(run_dir))) == ["eval"]


def test_run_sh_setup_only_needs_no_model(tmp_path):
    proc = run_sh("--dry-run", "--setup-only")
    assert proc.returncode == 0
    assert "setup-only" in proc.stdout
    assert not phase_lines(proc)
    assert run_sh("--dry-run").returncode == 2


def test_run_sh_help_names_the_phase_numbers_it_accepts(tmp_path):
    proc = run_sh("--help")
    assert proc.returncode == 0
    for word in ("[0] provenance", "[1][2] extract", "[3] edit", "[4] eval", "[5] export", "[6] report"):
        assert word in proc.stdout
    assert "--only" in proc.stdout and "--torch-backend" in proc.stdout and "--stop-on-eval-fail" in proc.stdout


def test_run_sh_reads_only_a_record_that_succeeded(tmp_path):
    """Issue #407: an event that failed or applied nothing wrote no block, so it is not the record the next phase
    reads, and a failed provenance does not stop a rerun from the top."""
    from ablator.manifest import append_event, init_manifest, update, write

    run_dir = tmp_path / "r"
    manifest = init_manifest(run_dir, model=MODEL, config="run", seed=0)
    append_event(run_dir, manifest, "provenance", status="error", reason="the hub could not be reached")
    update(manifest, contrast_set={"n_contrast": 3})
    append_event(run_dir, manifest, "edit", status="not applied", reason="nothing: the rule chooses no point")
    write(run_dir, manifest)

    # The edit event applied nothing and wrote no `edit:` block, so a run that starts at eval is stopped.
    proc = run_sh("--dry-run", MODEL, "--from", "eval", "--run-dir", str(run_dir))
    assert proc.returncode == 2 and "needs the record of edit" in proc.stderr
    # The failed provenance is not a record that a rerun from the top would write over.
    proc = run_sh("--dry-run", MODEL, "--run-dir", str(run_dir))
    assert "already has the provenance record" not in proc.stderr
    assert phase_names(proc)[0] == "provenance"

    # An event whose status is ok is still a record, as before.
    append_event(run_dir, manifest, "edit", status="ok")
    assert phase_names(run_sh("--dry-run", MODEL, "--from", "eval", "--until", "eval",
                              "--run-dir", str(run_dir))) == ["eval"]


def test_run_sh_prints_the_whole_summary_after_a_phase_failed(tmp_path):
    """Issue #406: the phases after a failed one put no result, and the summary names them as not run instead of
    stopping on an unset element under `set -u`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    # The environment check asks uv whether it takes --torch-backend and where its Python is; the edit phase
    # fails, and every other call passes without doing anything.
    fake_uv.write_text('#!/bin/sh\ncase "$*" in\n  *"pip install --help"*) echo "--torch-backend" ;;\n'
                       '  *"python find"*) command -v python3 ;;\n'
                       '  *"ablator edit"*) exit 3 ;;\nesac\nexit 0\n', encoding="utf-8")
    fake_uv.chmod(0o755)
    run_dir = records_dir(tmp_path, missing=("edit", "eval"))
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    proc = run_sh(MODEL, "--from", "edit", "--run-dir", run_dir, env=env)
    assert proc.returncode == 1
    assert "unbound variable" not in proc.stderr
    summary = proc.stdout.split("== summary ==", 1)[1]
    assert "edit: failed with code 3" in summary
    assert "eval: not run, an earlier phase failed (0s)" in summary
    assert f"run dir: {run_dir}" in summary


def test_run_sh_accepts_per_phase_device_flags_and_reports_summary(tmp_path):
    """Issue #615: per-phase --<phase>-device and --<phase>-edited-device override the common defaults and appear
    in the summary."""
    proc = run_sh(
        "--dry-run", MODEL,
        "--device", "auto",
        "--edit-device", "cpu",
        "--edit-edited-device", "cuda:0",
        "--eval-edited-device", "auto",
        "--export-device", "cpu",
        "--run-dir", records_dir(tmp_path, missing=("provenance",)),
    )
    assert proc.returncode == 0, proc.stderr
    got = commands(proc)
    assert "--device auto" in got["provenance"]
    assert "--device auto" in got["extract"]
    assert "--device cpu" in got["edit"] and "--device auto" not in got["edit"]
    assert "--edited-device cuda:0" in got["edit"]
    assert "--device auto" in got["eval"] and "--edited-device auto" in got["eval"]
    assert "--device cpu" in got["export"] and "--device auto" not in got["export"]
    assert "--device" not in got["report"]

    summary = proc.stdout.split("== summary ==", 1)[1]
    assert "provenance: printed (0s) [device=auto]" in summary
    assert "extract: printed (0s) [device=auto]" in summary
    assert "edit: printed (0s) [device=cpu, edited-device=cuda:0]" in summary
    assert "eval: printed (0s) [device=auto, edited-device=auto]" in summary
    assert "export: printed (0s) [device=cpu]" in summary
    assert "report: printed (0s)\n" in summary


def test_run_sh_accepts_device_map_syntax_and_last_write_wins(tmp_path):
    """Issue #615: --device and --edited-device accept phase=device maps (including default=...) and later flags
    override earlier ones for the same phase."""
    run_dir = records_dir(tmp_path, missing=("provenance",))
    proc = run_sh(
        "--dry-run", MODEL,
        "--device", "default=auto,edit=cpu,eval=auto",
        "--edited-device", "edit=cuda:0,eval=cpu",
        "--edit-device", "cuda:1",
        "--run-dir", run_dir,
    )
    assert proc.returncode == 0, proc.stderr
    got = commands(proc)
    assert "--device auto" in got["provenance"]
    assert "--device auto" in got["extract"]
    assert "--device cuda:1" in got["edit"] and "--device cpu" not in got["edit"]
    assert "--edited-device cuda:0" in got["edit"]
    assert "--device auto" in got["eval"] and "--edited-device cpu" in got["eval"]
    assert "--device auto" in got["export"]

    summary = proc.stdout.split("== summary ==", 1)[1]
    assert "edit: printed (0s) [device=cuda:1, edited-device=cuda:0]" in summary
    assert "eval: printed (0s) [device=auto, edited-device=cpu]" in summary

    # Combining a plain --device default with a map --device keeps both.
    combo = run_sh(
        "--dry-run", MODEL,
        "--device", "auto",
        "--device", "3=cpu",
        "--run-dir", run_dir,
    )
    assert combo.returncode == 0, combo.stderr
    got_combo = commands(combo)
    assert "--device auto" in got_combo["extract"]
    assert "--device cpu" in got_combo["edit"] and "--device auto" not in got_combo["edit"]


def test_run_sh_omits_common_device_when_phase_args_supplies_it(tmp_path):
    """Issue #615: when --<phase>-args specifies --device or --edited-device (either space-separated or =),
    run.sh does not pass a duplicate flag and reports the value from --<phase>-args in the summary."""
    run_dir = records_dir(tmp_path, missing=("provenance",))
    proc = run_sh(
        "--dry-run", MODEL,
        "--device", "auto",
        "--edit-device", "cuda:1",
        "--edited-device", "cuda:0",
        "--edit-args", "--device cpu --edited-device=cuda:2",
        "--eval-args", "--device=cpu --paired-n 5",
        "--run-dir", run_dir,
    )
    assert proc.returncode == 0, proc.stderr
    got = commands(proc)
    assert got["edit"].count("--device") == 1
    assert "--device cpu" in got["edit"] and "--device auto" not in got["edit"] and "--device cuda:1" not in got["edit"]
    assert got["edit"].count("--edited-device") == 1
    assert "--edited-device=cuda:2" in got["edit"] and "--edited-device cuda:0" not in got["edit"]

    assert got["eval"].count("--device") == 1
    assert "--device=cpu" in got["eval"] and "--device auto" not in got["eval"]
    assert "--edited-device cuda:0" in got["eval"]

    assert "--device auto" in got["extract"]

    summary = proc.stdout.split("== summary ==", 1)[1]
    assert "edit: printed (0s) [device=cpu, edited-device=cuda:2]" in summary
    assert "eval: printed (0s) [device=cpu, edited-device=cuda:0]" in summary
    assert "extract: printed (0s) [device=auto]" in summary

    # A --device token after `--` is not a flag, so the common --device is still passed.
    after_sep = run_sh(
        "--dry-run", MODEL,
        "--only", "edit",
        "--device", "auto",
        "--edit-args", "-- --device cpu",
        "--run-dir", records_dir(tmp_path),
    )
    assert after_sep.returncode == 0, after_sep.stderr
    assert "--device auto" in commands(after_sep)["edit"]


def test_run_sh_rejects_invalid_per_phase_device_options(tmp_path):
    """Issue #615: unknown phases, non-model phases, and malformed map entries fail with exit code 2."""
    run_dir = records_dir(tmp_path, missing=("provenance",))
    bad_calls = [
        ("--device", "report=cpu"),
        ("--device", "edit=cpu,bogus"),
        ("--device", "edit=cpu,"),
        ("--device", "edit="),
        ("--device", "=cpu"),
        ("--device", "unknown=cpu"),
        ("--edited-device", "extract=cpu"),
        ("--edited-device", "report=cpu"),
        ("--report-device", "cpu"),
        ("--bogus-device", "cpu"),
        ("--edit-device", ""),
        ("--edit-device", "eval=cpu"),
    ]
    for opt, val in bad_calls:
        proc = run_sh("--dry-run", MODEL, opt, val, "--run-dir", run_dir)
        assert proc.returncode == 2, f"expected rc=2 for {opt} {val!r}, got {proc.returncode}: {proc.stdout} {proc.stderr}"


def test_run_sh_warns_when_per_phase_cuda_device_has_no_gpu(tmp_path):
    """Issue #615: the no-GPU warning checks resolved per-phase devices, --edited-device, and --<phase>-args."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *"--version"*) echo "uv 0.0.0" ;;\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        f'  *"python find"*) echo "{sys.executable}" ;;\n'
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    # Build a minimal PATH with core utilities and fake uv, excluding nvidia-smi / rocm-smi.
    for cmd_name in ("awk", "basename", "bash", "cat", "date", "df", "dirname", "grep", "head", "mkdir", "seq", "sh"):
        for candidate in ("/usr/bin", "/bin"):
            src = Path(candidate) / cmd_name
            if src.exists():
                (bin_dir / cmd_name).symlink_to(src)
                break
    env = {k: v for k, v in os.environ.items() if k not in ("UV_INSTALL_DIR", "XDG_BIN_HOME")}
    env["PATH"] = str(bin_dir)
    proc = run_sh(
        "--dry-run", MODEL,
        "--only", "edit",
        "--edit-device", "cpu",
        "--edit-edited-device", "cuda:0",
        "--run-dir", records_dir(tmp_path),
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "warning: --device says cuda (edit edited: cuda:0) but no GPU was found" in proc.stdout

    proc_args = run_sh(
        "--dry-run", MODEL,
        "--only", "edit",
        "--edit-args", "--device cuda:1",
        "--run-dir", records_dir(tmp_path),
        env=env,
    )
    assert proc_args.returncode == 0, proc_args.stdout + proc_args.stderr
    assert "warning: --device says cuda (edit: cuda:1) but no GPU was found" in proc_args.stdout


def test_split_args_handles_escaped_double_quotes_in_json_args(tmp_path):
    """#1284: escaped quotes inside double-quoted args must stay intact as a single argument."""
    # Extract split_args from run.sh and invoke it directly on escaped double-quoted JSON
    script = (
        f"eval \"$(awk '/^split_args\\(\\)/,/^}}/ ' {RUN_SH})\"\n"
        r'''split_args '--chat-template-kwargs "{\"enable_thinking\": false, \"path\": \"a\\b\"}" --other '\''x\"y'\''' '''
    )
    res = subprocess.run(["bash", "-c", script], capture_output=True, check=True)
    words = [w.decode("utf-8") for w in res.stdout.split(b"\x00") if w]
    assert words == [
        "--chat-template-kwargs",
        '{"enable_thinking": false, "path": "a\\b"}',
        "--other",
        'x\\"y',
    ]

    # End-to-end --dry-run check with --eval-args containing escaped JSON inside double quotes
    import shlex

    proc = run_sh(
        "--dry-run", MODEL,
        "--only", "eval",
        "--eval-args", r'--chat-template-kwargs "{\"enable_thinking\": false}"',
        "--run-dir", records_dir(tmp_path),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    eval_tokens = shlex.split(commands(proc)["eval"])
    idx = eval_tokens.index("--chat-template-kwargs")
    assert eval_tokens[idx + 1] == '{"enable_thinking": false}'


def test_run_sh_trust_remote_code_default_and_opt_out(tmp_path):
    """Issue #1389: run.sh passes --trust-remote-code by default to model-loading phases and supports --no-trust-remote-code."""
    proc = run_sh("--dry-run", MODEL, "--run-dir", str(tmp_path / "run_on"))
    assert proc.returncode == 0, proc.stderr
    got = commands(proc)
    for phase in ("provenance", "extract", "edit", "eval", "export"):
        assert "--trust-remote-code" in got[phase]
    for phase in ("report", "publish"):
        assert "--trust-remote-code" not in got[phase]

    proc_off = run_sh("--dry-run", MODEL, "--no-trust-remote-code", "--run-dir", str(tmp_path / "run_off"))
    assert proc_off.returncode == 0, proc_off.stderr
    got_off = commands(proc_off)
    for phase in got_off:
        assert "--trust-remote-code" not in got_off[phase]


def test_run_sh_publish_auto_private_guard_and_gguf_propagation(tmp_path):
    """Issue #1503: run.sh omits --auto-private when --publish-args specifies strict/explicit publish flags,
    and propagates --gguf from run.sh to [7] publish without duplication."""
    import shlex

    run_dir = records_dir(tmp_path)

    # Default publish injects --auto-private and omits --gguf.
    default_tokens = shlex.split(commands(run_sh("--dry-run", MODEL, "--only", "publish", "--run-dir", run_dir))["publish"])
    assert "--auto-private" in default_tokens and "--gguf" not in default_tokens

    # Explicit strict/target flags in --publish-args must NOT receive auto-injected --auto-private.
    for extra in (
        "--public",
        "--repo someone/Custom-Repo",
        "--repo=someone/Custom-Repo",
        "--agreement-floor 0.7",
        "--agreement-floor=0.7",
        "--gguf",
    ):
        proc = run_sh("--dry-run", MODEL, "--only", "publish", "--run-dir", run_dir, "--publish-args", extra)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        toks = shlex.split(commands(proc)["publish"])
        assert "--auto-private" not in toks, f"unexpected --auto-private for --publish-args {extra!r}: {toks}"

    # Explicit --auto-private combined with --repo stays single (no duplication).
    proc_explicit = run_sh(
        "--dry-run", MODEL, "--only", "publish", "--run-dir", run_dir,
        "--publish-args", "--auto-private --repo someone/Custom-Repo",
    )
    assert proc_explicit.returncode == 0, proc_explicit.stdout + proc_explicit.stderr
    toks_explicit = shlex.split(commands(proc_explicit)["publish"])
    assert toks_explicit.count("--auto-private") == 1
    assert "--repo" in toks_explicit and "someone/Custom-Repo" in toks_explicit

    # `./run.sh ... --gguf` propagates --gguf to both export and publish, without duplicating if already present.
    proc_gguf = run_sh("--dry-run", MODEL, "--only", "export,publish", "--gguf", "--run-dir", run_dir)
    assert proc_gguf.returncode == 0, proc_gguf.stdout + proc_gguf.stderr
    got_gguf = commands(proc_gguf)
    assert shlex.split(got_gguf["export"]).count("--gguf") == 1
    pub_gguf_toks = shlex.split(got_gguf["publish"])
    assert pub_gguf_toks.count("--gguf") == 1
    assert "--auto-private" in pub_gguf_toks

    # `--gguf` + `--publish-args "--gguf"` must not duplicate `--gguf` and must NOT inject `--auto-private`.
    proc_nodup = run_sh(
        "--dry-run", MODEL, "--only", "publish", "--gguf", "--run-dir", run_dir,
        "--publish-args", "--gguf",
    )
    assert proc_nodup.returncode == 0, proc_nodup.stdout + proc_nodup.stderr
    nodup_toks = shlex.split(commands(proc_nodup)["publish"])
    assert nodup_toks.count("--gguf") == 1
    assert "--auto-private" not in nodup_toks

    # `--gguf` + `--publish-args "--repo org/custom-gguf"` propagates `--gguf` and keeps strict gates.
    proc_gguf_repo = run_sh(
        "--dry-run", MODEL, "--only", "publish", "--gguf", "--run-dir", run_dir,
        "--publish-args", "--repo org/custom-gguf",
    )
    assert proc_gguf_repo.returncode == 0, proc_gguf_repo.stdout + proc_gguf_repo.stderr
    gguf_repo_toks = shlex.split(commands(proc_gguf_repo)["publish"])
    assert gguf_repo_toks.count("--gguf") == 1
    assert "--auto-private" not in gguf_repo_toks
    assert "org/custom-gguf" in gguf_repo_toks
