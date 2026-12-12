"""`run.sh --eval-fail-exit-code <n>` ends a run whose eval did not pass with <n>, and leaves every other run's code
as it was (issue #733). The phases are a fake `uv`, so the test runs on the CPU without a model."""

from __future__ import annotations

import os

from tests.test_run_sh import MODEL, records_dir, run_sh


def _env(tmp_path, *, decision_code: int, failing_phase: str | None = None) -> dict:
    """A `uv` whose phases pass, whose eval decision script exits `decision_code`, and whose `failing_phase` exits 4.

    The decision script is the one call that reads `python -` with the run dir after it; the matplotlib check reads
    `python -c`, so it is matched first.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake_uv = bin_dir / "uv"
    failing = f'  *"ablator {failing_phase}"*) exit 4 ;;\n' if failing_phase else ""
    fake_uv.write_text('#!/bin/sh\ncase "$*" in\n  *"pip install --help"*) echo "--torch-backend" ;;\n'
                       '  *"python find"*) command -v python3 ;;\n'
                       '  *"python -c"*) exit 0 ;;\n'
                       f'  *"python - "*) cat > /dev/null; echo "refusal pass=False decided by x"; exit {decision_code} ;;\n'
                       f'{failing}esac\nexit 0\n', encoding="utf-8")
    fake_uv.chmod(0o755)
    return dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")


def test_a_failed_eval_ends_with_the_code_the_flag_names(tmp_path):
    proc = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--eval-fail-exit-code", "3",
                  env=_env(tmp_path, decision_code=10))
    assert proc.returncode == 3, proc.stdout + proc.stderr
    summary = proc.stdout.split("== summary ==", 1)[1]
    # The phases after eval still ran: the flag names the code, it does not stop the run.
    assert "export: ok" in summary and "report: ok" in summary
    assert "exit code: 3" in summary


def test_without_the_flag_a_failed_eval_ends_with_0_as_before(tmp_path):
    env = _env(tmp_path, decision_code=10)
    assert run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), env=env).returncode == 0
    proc = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--stop-on-eval-fail", env=env)
    assert proc.returncode == 0 and "export: skipped" in proc.stdout


def test_the_stop_and_the_code_together(tmp_path):
    proc = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--stop-on-eval-fail",
                  "--eval-fail-exit-code", "7", env=_env(tmp_path, decision_code=10))
    assert proc.returncode == 7, proc.stdout + proc.stderr
    assert "export: skipped" in proc.stdout and "report: skipped" in proc.stdout


def test_a_passed_eval_and_a_failed_phase_keep_their_codes(tmp_path):
    passed = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--eval-fail-exit-code", "3",
                    env=_env(tmp_path, decision_code=0))
    assert passed.returncode == 0 and "exit code:" not in passed.stdout
    # A phase that failed ends with 1, whatever eval decided: the run did not finish.
    failed = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--eval-fail-exit-code", "3",
                    env=_env(tmp_path, decision_code=10, failing_phase="export"))
    assert failed.returncode == 1 and "export: failed with code 4" in failed.stdout


def test_a_code_the_runner_already_uses_is_refused(tmp_path):
    # A number past the shell's integer range is refused, not wrapped into the accepted range (PR #813 review
    # round 2): 2**64 + 3 wraps to 3.
    for value in ("0", "1", "2", "126", "abc", "-3", "", "000", "1000", "18446744073709551619"):
        proc = run_sh("--dry-run", MODEL, "--run-dir", records_dir(tmp_path), "--eval-fail-exit-code", value)
        assert proc.returncode == 2 and "--eval-fail-exit-code needs a number from 3 to 125" in proc.stderr, value
    proc = run_sh("--dry-run", MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path),
                  "--eval-fail-exit-code", "03")
    assert proc.returncode == 0, proc.stderr
    proc = run_sh("--dry-run", MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path),
                  "--eval-fail-exit-code", "0000125")
    assert proc.returncode == 0, proc.stderr


def test_a_decision_the_reader_could_not_make_is_not_a_failed_eval(tmp_path):
    """PR #813 review round 1: the reader that raised exits 1, which is not the 10 a failed criterion exits with, so
    the flag ends the run with 1, an execution failure, and the summary names the decision as not read."""
    env = _env(tmp_path, decision_code=1)
    flagged = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--eval-fail-exit-code", "3",
                     env=env)
    assert flagged.returncode == 1, flagged.stdout + flagged.stderr
    assert "eval decision: not read (the decision reader exited 1)" in flagged.stdout
    # Without the flag the code is unchanged, and the stop still reads an unread decision as not passed.
    assert run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), env=env).returncode == 0
    stopped = run_sh(MODEL, "--from", "eval", "--run-dir", records_dir(tmp_path), "--stop-on-eval-fail", env=env)
    assert stopped.returncode == 0 and "export: skipped" in stopped.stdout
