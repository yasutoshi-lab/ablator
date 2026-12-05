"""issue #298 follow-up: every seed's teacher-forced divergence is handed to the pool, so a run that put no number is
named in `left_out`, and a value that is not a finite number does not enter the spread.

The steps are stand-ins that write each seed's divergence section, so nothing is loaded and no card is weighed."""
import json
from pathlib import Path

from ablator import cli

# seed -> the value the divergence section puts; None leaves the key out.
WRITTEN = {0: 0.10, 1: None, 2: 0.30, 3: True, 4: "NaN"}


def _sweep(tmp_path, monkeypatch):
    def step(cmd):
        if cmd[0] == "eval":
            run_dir = Path(cmd[cmd.index("--run-dir") + 1])
            seed = int(run_dir.name.rsplit("seed", 1)[1])
            section = {"first_token_kl": 0.01, "n": 8}
            value = WRITTEN[seed]
            if value == "NaN":
                value = float("nan")
            if value is not None:
                section["teacher_forced_divergence"] = value
            (run_dir / "eval").mkdir(parents=True, exist_ok=True)
            (run_dir / "eval" / "divergence.json").write_text(json.dumps(section), encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "main", step)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "a" * 40)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1,2,3,4", "--tag", "t",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    return json.loads((tmp_path / "reports" / "sweep-t.json").read_text(encoding="utf-8"))["spread"]


def test_only_the_finite_numbers_enter_the_spread_and_the_rest_are_named(tmp_path, monkeypatch):
    tfd = _sweep(tmp_path, monkeypatch)["teacher_forced_divergence"]
    assert tfd["n"] == 2 and tfd["min"] == 0.10 and tfd["max"] == 0.30
    left_out = {entry["run"] for entry in tfd["seed_spread"]["conditions"]["left_out"]}
    assert left_out == {"t-seed1", "t-seed3", "t-seed4"}


def test_a_finite_number_is_read_as_one():
    assert cli.finite_number(0.5) == 0.5 and cli.finite_number(2) == 2.0
    for value in (True, False, float("nan"), float("inf"), "0.5", None):
        assert cli.finite_number(value) is None
