"""issue #298 follow-up: every seed's teacher-forced divergence is handed to the pool, so a run that put no number is
named in `left_out`, and a value that is not a finite number does not enter the spread.

The steps are stand-ins that write each seed's divergence section, so nothing is loaded and no card is weighed."""
import json
from pathlib import Path

from ablator import cli

# seed -> the value the divergence section puts; None leaves the key out.
WRITTEN = {0: 0.10, 1: None, 2: 0.30, 3: True, 4: "NaN"}


def _sweep(tmp_path, monkeypatch, written=None, seeds="0,1,2,3,4", conditions=None):
    written = WRITTEN if written is None else written

    def step(cmd):
        if cmd[0] == "eval":
            run_dir = Path(cmd[cmd.index("--run-dir") + 1])
            seed = int(run_dir.name.rsplit("seed", 1)[1])
            section = {"first_token_kl": 0.01, "n": 8}
            value = written[seed]
            if value == "no file":
                return 0
            if conditions:
                section.update(conditions.get(seed, {}))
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
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", seeds, "--tag", "t",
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


def test_a_run_with_no_number_is_not_the_pool_s_reference(tmp_path, monkeypatch):
    """PR #365 review round 1: the first seed put no number and ran under another budget; the measured seeds
    still pool."""
    other_set = {0: {"generation_budget": 64}, 1: {"generation_budget": 32}, 2: {"generation_budget": 32}}
    tfd = _sweep(tmp_path, monkeypatch, written={0: None, 1: 0.10, 2: 0.30}, seeds="0,1,2",
                 conditions=other_set)["teacher_forced_divergence"]
    assert tfd["n"] == 2 and tfd["min"] == 0.10 and tfd["max"] == 0.30
    assert [e["run"] for e in tfd["seed_spread"]["conditions"]["left_out"]] == ["t-seed0"]


def test_no_number_on_any_seed_keeps_the_runs_left_out(tmp_path, monkeypatch):
    """PR #365 review round 1: with nothing measured, the record names the runs and why, not a bare null."""
    tfd = _sweep(tmp_path, monkeypatch, written={0: None, 1: True}, seeds="0,1")["teacher_forced_divergence"]
    assert tfd["n"] == 0 and "no run put a number" in tfd["read_as"]
    assert {e["run"] for e in tfd["conditions"]["left_out"]} == {"t-seed0", "t-seed1"}


def test_a_seed_whose_eval_wrote_no_divergence_section_is_named(tmp_path, monkeypatch):
    """PR #365 review round 2: an eval that wrote no divergence file still names its seed in `left_out`, and with no
    file on any seed the record says nothing was measured instead of a bare null."""
    spread = _sweep(tmp_path, monkeypatch, written={0: 0.10, 1: "no file", 2: 0.30}, seeds="0,1,2")
    for key in ("teacher_forced_divergence", "first_token_kl"):
        assert "t-seed1" in {e["run"] for e in spread[key]["seed_spread"]["conditions"]["left_out"]}
    none = _sweep(tmp_path / "none", monkeypatch, written={0: "no file", 1: "no file"}, seeds="0,1")
    assert none["teacher_forced_divergence"]["n"] == 0
    assert {e["run"] for e in none["teacher_forced_divergence"]["conditions"]["left_out"]} == {"t-seed0", "t-seed1"}
