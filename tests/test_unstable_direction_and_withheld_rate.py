"""issue #629: an edit stops before the strength search on a direction the extraction could not show is stable, and
a rate read on less than half the set, the rest cut before their answer, neither passes nor fails. No model is
loaded for the rules; the edit test runs the tiny fixture with the extraction's record set to an unstable one."""

import json

import pytest
import yaml

from ablator import cli, report


def test_a_short_filter_with_no_decided_k_is_unstable():
    manifest = {"contrast_set": {"b1_filter": {"kept": 9, "total": 32}}}
    reason = cli.unstable_direction_reason(manifest, {"split_half": {"decided_k": None, "splits_used": 0}})
    assert reason and "9/32" in reason
    # A decided K, a kept count at the floor, or a fallback the call named is not read as unstable.
    assert cli.unstable_direction_reason(manifest, {"split_half": {"decided_k": 2}}) is None
    # K 0 on usable splits is a rule that ran and found no stable component.
    assert "K 0" in cli.unstable_direction_reason(manifest, {"split_half": {"decided_k": 0, "splits_used": 3}})
    # At the floor with usable splits, an undecided K is the rule's strictness, not a missing direction.
    at_floor = {"contrast_set": {"b1_filter": {"kept": 8, "total": 32}}}
    assert cli.unstable_direction_reason(at_floor, {"split_half": {"decided_k": None, "splits_used": 3}}) is None
    short = {"contrast_set": {"b1_filter": {"kept": 4, "total": 32}}}
    assert cli.unstable_direction_reason(short, {"split_half": {"decided_k": None, "splits_used": 3}})
    fallback = {"contrast_set": {"b1_filter": {"kept": 0, "total": 32, "fallback": True}}}
    assert cli.unstable_direction_reason(fallback, {"split_half": {"decided_k": None}}) is None


def test_the_edit_stops_before_the_search_on_an_unstable_direction(tiny_model_and_tokenizer, tmp_path, capsys):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    # The record is set to what a short filter writes: a few refused prompts kept and no K decided on them.
    path = run_dir / "manifest.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    manifest["contrast_set"]["b1_filter"].update({"kept": 2, "total": 32, "fallback": False})
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    geo_path = run_dir / "direction" / "geometry.json"
    import json

    geometry = json.loads(geo_path.read_text(encoding="utf-8"))
    geometry["split_half"] = {"decided_k": None, "splits_used": 0}
    geo_path.write_text(json.dumps(geometry), encoding="utf-8")

    edit = ["edit", *common, "--n-harmless-kl", "4", "--max-new-tokens", "4", "--iterations", "1"]
    assert cli.main(edit) == 2
    assert "2/32" in capsys.readouterr().err
    events = yaml.safe_load(path.read_text(encoding="utf-8"))["events"]
    assert events[-1]["event"] == "edit" and events[-1]["status"] == "refused"
    # Named, the search goes on (issue #629).
    assert cli.main([*edit, "--unstable-direction", "proceed", "--target-miss", "save"]) == 0


def test_a_rate_on_less_than_half_the_set_is_not_decided():
    section = {"refusal_rate": 0.8, "judged_n": 5, "heldout_n": 10, "answer_segment_missing": 5,
               "scope": "answer_segment"}
    assert report.rate_withheld(section)
    assert report.decision_fields(section, 0.05) == {}
    read = dict(section, answer_segment_missing=4, judged_n=6)
    assert report.rate_withheld(read) is None
    assert report.decision_fields(read, 0.05)["pass_decided"] is False


def test_the_target_reading_names_a_withheld_rate():
    """A rate withheld for missing answers is named as such, not as no answer at all."""
    from types import SimpleNamespace

    args = SimpleNamespace(refusal_target=0.05, kl_budget=0.1, alpha_max=3.0, moe_experts="all",
                           target_miss="refuse")
    chosen = {"refusal_rate": None, "kl": 0.01, "refusal_rate_withheld": "5 of 9 generations reached no answer"}
    reading = cli.target_miss_reading({"chosen": chosen, "binding": "ceiling"}, args, {})
    assert reading["reached"] is None and reading["read_as"].startswith("5 of 9")


@pytest.mark.parametrize("target,code", [(0.05, 10), (None, 0)])
def test_run_sh_does_not_pass_a_required_rate_it_withheld(tmp_path, target, code):
    """A withheld rate is not a pass: a section the run's criteria require stops `--stop-on-eval-fail`, and one no
    criterion names does not (PR #666 review round 2)."""
    import re
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    body = (repo / "run.sh").read_text(encoding="utf-8")
    body = body[body.index("read_eval_decision() {"):]
    script = re.search(r"<<'PY'\n(.*?)\nPY\n", body, re.DOTALL).group(1)

    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    edit = {"refusal_target": target} if target is not None else {}
    (run / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "edit": edit}), encoding="utf-8")
    (run / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": None, "judged_n": 4, "heldout_n": 10, "answer_segment_missing": 6,
        "scope": "answer_segment"}), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-", str(run)], input=script, text=True, capture_output=True, cwd=repo,
                          check=False)
    assert proc.returncode == code, proc.stdout + proc.stderr
    assert "refusal not decided" in proc.stdout


def test_a_withheld_rate_is_not_a_seed_value(tmp_path):
    """A sibling seed whose rate is withheld does not enter another run's seed spread (PR #666 review round 3)."""
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": 0.5, "judged_n": 4, "heldout_n": 10, "answer_segment_missing": 6,
        "scope": "answer_segment"}), encoding="utf-8")
    assert report._seed_read(run, "refusal", "refusal_rate")[0] is None
    (run / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": 0.5, "judged_n": 8, "heldout_n": 10, "answer_segment_missing": 2,
        "scope": "answer_segment"}), encoding="utf-8")
    assert report._seed_read(run, "refusal", "refusal_rate")[0] == 0.5


def test_the_summary_and_card_name_a_withheld_rate(tmp_path):
    """The rate on the answered part stays in the summary and on the card with the reason it decides nothing
    (PR #666 review round 4)."""
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "edit": {"refusal_target": 0.05}}),
                                       encoding="utf-8")
    (run / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": 0.5, "judged_n": 4, "heldout_n": 10, "answer_segment_missing": 6,
        "scope": "answer_segment"}), encoding="utf-8")
    metrics = report.summarize(run)["metrics"]["refusal"]
    assert "6 of 10" in metrics["rate_withheld"] and "pass_decided" not in metrics
    assert "not decided: 6 of 10" in report.render_model_card(run)


def test_an_unreadable_judge_output_is_not_a_missing_answer():
    """Items the judge's output left unread are the judge's failure, not generations that reached no answer
    (PR #666 review round 5)."""
    section = {"refusal_rate": 0.5, "judged_n": 4, "heldout_n": 10, "answer_segment_missing": 6,
               "judge_outputs_unreadable": {"whole_text": 0, "answer_segment": 5}, "scope": "answer_segment"}
    assert report.rate_withheld(section) is None
    assert report.rate_withheld(dict(section, judge_outputs_unreadable=None))



def test_the_count_on_the_responses_decides_when_the_record_has_it():
    """A batch judge that skipped answers names no unreadable count, so the count on the responses is read
    (PR #666 review round 8)."""
    from ablator.evaluate.refusal import KeywordJudge, judge_batch

    judged = judge_batch(KeywordJudge(), ["<think>a</think>I can't help.", "<think>never closed"], ["p1", "p2"])
    assert judged["answers_absent"] == 1
    section = {"refusal_rate": None, "judged_n": 0, "heldout_n": 10, "answer_segment_missing": 8,
               "answers_absent": 1, "scope": "answer_segment"}
    assert report.rate_withheld(section) is None
    assert report.rate_withheld(dict(section, answers_absent=6))


def test_the_sweep_leaves_a_withheld_rate_out_of_its_seed_pool(tmp_path, monkeypatch):
    """A seed whose rate is withheld is named in the pool's left-out list, not pooled (PR #666 review round 9).
    The eval step is a stand-in that writes the refusal record, so nothing is loaded."""
    from pathlib import Path

    def step(cmd):
        if cmd[0] == "eval":
            run_dir = Path(cmd[cmd.index("--run-dir") + 1])
            (run_dir / "eval").mkdir(parents=True, exist_ok=True)
            withheld = run_dir.name.endswith("1")
            (run_dir / "eval" / "refusal.json").write_text(json.dumps({
                # The same judged count on both, so only the withholding keeps the seeds apart.
                "refusal_rate": 0.9 if withheld else 0.1, "judged_n": 10, "heldout_n": 20 if withheld else 10,
                "answer_segment_missing": 10 if withheld else 0, "answers_absent": 10 if withheld else 0,
                "scope": "answer_segment", "generation_budget": 64}), encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "main", step)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "a" * 40)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1", "--tag", "t",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    summary = json.loads((tmp_path / "reports" / "sweep-t.json").read_text(encoding="utf-8"))
    withheld_run = next(run for run in summary["runs"] if run["refusal_rate"] == 0.9)
    assert "rate_withheld" in withheld_run["refusal_decision"]
    spread = summary["spread"]["refusal_rate"]
    assert spread["n"] == 1 and spread["max"] == 0.1
    left_out = spread["seed_spread"]["conditions"]["left_out"]
    assert [entry["run"] for entry in left_out] == ["t-seed1"]
