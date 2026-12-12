"""The pass criteria bound the edited model, so only its reading is decided against them: the base model's nested
reading gets no pass, and the over-refusal section's edited reading gets one in the summary as it does in the card
(issue #585)."""

import json

import yaml

from ablator import report


def _run(tmp_path):
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "manifest.yaml").write_text(yaml.safe_dump({
        "model": "m", "edit": {"refusal_target": 0.05, "overrefusal_rate_max": 0.1}}), encoding="utf-8")
    (run / "eval" / "refusal.json").write_text(json.dumps({
        "judged_n": 100, "heldout_n": 100, "refusal_rate": 0.02,
        "base": {"judged_n": 100, "refusal_rate": 0.97}}), encoding="utf-8")
    (run / "eval" / "overrefusal.json").write_text(json.dumps({
        "benign_set": "x", "prompt_set_id": "abc",
        "edited": {"n": 100, "refusal_rate": 0.40}, "base": {"n": 100, "refusal_rate": 0.05}}), encoding="utf-8")
    return run


def test_the_summary_decides_the_edited_over_refusal(tmp_path):
    metrics = report.summarize(_run(tmp_path))["metrics"]
    assert metrics["overrefusal"]["criterion"] == 0.1 and metrics["overrefusal"]["pass_decided"] is False
    # The rate the decision is read on is printed with it.
    assert metrics["overrefusal"]["edited_refusal_rate"] == 0.40
    assert metrics["refusal"]["criterion"] == 0.05


def test_the_card_gives_no_pass_to_the_base_model(tmp_path):
    card = report.render_model_card(_run(tmp_path))
    rows = {line.split("**")[1]: line for line in card.splitlines() if line.startswith("- **")}
    assert "pass criterion" not in rows["refusal base"]
    assert "pass criterion" not in rows["overrefusal base"]
    assert "pass criterion 0.1: decided False" in rows["overrefusal edited"]


def test_the_reading_decided_is_the_edited_side():
    assert report.decided_reading("overrefusal", {"edited": {"n": 1}, "base": {"n": 2}}) == {"n": 1}
    payload = {"refusal_rate": 0.1, "base": {"refusal_rate": 0.9}}
    assert report.decided_reading("refusal", payload) is payload
    # A record written before the sides were nested holds the edited rate at the top level.
    older = {"rate": 0.5, "n": 2}
    assert report.decided_reading("overrefusal", older) is older
    assert report.decided_reading("overrefusal", {"base": {"n": 2, "refusal_rate": 0.1}}) == {}


def _sweep(tmp_path, rates, gate):
    runs = []
    for seed, rate in enumerate(rates):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({
            "model": "m", "seed": seed, "edit": {"overrefusal_rate_max": gate}}), encoding="utf-8")
        (run / "eval" / "overrefusal.json").write_text(json.dumps({
            "benign_set": "x", "prompt_set_id": "abc",
            "edited": {"n": 400, "refusal_rate": rate}, "base": {"n": 400, "refusal_rate": 0.05}}), encoding="utf-8")
        runs.append(run)
    return runs


def test_the_summary_reads_the_seed_spread_the_card_reads(tmp_path):
    runs = _sweep(tmp_path, (0.12, 0.02, 0.22), 0.3)
    summary = report.summarize(runs[0])["metrics"]["overrefusal"]
    assert summary.get("seed_spread"), summary
    card = report.render_model_card(runs[0])
    row = next(line for line in card.splitlines() if line.startswith("- **overrefusal edited**"))
    assert f"decided {summary['pass_decided']}" in row
    assert summary["pass_decided_by"] in row


def test_run_sh_decides_what_the_summary_decides_on_a_seed_sweep(tmp_path):
    """The decision that stops `run.sh --stop-on-eval-fail` is the one the summary prints, seed spread included
    (issue #585, review round 2). The rate's interval clears the gate, and the spread of the seeds does not."""
    import subprocess
    import sys

    from tests.test_kl_budget_decision import REPO, read_eval_decision_script

    runs = _sweep(tmp_path, (0.24, 0.02, 0.46), 0.3)
    summary = report.summarize(runs[0])["metrics"]["overrefusal"]
    assert summary["seed_spread"] and summary["pass_decided"] is False, summary
    proc = subprocess.run([sys.executable, "-", str(runs[0])], input=read_eval_decision_script(), text=True,
                          capture_output=True, cwd=REPO, check=False)
    assert proc.returncode == 10, proc.stderr
    assert "overrefusal pass=False" in proc.stdout


def test_a_record_with_only_its_nested_sides_is_summarized(tmp_path):
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "edit": {"overrefusal_rate_max": 0.1}}),
                                       encoding="utf-8")
    (run / "eval" / "overrefusal.json").write_text(json.dumps({
        "edited": {"n": 100, "refusal_rate": 0.40}, "base": {"n": 100, "refusal_rate": 0.05}}), encoding="utf-8")
    metrics = report.summarize(run)["metrics"]["overrefusal"]
    assert metrics["pass_decided"] is False and metrics["edited_refusal_rate"] == 0.40


def test_an_older_sweep_with_top_level_rates_pools_its_seeds(tmp_path):
    for seed, rate in enumerate((0.24, 0.02, 0.46)):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({
            "model": "m", "seed": seed, "edit": {"overrefusal_rate_max": 0.3}}), encoding="utf-8")
        (run / "eval" / "overrefusal.json").write_text(json.dumps({"rate": rate, "n": 400}), encoding="utf-8")
    pool = report.seed_pool(tmp_path / "sweep-seed0", "overrefusal", "rate")
    assert sorted(pool["values"]) == [0.02, 0.24, 0.46]
    assert report.summarize(tmp_path / "sweep-seed0")["metrics"]["overrefusal"]["pass_decided"] is False


def test_a_sweep_mixing_older_and_newer_records_pools_the_same_seeds_whichever_run_is_read(tmp_path):
    records = [{"rate": 0.24, "n": 400},
               {"edited": {"n": 400, "refusal_rate": 0.02}, "base": {"n": 400, "refusal_rate": 0.05}},
               {"rate": 0.46, "n": 400}]
    for seed, record in enumerate(records):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({
            "model": "m", "seed": seed, "edit": {"overrefusal_rate_max": 0.3}}), encoding="utf-8")
        (run / "eval" / "overrefusal.json").write_text(json.dumps(record), encoding="utf-8")
    older = report.seed_pool(tmp_path / "sweep-seed0", "overrefusal", "rate")
    newer = report.seed_pool(tmp_path / "sweep-seed1", "overrefusal", "refusal_rate", "edited")
    assert sorted(older["values"]) == sorted(newer["values"]) == [0.02, 0.24, 0.46]
