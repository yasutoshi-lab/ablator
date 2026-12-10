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
        "model": "m", "edit": {"refusal_target": 0.05, "overrefusal_gate": 0.1}}), encoding="utf-8")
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


def test_the_summary_reads_the_seed_spread_the_card_reads(tmp_path):
    runs = []
    for seed, rate in ((0, 0.12), (1, 0.02), (2, 0.22)):
        run = tmp_path / f"sweep-seed{seed}"
        (run / "eval").mkdir(parents=True)
        (run / "manifest.yaml").write_text(yaml.safe_dump({
            "model": "m", "seed": seed, "edit": {"overrefusal_gate": 0.3}}), encoding="utf-8")
        (run / "eval" / "overrefusal.json").write_text(json.dumps({
            "benign_set": "x", "prompt_set_id": "abc",
            "edited": {"n": 400, "refusal_rate": rate}, "base": {"n": 400, "refusal_rate": 0.05}}), encoding="utf-8")
        runs.append(run)
    summary = report.summarize(runs[0])["metrics"]["overrefusal"]
    assert summary.get("seed_spread"), summary
    card = report.render_model_card(runs[0])
    row = next(line for line in card.splitlines() if line.startswith("- **overrefusal edited**"))
    assert f"decided {summary['pass_decided']}" in row
    assert summary["pass_decided_by"] in row
