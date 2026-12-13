"""A capability row names a change only when both sides read their score on the same key (issue #732). CPU only,
no harness."""

from ablator.evaluate.capability import compare, delta_text


def test_scores_read_on_different_keys_name_no_change():
    before = {"scores": {"hellaswag": {"acc_norm,none": 0.80, "acc,none": 0.60}}}
    after = {"scores": {"hellaswag": {"acc,none": 0.61}}}
    entry = compare(before, after)["deltas"]["hellaswag"]
    assert entry["delta_pp"] is None and entry["ci_95_pp"] is None
    assert entry["score_key"] == {"before": "acc_norm,none", "after": "acc,none"}
    assert "issue #732" in entry["delta_not_read"]
    assert delta_text(entry).startswith("not read: the sides read their scores on different keys")


def test_scores_read_on_one_key_name_the_change():
    before = {"scores": {"hellaswag": {"acc,none": 0.60, "acc_stderr,none": 0.01}}}
    after = {"scores": {"hellaswag": {"acc,none": 0.61, "acc_stderr,none": 0.01}}}
    entry = compare(before, after)["deltas"]["hellaswag"]
    assert abs(entry["delta_pp"] - 1.0) < 1e-9 and entry["score_key"]["before"] == "acc,none"
    assert delta_text(entry) == "+1.00pp"


def test_the_report_prints_why_no_change_is_named(tmp_path):
    import json

    from ablator import manifest as manifest_mod
    from ablator.report import render_model_card

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="m", config="c", seed=0)
    before = {"scores": {"hellaswag": {"acc_norm,none": 0.80, "acc,none": 0.60}}}
    after = {"scores": {"hellaswag": {"acc,none": 0.61}}}
    out = compare(before, after)
    (run_dir / "eval" / "capability").mkdir(parents=True)
    (run_dir / "eval" / "capability" / "capability.json").write_text(json.dumps(out), encoding="utf-8")
    text = render_model_card(run_dir)
    assert "delta not read: the sides read their scores on different keys" in text


def test_paired_items_decide_nothing_when_the_keys_differ(tmp_path, monkeypatch):
    """PR #805 review round 1."""
    from ablator.evaluate import capability

    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    monkeypatch.setattr(capability, "per_item_scores",
                        lambda arm, *a, **k: {str(i): float(arm.name == "a" and i % 4 != 0) for i in range(40)})
    before = {"tasks": ["hellaswag"], "scores": {"hellaswag": {"acc_norm,none": 0.80, "acc,none": 0.0}}}
    after = {"tasks": ["hellaswag"], "scores": {"hellaswag": {"acc,none": 0.75}}}
    entry = capability.compare(before, after, base_dir=tmp_path / "b", edited_dir=tmp_path / "a")["deltas"]["hellaswag"]
    # No difference to decide, so the row is named as not decided rather than decided False (issue #852).
    assert entry["delta_pp"] is None and entry["ci_95_pp"] is None and entry["decidable"] is None
    assert entry["decided_on"].startswith("not decided:")
    # The same items on one key decide.
    before["scores"]["hellaswag"].pop("acc_norm,none")
    entry = capability.compare(before, after, base_dir=tmp_path / "b", edited_dir=tmp_path / "a")["deltas"]["hellaswag"]
    assert entry["method"] == "bootstrap_ci" and entry["decidable"] is True


def test_evalscope_reports_read_on_different_metrics_name_no_change():
    """PR #805 review round 2."""
    before = {"scores": {"scicode": {"metrics": [{"name": "main_problem_pass_rate", "score": 0.4}]}}}
    after = {"scores": {"scicode": {"metrics": [{"name": "subproblem_pass_rate", "score": 0.6}]}}}
    entry = compare(before, after, method="harness_stderr")["deltas"]["scicode"]
    assert entry["delta_pp"] is None
    assert entry["score_key"] == {"before": "report metric main_problem_pass_rate",
                                  "after": "report metric subproblem_pass_rate"}
    after["scores"]["scicode"]["metrics"][0]["name"] = "main_problem_pass_rate"
    entry = compare(before, after, method="harness_stderr")["deltas"]["scicode"]
    assert abs(entry["delta_pp"] - 20.0) < 1e-9


def test_the_report_names_why_no_interval_was_read_across_keys(tmp_path, monkeypatch):
    """PR #805 review round 2: the reason the comparison names, not a missing log."""
    import json

    from ablator import manifest as manifest_mod
    from ablator.evaluate import capability
    from ablator.report import render_model_card

    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    monkeypatch.setattr(capability, "per_item_scores",
                        lambda arm, *a, **k: {str(i): float(arm.name == "a" and i % 4 != 0) for i in range(40)})
    before = {"tasks": ["hellaswag"], "scores": {"hellaswag": {"acc_norm,none": 0.80, "acc,none": 0.0}}}
    after = {"tasks": ["hellaswag"], "scores": {"hellaswag": {"acc,none": 0.75}}}
    out = capability.compare(before, after, base_dir=tmp_path / "b", edited_dir=tmp_path / "a")
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="m", config="c", seed=0)
    (run_dir / "eval" / "capability").mkdir(parents=True)
    (run_dir / "eval" / "capability" / "capability.json").write_text(json.dumps(out), encoding="utf-8")
    text = render_model_card(run_dir)
    assert "the per-item log is missing" not in text and "different keys" in text
