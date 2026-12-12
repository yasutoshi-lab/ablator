"""A decision is read only on the tasks the run asked for, on the interval corrected for how many there are
(issue #692). Run on the CPU, no harness."""

from ablator.evaluate.capability import compare


def _record(scores, tasks):
    return {"tasks": tasks, "scores": {task: {"acc,none": score, "acc_stderr,none": se}
                                       for task, (score, se) in scores.items()}}


def test_only_the_tasks_the_run_asked_for_are_decided():
    before = _record({"mmlu": (0.60, 0.01), "mmlu_abstract_algebra": (0.50, 0.01)}, ["mmlu"])
    after = _record({"mmlu": (0.40, 0.01), "mmlu_abstract_algebra": (0.20, 0.01)}, ["mmlu"])
    out = compare(before, after)
    assert out["m_tests"] == 1 and out["decided_tasks"] == ["mmlu"]
    assert out["deltas"]["mmlu"]["decidable"] is True
    sub = out["deltas"]["mmlu_abstract_algebra"]
    assert sub["decidable"] is None and "not decided" in sub["decided_on"]
    # The value is still there to read.
    assert sub["delta_pp"] < 0 and sub["ci_95_pp"]


def test_the_interval_widens_with_the_count_of_tasks_decided_on():
    one = compare(_record({"a": (0.60, 0.02)}, ["a"]), _record({"a": (0.52, 0.02)}, ["a"]))
    names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    many = compare(_record({n: (0.60, 0.02) for n in names}, names), _record({n: (0.52, 0.02) for n in names}, names))
    lo1, hi1 = one["deltas"]["a"]["ci_corrected_pp"]
    lo10, hi10 = many["deltas"]["a"]["ci_corrected_pp"]
    assert many["m_tests"] == 10 and (hi10 - lo10) > (hi1 - lo1)
    # The 95% interval printed beside it is the same in both.
    assert one["deltas"]["a"]["ci_95_pp"] == many["deltas"]["a"]["ci_95_pp"]
    # A gap of 8pp on stderrs of 2pp: decided at one task, not at ten (1.96*4 = 7.84; 2.81*4 = 11.2).
    assert one["deltas"]["a"]["decidable"] is True and many["deltas"]["a"]["decidable"] is False


def test_a_task_pattern_the_run_asked_for_decides_the_tasks_it_expanded_to():
    """PR #761 review round 1."""
    before = _record({"mmlu_a": (0.60, 0.01), "mmlu_b": (0.60, 0.01), "gsm8k": (0.5, 0.01)}, ["mmlu_*"])
    after = _record({"mmlu_a": (0.40, 0.01), "mmlu_b": (0.40, 0.01), "gsm8k": (0.3, 0.01)}, ["mmlu_*"])
    out = compare(before, after)
    assert out["decided_tasks"] == ["mmlu_a", "mmlu_b"] and out["m_tests"] == 2
    assert out["deltas"]["gsm8k"]["decidable"] is None


def test_the_report_prints_the_interval_the_decision_was_read_on():
    from ablator.report import capability_decision_text

    out = compare(_record({"a": (0.60, 0.02), "b": (0.6, 0.02)}, ["a", "b"]),
                  _record({"a": (0.52, 0.02), "b": (0.6, 0.02)}, ["a", "b"]))
    text = capability_decision_text(out["deltas"]["a"], out["m_tests"])
    assert "alpha 0.05/2" in text and "decided False on the interval" in text


def test_an_empty_task_list_decides_every_scored_row():
    """PR #761 review round 2."""
    out = compare(_record({"a": (0.60, 0.01)}, []), _record({"a": (0.40, 0.01)}, []))
    assert out["decided_tasks"] == ["a"] and out["deltas"]["a"]["decidable"] is True


def test_the_corrected_bootstrap_reads_enough_resamples_for_its_tails(tmp_path, monkeypatch):
    """PR #761 review round 2."""
    from ablator.evaluate import capability as cap

    names = [f"t{i}" for i in range(cap.BOOTSTRAP_CORRECTED_MAX_TESTS)]
    before = _record({n: (0.6, 0.01) for n in names}, names)
    after = _record({n: (0.5, 0.01) for n in names}, names)
    # The pairs differ by more than one value, so the bootstrap reads a spread (issue #730).
    monkeypatch.setattr(cap, "per_item_scores",
                        lambda run_dir, task, *a: {str(i): (float(i % 4 != 0) if run_dir.name == "a" else 0.0)
                                                   for i in range(20)})
    monkeypatch.setattr(cap, "item_entries", lambda *a, **k: {})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    out = cap.compare(before, after, base_dir=tmp_path / "b", edited_dir=tmp_path / "a", n_resamples=50)
    entry = out["deltas"]["t0"]
    assert entry["ci_corrected_pp"]
    assert entry["method"] == "bootstrap_ci"
    assert entry["n_resamples_corrected"] * 0.05 / len(names) / 2 >= 10


def test_the_counts_bootstrap_reads_the_interval_the_item_bootstrap_reads():
    """PR #761 review round 3: drawing counts over the distinct values is the same resample as drawing items."""
    import random

    from ablator.evaluate.stats import bootstrap_ci, bootstrap_ci_by_counts

    rng = random.Random(1)
    diffs = [rng.choice([-1.0, 0.0, 0.0, 1.0]) for _ in range(400)]
    by_items = bootstrap_ci(diffs, 0, 4000)
    by_counts = bootstrap_ci_by_counts(diffs, 0, 4000)
    assert abs(by_items[0] - by_counts[0]) < 0.02 and abs(by_items[1] - by_counts[1]) < 0.02
    # The draw is a count per distinct value, so a corrected tail read on many resamples of a large item set holds
    # one number per value per resample, not one per item.
    lo, hi = bootstrap_ci_by_counts([rng.choice([-1.0, 0.0, 1.0]) for _ in range(14000)], 0, 400_000,
                                    alpha=0.05 / 100)
    assert lo < hi


def test_one_task_decided_on_reads_the_printed_95_interval(tmp_path, monkeypatch):
    """PR #761 review round 4."""
    from ablator.evaluate import capability as cap

    monkeypatch.setattr(cap, "per_item_scores",
                        lambda run_dir, task, *a: {str(i): float((i % 3 == 0) == (run_dir.name == "a"))
                                                   for i in range(30)})
    monkeypatch.setattr(cap, "item_entries", lambda *a, **k: {})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    out = cap.compare(_record({"t": (0.6, 0.01)}, ["t"]), _record({"t": (0.5, 0.01)}, ["t"]),
                      base_dir=tmp_path / "b", edited_dir=tmp_path / "a")
    entry = out["deltas"]["t"]
    import pytest

    assert entry["ci_corrected_pp"] == pytest.approx(entry["ci_95_pp"], abs=1e-4)


def test_a_negative_seed_reads_a_corrected_bootstrap():
    """PR #761 review round 5."""
    from ablator.evaluate.stats import bootstrap_ci_by_counts

    assert bootstrap_ci_by_counts([-1.0, 0.0, 1.0, 1.0], -3, 1000, alpha=0.01) is not None


def test_past_the_bootstrap_limit_a_row_is_not_decided_on_its_items(tmp_path, monkeypatch):
    """PR #761 review round 5."""
    from ablator.evaluate import capability as cap

    names = [f"t{i}" for i in range(cap.BOOTSTRAP_CORRECTED_MAX_TESTS + 1)]
    monkeypatch.setattr(cap, "per_item_scores",
                        lambda run_dir, task, *a: {str(i): float((i % 3 == 0) == (run_dir.name == "a"))
                                                   for i in range(30)})
    monkeypatch.setattr(cap, "item_entries", lambda *a, **k: {})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    out = cap.compare(_record({n: (0.6, 0.01) for n in names}, names), _record({n: (0.5, 0.01) for n in names}, names),
                      base_dir=tmp_path / "b", edited_dir=tmp_path / "a")
    entry = out["deltas"]["t0"]
    assert entry["decidable"] is None and "not decided" in entry["decided_on"]
    assert entry["ci_95_pp"]


def test_the_decision_reads_the_unrounded_interval():
    """PR #761 review round 7: a bound just above zero is not rounded onto it."""
    from statistics import NormalDist

    se = 0.01
    # The lower bound sits 1e-7 pp above zero, under the four places the interval is reported to.
    gap = NormalDist().inv_cdf(0.975) * 2 * se + 1e-9
    out = compare(_record({"a": (0.5, se)}, ["a"]), _record({"a": (0.5 + gap, se)}, ["a"]))
    assert out["deltas"]["a"]["decidable"] is True
    # The record holds the bound the decision read (PR #761 review round 9).
    assert out["deltas"]["a"]["ci_corrected_pp"][0] > 0


def test_a_bound_just_past_zero_is_printed_with_its_sign():
    """PR #761 review round 8."""
    from ablator.report import capability_decision_text

    text = capability_decision_text({"decidable": True, "ci_corrected_pp": [0.0001, 4.2], "decided_on": "x"}, 2)
    assert "[+0.0001, +4.2]" in text
