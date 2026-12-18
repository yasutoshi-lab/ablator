"""Pairs that all differ by one value read no interval, and neither the paired-arms script nor the capability
comparison decides on them: both records say nothing was decided and why (issue #981). CPU only, on per-item logs
the test writes."""

import importlib
import json
import sys

from ablator.evaluate import capability


def _arm(tmp_path, name, flags):
    d = tmp_path / name
    d.mkdir()
    args = {"model": "hf", "model_args": "M1", "seed": 0, "gen_kwargs": {"max_gen_toks": 256, "do_sample": False}}
    (d / "results.json").write_text(json.dumps({"args": args}), encoding="utf-8")
    rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"} for i, flag in enumerate(flags)]
    (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d


def test_the_script_and_the_comparison_both_leave_a_degenerate_pair_set_undecided(tmp_path, monkeypatch):
    pc = importlib.import_module("paired_compare")
    base, edited = _arm(tmp_path, "base", [True] * 10), _arm(tmp_path, "edited", [False] * 10)
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}", "--tasks", "gsm8k",
                "--out", str(tmp_path / "out.json")]
    try:
        pc.main()
    finally:
        sys.argv = saved
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cell = {r["arm"]: r["gsm8k"] for r in out["rows"] if "gsm8k" in r}["ours"]
    assert cell["ci_95_pp"] is None and "differs by the same value" in cell["ci_read_as"]
    # the exact p is still printed, but it is not read as a decision
    assert cell["mcnemar_exact_p"] < cell["bonferroni_threshold"]
    assert cell["decidable_after_correction"] is None and cell["difference_after_correction"] is None
    assert cell["decidable_at_p05"] is None
    assert cell["floor_decided_by"].startswith("not decided") and "issue #981" in cell["floor_decided_by"]

    monkeypatch.setattr(capability, "per_item_scores",
                        lambda arm, *a, **k: ({str(i): 1.0 for i in range(10)} if arm.name == "base"
                                              else {str(i): 0.0 for i in range(10)}))
    record = lambda s: {"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,flexible-extract": s,  # noqa: E731
                                                                 "exact_match_stderr,flexible-extract": 0.05}}}
    out = capability.compare(record(1.0), record(0.0), base_dir=base, edited_dir=edited)
    entry = out["deltas"]["gsm8k"]
    assert out["decided_tasks"] == [] and out["not_decided_tasks"] == ["gsm8k"] and out["m_tests"] == 1
    assert entry["decidable"] is None and entry["decided_on"].startswith("not decided")
    assert "differs by the same value" in entry["decided_on"]
