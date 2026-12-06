"""issue #287: heal pairs the two sides on the prompts each evaluated, not on the judged count training moves."""
from ablator import heal


def _section(judged_n, n=100, rate=0.0):
    return {"judged_n": judged_n, "n": n, "refusal_rate": rate, "teacher_forced_divergence": 0.0,
            "degeneration": {"rate": 0.0}, "suite": "smoke", "judge_scope": "answer_segment",
            "max_new_tokens": 32, "heldout_pool": "heldout_en", "prompt_set_id": "same"}


def test_one_more_missing_segment_after_training_does_not_fail_the_pass():
    before = heal.normalize(_section(judged_n=98))
    after = heal.normalize(_section(judged_n=97))
    decision = heal.heal_pass(before, after)
    assert decision["passed"], decision["reasons"]
    # The floor still reads the judged denominators.
    assert decision["n"] == {"before": 98, "after": 97}
    assert decision["prompt_n"] == {"before": 100, "after": 100}


def test_different_prompt_counts_still_fail_the_pass():
    decision = heal.heal_pass(heal.normalize(_section(judged_n=98, n=100)),
                              heal.normalize(_section(judged_n=98, n=99)))
    assert not decision["passed"]
    assert any("different prompt counts (100 vs 99)" in r for r in decision["reasons"])


def test_a_judged_count_of_zero_is_not_read_as_the_prompt_count():
    decision = heal.heal_pass(heal.normalize(_section(judged_n=98)), heal.normalize(_section(judged_n=0)))
    assert decision["n"]["after"] == 0
    assert "one side was measured on nothing" in decision["reasons"]


def test_a_flat_result_keeps_its_own_prompt_count():
    """PR #355 review round 1: a result already in the flat shape names `prompt_n`, and its `n` is the judged count."""
    flat = heal.normalize(_section(judged_n=97))
    assert heal.normalize(flat)["prompt_n"] == 100 and heal.normalize(flat)["n"] == 97
    decision = heal.heal_pass(heal.normalize(_section(judged_n=100)), heal.normalize(flat))
    assert decision["passed"], decision["reasons"]
    # A flat result that names no prompt count is paired on its judged count, as before.
    older = {k: v for k, v in flat.items() if k != "prompt_n"}
    assert heal.normalize(older)["prompt_n"] is None


def test_a_run_read_from_the_sections_eval_writes_is_paired_on_its_held_out_count(tmp_path):
    """issue #378: eval writes the prompt count as `heldout_n` and no `n`, so the pairing reads that key."""
    import json

    manifest = {"events": [{"event": "eval", "details": {
        "suite": "smoke", "heldout_pool": "heldout_en", "heldout_sha": "abc",
        "generation_budget": 256, "judge_scope": "answer_segment"}}]}
    for name, judged, deg in (("before", 100, 0.2), ("after", 97, 0.01)):
        (tmp_path / name / "eval").mkdir(parents=True)
        # The keys the refusal section eval writes (`judged_n`, `heldout_n`), not a synthetic `n`.
        (tmp_path / name / "eval" / "refusal.json").write_text(json.dumps({
            "judged_n": judged, "heldout_n": 104, "refusal_rate": 0.02, "scope": "answer_segment",
            "generation_budget": 256, "prompt_set_id": "abc", "degeneration": {"count": 1, "rate": deg}}))
        (tmp_path / name / "eval" / "divergence.json").write_text(json.dumps(
            {"first_token_kl": 0.05, "teacher_forced_divergence": 1.0}))
    before = heal.compose_eval(tmp_path / "before", manifest)
    after = heal.load_eval(tmp_path / "after", manifest)
    assert (before["prompt_n"], after["prompt_n"]) == (104, 104)
    decision = heal.heal_pass(before, after)
    assert not any("different prompt counts" in r for r in decision["reasons"]), decision["reasons"]
    assert decision["n"] == {"before": 100, "after": 97}

    # Two runs that read different held-out sets still fail the pairing.
    (tmp_path / "after" / "eval" / "refusal.json").write_text(json.dumps({
        "judged_n": 97, "heldout_n": 103, "refusal_rate": 0.02, "scope": "answer_segment",
        "generation_budget": 256, "prompt_set_id": "abc", "degeneration": {"count": 1, "rate": 0.01}}))
    decision = heal.heal_pass(before, heal.load_eval(tmp_path / "after", manifest))
    assert any("different prompt counts (104 vs 103)" in r for r in decision["reasons"])
