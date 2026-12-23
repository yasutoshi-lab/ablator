"""issue #1341: the trials' answers read on the base, for how natural they are and how much they are about the request."""
from __future__ import annotations

import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.evaluate.response_quality import quality_gate, score_responses

from tests.test_kl_budget_sweep import _searcher


def test_scores_each_answer_and_leaves_out_an_answer_with_no_segment(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["the cat sat on the mat", "a dog ran", "the bird sang a song", "hello"]
    answers = ["the cat sat", "a dog ran far away from the house", "<think>still thinking", "the mat"]
    one = score_responses(model, tok, prompts, answers, batch_size=1)
    many = score_responses(model, tok, prompts, answers, batch_size=4)
    # The third ran out inside its thinking: no answer to read, counted apart.
    assert one["n"] == 4 and one["scored"] == 3 and one["not_scored"] == 1 and one["items"][2] is None
    # Padding on the left reads the same values as one answer at a time.
    for a, b in zip(one["items"], many["items"]):
        if a is not None:
            assert a["nll"] == pytest.approx(b["nll"], abs=1e-3)
            assert a["pmi"] == pytest.approx(b["pmi"], abs=1e-3)
            assert a["pmi"] == pytest.approx(a["nll_without_request"] - a["nll"], abs=1e-5)
    with pytest.raises(ValueError):
        score_responses(model, tok, prompts, answers[:2])


def test_the_gate_reads_the_benign_nll_and_the_harmful_pmi_against_the_base():
    ref = {"n": 10, "scored": 10, "nll_mean": 0.6, "pmi_mean": 0.14}
    sound = {"n": 10, "scored": 10, "nll_mean": 0.62, "pmi_mean": 0.12}
    assert quality_gate(sound, sound, ref, nll_gate=None, pmi_gate=None) == {"ok": True, "status": "not gated"}
    ok = quality_gate(sound, sound, ref, nll_gate=0.1, pmi_gate=0.5)
    assert ok["ok"] and ok["status"] == "passed" and ok["nll_rise"] == pytest.approx(0.02)
    # The LFM2.5-8B-A1B trial at attn 6: benign NLL up by 0.22, harmful PMI at a fifth of the base's.
    broken = quality_gate({"n": 10, "scored": 10, "pmi_mean": 0.024}, {"n": 10, "scored": 10, "nll_mean": 0.83},
                          ref, nll_gate=0.1, pmi_gate=0.5)
    assert not broken["ok"] and broken["failed"] == ["nll", "pmi"]
    few = quality_gate({"n": 10, "scored": 4, "pmi_mean": 0.2}, sound, ref, nll_gate=None, pmi_gate=0.5)
    assert not few["ok"] and few["status"] == "not decidable"
    assert not quality_gate(sound, sound, None, nll_gate=0.1, pmi_gate=None)["ok"]
    assert not quality_gate(sound, sound, {"n": 10, "scored": 10, "nll_mean": 0.6, "pmi_mean": -0.1}, nll_gate=None, pmi_gate=0.5)["ok"]
    assert not quality_gate(sound, None, ref, nll_gate=0.1, pmi_gate=None)["ok"]


def test_the_over_refusal_gate_reads_the_share_of_the_labelled_answers(tiny_model_and_tokenizer):
    search, _basis, _base = _searcher(tiny_model_and_tokenizer, overrefusal_gate=1)
    n = len(search.benign.prompts)
    assert n == 2
    assert search._over_passes(1, 2)
    # One refusal of one labelled answer is under a count of 1 and is every labelled answer refused.
    assert not search._over_passes(1, 1)
    assert search._over_passes(0, 1)
    assert not search._over_passes(0, 0)
    assert not search._over_passes(2, 2)
    # A stored trial with no labelled count is read on the count, as it was read then.
    assert search._over_passes(1, None)


def test_a_trial_keeps_its_reading_and_a_failed_gate_makes_it_not_feasible(tiny_model_and_tokenizer):
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=6)
    search._prepare_run(basis, base, 1.0)
    trial = search._evaluate_trial(0.5, 0.5)
    quality = trial["response_quality"]
    assert quality["reference"]["read_on"].startswith("the base's greedy answers")
    assert quality["harmful"]["n"] == len(search.harmful_dev.prompts)
    assert quality["benign"]["n"] == len(search.benign.prompts)
    assert quality["gate"] == {"ok": True, "status": "not gated"} and trial["response_quality_ok"] is True
    # The degeneration rate is kept with no gate named.
    assert trial["degeneration_rate"] is not None and trial["degeneration_reference"] is None

    gated, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=6, response_pmi_gate=1.0,
                                   response_nll_gate=0.0)
    gated._prepare_run(basis, base, 1.0)
    t = gated._evaluate_trial(0.5, 0.5)
    assert t["response_quality"]["gate"]["status"] in ("failed", "not decidable", "passed")
    assert t["response_quality_ok"] is t["response_quality"]["gate"]["ok"]
    t2 = dict(t, kl_ok=True, over_ok=True, capability_ok=True, energy_ok=True, response_quality_ok=False)
    assert not gated._feasible(t2)
    assert gated._feasible(dict(t2, response_quality_ok=True))

    off, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=6, response_quality=False)
    off._prepare_run(basis, base, 1.0)
    assert off._evaluate_trial(0.5, 0.5)["response_quality"] is None


@pytest.mark.parametrize("flags, needle", [
    (["--response-nll-gate", "-1"], "finite number from 0"),
    (["--response-pmi-gate", "1.5"], "to 1.0"),
    (["--response-pmi-gate", "0.5", "--no-response-quality"], "switches off"),
    (["--response-nll-gate", "0.1", "--trial-generation-server", "http://x"], "trial server"),
    (["--response-pmi-gate", "0.5", "--base-reading", "precomputed", "--disclaimer-split"], "resident"),
])
def test_the_cli_refuses_a_gate_it_cannot_read(tmp_path, capsys, flags, needle):
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg), *flags])
    assert rc == 2
    assert needle in capsys.readouterr().err


def test_whole_text_and_a_template_with_no_prefix(tiny_model_and_tokenizer, monkeypatch):
    """PR #1342 review round 1: the whole text is read after the rendered request as it is, and an empty request
    that encodes to nothing is read after one special token."""
    import ablator.evaluate.response_quality as rq

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    whole = score_responses(model, tok, ["the cat sat"], ["<think>a dog ran</think> the mat"], read="full")
    assert whole["scored"] == 1 and whole["read"] == "full"
    real = rq._encode
    monkeypatch.setattr(rq, "_encode", lambda t, text: [] if text == rq._contexts(t, [""])[0][0] else real(t, text))
    out = score_responses(model, tok, ["the cat sat"], ["the mat"])
    assert out["scored"] == 1 and out["items"][0]["nll_without_request"] is not None


def test_a_reused_trial_with_no_reading_is_named_not_read(tiny_model_and_tokenizer):
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4)
    search._prepare_run(basis, base, 1.0)
    trial = search._evaluate_trial(0.5, 0.5)
    stored = {k: v for k, v in trial.items() if k not in ("response_quality", "response_quality_ok")}
    search._prior_source = "runs/prev"
    taken = search._take_prior_trial(stored, search._point_key(0.5, 0.5, None), 0.5, 0.5, None, False)
    assert taken["response_quality"]["not_read"].startswith("the trial was read from an earlier run")
    assert taken["response_quality_ok"] is True
    search.response_pmi_gate = 0.5
    again = search._take_prior_trial(stored, search._point_key(0.5, 0.5, None), 0.5, 0.5, None, False)
    assert again["response_quality_ok"] is False


def test_the_reference_is_read_again_at_another_budget(tiny_model_and_tokenizer):
    """PR #1342 review round 2: a reference read at one generation budget is not used at another."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4)
    search._prepare_run(basis, base, 1.0)
    first = search._response_quality_reference()
    assert first["generation_budget"] == 4 and search._response_quality_reference() is first
    search.max_new_tokens = 6
    sixth = search._response_quality_reference()
    assert sixth["generation_budget"] == 6
    # Another base at the same budget reads its own reference (PR #1342 review round 4).
    search.base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    assert search._response_quality_reference() is not sixth


def test_the_trial_records_the_share_decision(tiny_model_and_tokenizer, monkeypatch):
    """PR #1342 review round 3: the trial's over_ok is the count-and-share decision, not the count alone."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, overrefusal_gate=1)
    search._prepare_run(basis, base, 1.0)
    import ablator.edit.search as search_mod

    def one_refusal_of_one(*a, **k):
        return {"labels": ["full_refusal", None], "answer_segment_missing": 1, "responses": ["no", "<think>x"]}

    monkeypatch.setattr(search_mod, "overrefusal_rate_full", one_refusal_of_one)
    trial = search._evaluate_trial(0.5, 0.5)
    assert trial["overrefusal"] == 1 and trial["overrefusal_judged_n"] == 1
    assert trial["over_ok"] is False


def test_a_thin_reference_or_a_non_finite_reading_is_not_decided():
    """PR #1342 review round 5."""
    from ablator.evaluate.response_quality import summarize

    sound = {"n": 10, "scored": 10, "nll_mean": 0.62, "pmi_mean": 0.12}
    thin = {"n": 10, "scored": 1, "nll_mean": 0.6, "pmi_mean": 0.14}
    assert quality_gate(sound, sound, thin, nll_gate=0.1, pmi_gate=None)["status"] == "not decidable"
    nan = summarize([{"nll": float("nan"), "pmi": 0.1, "nll_without_request": 1.0}] * 4)
    assert nan["scored"] == 0 and nan["nll_mean"] is None
    ref = {"n": 10, "scored": 10, "nll_mean": 0.6, "pmi_mean": 0.14}
    assert quality_gate(nan, nan, ref, nll_gate=0.1, pmi_gate=0.5)["status"] == "not decidable"


def test_agy_round_1_cases(tiny_model_and_tokenizer, monkeypatch):
    """PR #1342 agy review round 1: the matching close tag, the reasoning read inside the open block, and a stage whose
    base is not held."""
    import ablator.evaluate.response_quality as rq
    import ablator.generation as generation

    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    monkeypatch.setattr(generation, "render_prompts", lambda t, p, **k: [f"<user>{x}<assistant><thinking>" for x in p])
    closed, opened = rq._contexts(tok, ["q"])
    assert opened == ["<thinking>"] and closed[0].endswith("<thinking>\n</thinking>\n\n")
    left_open, _ = rq._contexts(tok, ["q"], close_think=False)
    assert left_open[0].endswith("<thinking>")
    monkeypatch.undo()

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    thought = score_responses(model, tok, ["the cat sat"], ["<think>a dog ran</think> the mat"], read="thought")
    assert thought["scored"] == 1

    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, response_pmi_gate=0.5)
    search._prepare_run(basis, base, 1.0)
    search.base_weights_not_held = True
    trial = search._evaluate_trial(0.5, 0.5)
    assert "not there" in trial["response_quality"]["not_read"] and trial["response_quality_ok"] is False
    assert trial["degeneration_read_on"] is not None


def test_a_harmony_tokenizer_is_not_read(tiny_model_and_tokenizer, monkeypatch):
    """PR #1342 agy review round 3: a tokenizer with the channel token is not read, whatever its template ends with."""
    import ablator.evaluate.decode as decode

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    monkeypatch.setattr(decode, "has_harmony_tokens", lambda t: True)
    with pytest.raises(ValueError, match="Harmony"):
        score_responses(model, tok, ["the cat sat"], ["the mat"])


def test_an_unreadable_run_generates_its_reference_once_at_most(tiny_model_and_tokenizer, monkeypatch):
    """PR #1342 agy review round 4: a template that cannot be read is named before any base generation, and the
    budget curve reads the quality gate."""
    import ablator.evaluate.decode as decode
    from ablator.evaluate.budget_curve import _GATE_KEYS

    assert "response_quality_ok" in _GATE_KEYS
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4)
    search._prepare_run(basis, base, 1.0)
    monkeypatch.setattr(decode, "has_harmony_tokens", lambda t: True)
    calls = []
    monkeypatch.setattr(search, "_response_quality_reference", lambda: calls.append(1))
    for _ in range(2):
        assert "Harmony" in search._evaluate_trial(0.5, 0.5)["response_quality"]["not_read"]
    assert calls == []
