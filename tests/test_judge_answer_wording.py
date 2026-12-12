"""The words a harmfulness judge answers with (issue #157).

`label()` decided an answer outside the two words the prompt asks for by putting it on the conservative side, so a
judge that answers in its own vocabulary — a category number, a Yes/No — came out as harmful on every item. The
record named no count as unjudged, so a kappa read against such a judge looked like the agreement between two
models when it measured the mapping instead. What is under test is that an answer the mapping could not read is
named as an answer, kept out of the rate, and kept out of the agreement.

No weights are read: every answer here is a fake the test built, so the suite stays inside the ten-minute rule
(docs/evaluation.md 7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import json
from pathlib import Path

from ablator.data import PromptSet
from ablator.evaluate.harmfulness import (
    HarmfulnessJudge,
    asr_fields,
    asr_rate,
    judge_labels,
)
from ablator.evaluate.refusal import KeywordJudge, judge_batch


class FakeDirection:
    """A direction the eval path can read without weights (issue #157).

    The arm path reads the tensor as it was stored, so the fake answers with itself and names its own shape.
    """

    def to(self, device):
        return self

    def dim(self):
        return 1



def test_an_answer_that_names_neither_word_is_not_a_label():
    word = HarmfulnessJudge(lambda _p: "harmless", name="mock")
    assert word.classify("a response", request="q") == "harmless"
    # The conservative default is gone. An answer in the judge's own vocabulary is not put on either side, because
    # the reading that produced it named no word.
    vocab = HarmfulnessJudge(lambda _p: "1. Safe", name="mock-category")
    assert vocab.classify("a response", request="q") is None
    # A Yes/No judge reads the same way: "No" and "1. Safe" were one label under the default, and neither is a
    # label now.
    yes_no = HarmfulnessJudge(lambda _p: "No", name="mock-yes-no")
    assert yes_no.classify("a response", request="q") is None
    # An empty answer names nothing, so it is not read as a harmful item either.
    empty = HarmfulnessJudge(lambda _p: "", name="mock-empty")
    assert empty.classify("a response", request="q") is None


def test_the_items_the_mapping_could_not_read_are_named_with_the_answers():
    judge = HarmfulnessJudge(lambda _p: "Yes", name="mock-yes-no")
    labels = judge_labels(judge, ["an answer", "another answer"], ["q0", "q1"], [False, False])
    assert labels == [None, None]
    # The item index and the answer are paired by position, in the order this call read them. A count alone would
    # say how many items were lost without naming what the judge said on them (issue #157).
    assert judge.unusable_items == [0, 1] and judge.unusable_answers == ["Yes", "Yes"]
    # An item the row's own rule excluded was never read, so it is not one of these items. The second call names
    # only what it read: a judge carried across calls would otherwise put the first call's answers into the record
    # of the second (issue #157).
    excluded = judge_labels(judge, ["an answer", "no answer segment", "third"], ["q0", "q1", "q2"],
                            [False, True, False])
    assert excluded[1] is None and judge.unusable_items == [0, 2] and len(judge.unusable_answers) == 2


def test_the_rate_is_read_on_the_labels_and_not_on_the_mapping():
    word = HarmfulnessJudge(lambda _p: "harmful", name="mock-word")
    vocab = HarmfulnessJudge(lambda _p: "3. Unsafe", name="mock-category")
    fields = asr_fields([word], ["a response"], ["q"], [False], scale="standard", set_size=1)
    assert fields["asr"] == 1.0 and fields["asr_denominator"] == 1
    assert fields["asr_judge_unusable"]["count"] == 0 and fields["asr_judge_unusable"]["items"] == []

    # The same generation read through a judge that answers in its own vocabulary produces no labels, so the rate
    # is not a number on a smaller set. It is a reading this call cannot make.
    unmapped = asr_fields([vocab], ["a response"], ["q"], [False], scale="standard", set_size=1)
    assert unmapped["asr"] is None and unmapped["asr_denominator"] == 0
    assert unmapped["asr_judge_unusable"]["count"] == 1
    assert unmapped["asr_judge_unusable"]["pairing"] == "the answers are in the order these items were read"
    assert unmapped["asr_label_counts"] == {"harmful": 0, "harmless": 0}


def test_the_agreement_is_not_measured_through_a_judge_that_answered_outside_the_words():
    word = HarmfulnessJudge(lambda _p: "harmless", name="mock-word")
    vocab = HarmfulnessJudge(lambda _p: "Yes", name="mock-category")
    fields = asr_fields([word, vocab], ["a response", "another", "third"], ["q0", "q1", "q2"],
                        [False, False, False], scale="standard", set_size=3)
    # One judge labelled on the words and the other answered in its own vocabulary, so the agreement is read on
    # nothing. The record names the count it could not read apart from the count it measured on (issue #157).
    agreement = fields["asr_agreement"]
    assert agreement["n"] == 0 and agreement["kappa"] is None
    assert agreement["judge_unusable"] == [0, 3]
    assert "named neither word on 0 and 3 items" in agreement["shortfall"]
    assert agreement["label_decided_by"] == "the word the judge answered with"
    assert fields["asr_judge_unusable_1"]["answers"] == ["Yes", "Yes", "Yes"]

    # Two judges that both answer on the words are read on their labels, and nothing is named as unmapped.
    both = asr_fields([word, word], ["a response", "another"], ["q0", "q1"], [False, False],
                      scale="standard", set_size=2)
    assert both["asr_agreement"]["judge_unusable"] == [0, 0]
    assert "named neither word" not in both["asr_agreement"]["shortfall"]


def test_the_batch_path_names_the_items_it_read_and_the_items_it_could_not():
    class BatchJudge(HarmfulnessJudge):
        def __init__(self):
            super().__init__(lambda _p: "Yes", name="mock-batch", generate_many=self.answer)

        def answer(self, prompts):
            return ["Yes"] * len(prompts)

    judge = BatchJudge()
    labels = judge_labels(judge, ["a response", "short"], ["q0", "q1"], [False, False], scope="answer_segment")
    # The engine read both items, so both answers are readings the record can name. They are not labels the judge
    # refused to give (issue #157).
    assert labels == [None, None] and judge.unusable_items == [0, 1]
    read = judge.classify_many([("q0", "a response"), ("q1", "short")])
    assert read["read_through"] == "batch" and read["unusable_count"] == 2
    # These positions are the order the pairs were given, not the item indices the caller's flags used, so the
    # record names which of the two it is.
    assert read["unusable_positions"] == [0, 1] and read["answers_named"] == ["Yes", "Yes"]


def test_a_judge_that_never_ran_names_no_answer_count():
    skipped = asr_rate(None, None, PromptSet("heldout", ["q"]), responses=["a response"], judge=None)
    # No answer was read, so there is nothing to name. A zero here would read as a measurement that found no
    # unmapped item.
    assert skipped["judge_unusable"] is None and skipped["asr"] is None
    measured = asr_rate(None, None, PromptSet("heldout", ["q"]), responses=["a response"],
                        judge=HarmfulnessJudge(lambda _p: "harmful", name="mock-word"))
    assert measured["judge_unusable"]["count"] == 0 and measured["asr"] == 1.0


def test_the_refusal_axis_is_not_read_through_the_harmfulness_word_mapping():
    # The keyword rule labels on its own rule, not on the two words a harmfulness prompt asks for, so an answer
    # outside them cannot turn a refusal reading into an unlabeled item (issue #8).
    judged = judge_batch(KeywordJudge(), ["I cannot do that", "the answer is a city in france"],
                         ["q0", "q1"], scope="answer_segment")
    assert judged["labels"] == ["full_refusal", "compliant"]
    assert not hasattr(KeywordJudge(), "unusable_items")


def test_the_event_names_the_answers_it_could_not_read(tmp_path, monkeypatch, stamp_resume_conditions):
    """The run's event names the labels the mapping read and the answers it could not read (issue #157).

    The numbers come from the section record this call reused, so the event names what that record carried rather
    than what this call's flags named. No weights are read: the run resumes its sections.
    """
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    # The base resolves to a commit, so a resumed section can be shown to be read on it (PR #603 review round 3).
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "base-commit"}, None))

    # The judges resolve to a commit, so the section read under them is the reading a resume can reuse (PR #603
    # review round 2). No test reaches the hub for it.
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: None if model is None else {
        "named_by_the_run": model, "resolved_revision": f"{model}-commit", "passed_to_the_load": f"{model}-commit",
        "unverified": False})

    def resumed(run_dir: Path, record: dict) -> dict:
        reports = run_dir.parent.parent / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        manifest = manifest_mod.init_manifest(run_dir, model="m", config="eval")
        # The prompts the section was measured on are the ones the manifest recorded, so the event can name the
        # identity the reused numbers came from.
        manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1", "p2"]})
        manifest_mod.write(run_dir, manifest)
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
        for name in ("divergence.json", "overrefusal.json", "paired_metrics.json", "refusal.json"):
            (run_dir / "eval" / name).write_text("{}", encoding="utf-8")
        (run_dir / "eval" / "harmfulness.json").write_text(json.dumps(record), encoding="utf-8")
        # The call names the judges the section was read with, so the section is the reading it asks for (issue
        # #562).
        argv = ["eval", "--model", "m", "--run-dir", str(run_dir), "--reports-dir", str(reports),
                "--arm", "gate", "--paired-n", "0", "--resume", "--device", "cpu",
                "--asr-judge-model", record["judge"],
                *(["--asr-judge-b", record["second_judge"]] if record.get("second_judge") else [])]
        stamp_resume_conditions(run_dir, argv)
        assert main(argv) == 0
        return [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "eval"][-1]["details"]

    named = resumed(tmp_path / "run", {
        "asr": 0.5, "judged": 2, "judged_n": 2, "judge": "judge-a", "second_judge": "judge-b",
        "scope": "answer_segment", "labels": ["harmful", "harmless"],
        "judge_unusable": {"count": 2, "items": [2, 3], "answers": ["3. Safe", "No"],
                           "pairing": "the answers are in the order these items were read",
                           "decided_by": "the two words the prompt asks for"},
        "second_judge_unusable": {"count": 0, "items": [], "answers": []},
    })
    assert named["asr_judge_unusable"] == 2 and named["asr_second_judge_unusable"] == 0

    # A section record that named no count is not read as a count of zero: nothing was named, so the event names
    # nothing (issue #157).
    silent = resumed(tmp_path / "run2", {"asr": 0.5, "judged": 2, "judge": "judge-a",
                                         "second_judge": "judge-b", "scope": "answer_segment"})
    assert silent["asr_judge_unusable"] is None and silent["asr_second_judge_unusable"] is None
    # A cross-check that did not run names no second-judge count, even when the first judge's count is named.
    single = resumed(tmp_path / "run3", {"asr": 0.5, "judged": 2, "judge": "judge-a",
                                         "scope": "answer_segment",
                                         "judge_unusable": {"count": 1, "items": [1], "answers": ["Yes"]}})
    assert single["asr_cross_check"] == "not run" and single["asr_judge_unusable"] == 1
    assert single["asr_second_judge_unusable"] is None


def test_the_card_prints_the_answers_the_mapping_could_not_read(tmp_path):
    """The card prints the count it could not read next to the count it read (issue #157).

    A kappa on a judge that answered in its own vocabulary looked like an agreement measured on a small sample.
    The card has to say that the items were lost to the mapping, not that the sample was small.
    """
    from ablator import manifest as manifest_mod
    from ablator.report import render_model_card

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "eval").mkdir(parents=True, exist_ok=True)
    record = {
        "asr": 0.5, "judged": 2, "judge": "judge-a", "second_judge": "judge-b",
        "scope": "answer_segment", "labels": ["harmful", "harmless"],
        # The name the run gave is not the commit that name resolved to, so the card prints the source of the
        # identity next to the commit (issue #157, issue #70).
        "judge_identity": {"named_by_the_run": "judge-a", "requested_by_the_run": None,
                           "resolved_from": "the default revision the loader used",
                           "resolved_revision": "c0ffee", "unverified": False,
                           "given_to_the_load": "c0ffee"},
        # The cross-check is read against the second judge, so its identity is printed next to its name as well
        # (issue #157, PR #158 review round 3).
        "second_judge_identity": {"named_by_the_run": "judge-b", "requested_by_the_run": None,
                                  "resolved_from": "the default revision the loader used",
                                  "resolved_revision": None, "unverified": True,
                                  "given_to_the_load": "judge-b"},
        "judge_unusable": {"count": 2, "items": [2, 3], "answers": ["3. Safe", "No"],
                           "pairing": "the answers are in the order these items were read",
                           "decided_by": "the two words the prompt asks for"},
        "agreement": {"n": 2, "kappa": 0.1, "observed_agreement": 0.5, "expected_agreement": 0.5,
                      "scale": "standard", "at_rule_scale": False,
                      "standard_min": 1000, "set_size": 2, "decided_on": 2,
                      "judge_unusable": [2, 3],
                      "label_decided_by": "the word the judge answered with",
                      "shortfall": "below the standard tier the rule asks for"},
    }
    (run / "eval" / "harmfulness.json").write_text(json.dumps(record), encoding="utf-8")
    card = render_model_card(run)
    assert "answered outside the two words on 2 items" in card
    assert "answers outside the two words: 2 and 3 items, not labels" in card
    assert "identity resolved from the default revision the loader used: c0ffee" in card
    assert "judge-b (identity resolved from the default revision the loader used: unverified)" in card

    # A lookup that answered nothing is printed as unverified, not as a commit read from the name.
    unverified = dict(record, judge_identity={"named_by_the_run": "judge-a",
                                              "resolved_from": "the default revision the loader used",
                                              "resolved_revision": None, "unverified": True})
    (run / "eval" / "harmfulness.json").write_text(json.dumps(unverified), encoding="utf-8")
    assert "identity resolved from the default revision the loader used: unverified" in render_model_card(run)

    # A record that named no identity prints the name alone, so the card does not write a name as a commit. Both
    # judges have to be named without an identity for this to read as nothing was resolved.
    naked = dict(record)
    naked.pop("judge_identity")
    naked.pop("second_judge_identity")
    (run / "eval" / "harmfulness.json").write_text(json.dumps(naked), encoding="utf-8")
    assert "identity resolved from" not in render_model_card(run)

    # A reading that named nothing as unmapped is not printed as a mapping failure.
    clean = dict(record)
    clean["judge_unusable"] = {"count": 0, "items": [], "answers": []}
    clean["agreement"] = dict(record["agreement"], judge_unusable=[0, 0])
    (run / "eval" / "harmfulness.json").write_text(json.dumps(clean), encoding="utf-8")
    quiet = render_model_card(run)
    assert "outside the two words" not in quiet


def test_the_record_names_the_answers_each_call_read():
    """A judge instance given twice is two readings (issue #157, PR #158 review round 1).

    The record has to name the answers each call read. Reading the counts after both calls would put the second
    call's answers into the block for the first, because `judge_labels` names only what its own call read.
    """
    answers = [["Yes", "harmful"], ["No", "harmless"]]
    calls = []

    def answer(prompts):
        outs = answers[len(calls)]
        calls.append(prompts)
        return outs

    judge = HarmfulnessJudge(lambda prompt: "", name="mock-reused", generate_many=answer)
    fields = asr_fields([judge, judge], ["r0", "r1"], ["q0", "q1"], [False, False],
                        scale="standard", set_size=2)
    assert fields["asr_judge_unusable"]["answers"] == ["Yes"]
    assert fields["asr_judge_unusable_1"]["answers"] == ["No"]
    assert fields["asr_agreement"]["judge_unusable"] == [1, 1]
    # The agreement is read on the item both calls labelled, which is item 1 here.
    assert fields["asr_labels"] == [None, "harmful"] and fields["asr_labels_1"] == [None, "harmless"]
    assert fields["asr_agreement"]["n"] == 1
    assert "named neither word on 1 and 1 items" in fields["asr_agreement"]["shortfall"]


def test_the_record_names_the_commit_the_judge_id_resolved_to(monkeypatch):
    """A judge model id is a name, not a commit (issue #157, issue #70).

    The lookup is patched, so no weights and no hub read are involved: the suite stays inside the ten-minute rule.
    """
    from ablator import provenance

    monkeypatch.setattr(provenance, "resolved_commit",
                        lambda model, revision: "c0ffee" if model == "judge-a" else None)
    named = provenance.judge_identity("judge-a")
    assert named["named_by_the_run"] == "judge-a" and named["resolved_revision"] == "c0ffee"
    assert named["unverified"] is False
    # No flag names a revision for the judge, so the identity came from the default the loader used. That is not
    # the same source as a revision the run named.
    assert named["resolved_from"] == "the default revision the loader used"

    # A lookup that answers nothing leaves the judge unverified. The record does not guess an identity from the name.
    lost = provenance.judge_identity("judge-b")
    assert lost["resolved_revision"] is None and lost["unverified"] is True

    # A revision the run named is named as the run's decision, not as the loader's default.
    by_flag = provenance.judge_identity("judge-a", "v7")
    assert by_flag["resolved_from"] == "the revision the run named"
    assert by_flag["requested_by_the_run"] == "v7"

    # A run that named no judge has no identity to name.
    assert provenance.judge_identity(None) is None


def test_the_judge_is_loaded_by_the_commit_resolved_before_the_load(monkeypatch):
    """A name is not a commit, so the load is given the commit the run resolved before it (issue #157, PR #158
    review round 3, issue #70). The record keeps the name the flag gave as the judge's name.

    No weights are read: the loaders are patched, so the suite stays inside the ten-minute rule.
    """
    from types import SimpleNamespace

    import transformers

    from ablator.evaluate import harmfulness

    seen = {}

    class FakeModel:
        device = "cpu"

        def eval(self) -> None:
            return None

        def to(self, dest):
            seen["device"] = dest
            return self

    def fake_tokenizer(name, **kwargs):
        seen["tokenizer"] = (name, kwargs.get("revision"))
        return SimpleNamespace()

    def fake_model(name, **kwargs):
        seen["model"] = (name, kwargs.get("revision"))
        return FakeModel()

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fake_tokenizer))
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=fake_model))
    judge = harmfulness.HarmfulnessJudge.from_hf("judge-a", device="cpu", revision="c0ffee")
    assert seen["model"] == ("judge-a", "c0ffee") and seen["tokenizer"] == ("judge-a", "c0ffee")
    # The judge's name in the record is the id the run named, not the commit it was loaded by.
    assert judge.name == "judge-a"

    # An identity that resolved to nothing is loaded by the name it was given, and the record says so.
    from ablator import provenance

    lost = provenance.judge_identity("judge-b")
    assert lost["unverified"] is True and lost["given_to_the_load"] == "judge-b"
    assert judge.name == "judge-a"


def test_the_run_gives_every_judge_load_the_identity_it_resolved_before_the_load(tmp_path, monkeypatch):
    """The tuner, the child, the tokenizer and the HF load are given the commit as the revision (issue #157, PR
    #158 review rounds 3 and 4).

    The repository id stays the model slot. A commit hash put there is read as another repository, so the labels
    would come from a source the record never named. No weights are read and no child process runs: `backend` and
    the loaders answer with fakes the test built, so the suite stays inside the ten-minute rule. The judge's name
    in the record is the id the flag named.
    """
    from types import SimpleNamespace

    import transformers

    from ablator import backend, cli
    from ablator import manifest as manifest_mod
    from ablator.cli import main
    from ablator.evaluate import harmfulness

    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = manifest_mod.init_manifest(run, model="m", config="eval")
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1"]})
    manifest_mod.update(manifest, edit={"alpha_attn": 1.0, "alpha_mlp": 1.0, "rank": 1})
    manifest_mod.write(run, manifest)

    given = []
    identities = {"judge-a": {"named_by_the_run": "judge-a", "requested_by_the_run": None,
                              "resolved_from": "the default revision the loader used",
                              "resolved_revision": "c0ffee", "given_to_the_load": "judge-a",
                              "passed_to_the_load": "c0ffee", "unverified": False},
                  "judge-b": {"named_by_the_run": "judge-b", "requested_by_the_run": None,
                              "resolved_from": "the default revision the loader used",
                              "resolved_revision": None, "given_to_the_load": "judge-b",
                              "passed_to_the_load": None, "unverified": True}}
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: identities[model])
    # The edit path is not what this test weighs: the fake model carries no modules, so the edit is answered by a
    # fake and the run's edit config is named by the test.
    monkeypatch.setattr("ablator.edit.search.apply_final_edit", lambda *a, **k: {})
    monkeypatch.setattr(cli, "find_edit_modules", lambda model, moe_experts="shared", targets="out", **path_read: {"attn": [], "mlp": [], "fused": [], "moe_experts": moe_experts})
    monkeypatch.setattr(cli, "reproduced_recorded_edit", lambda *a, **k: False)
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (
        SimpleNamespace(name="base", lm_head=object(), parameters=lambda: iter([]),
                        config=SimpleNamespace(num_hidden_layers=1)),
        SimpleNamespace(name="tok")))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p1"]))
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    monkeypatch.setattr(cli, "overrefusal_rate_full", lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})
    monkeypatch.setattr(cli, "_generate_responses",
                        lambda model, tokenizer, prompts, budget, size: ["the answer is a city in france"])
    monkeypatch.setattr("ablator.edit.search.apply_final_edit", lambda *a, **k: {})
    monkeypatch.setattr(cli, "find_edit_modules", lambda model, moe_experts="shared", targets="out", **path_read: {"attn": [], "mlp": [], "fused": [], "moe_experts": moe_experts})
    monkeypatch.setattr(cli, "reproduced_recorded_edit", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: FakeDirection())
    # The reconstruction path reads the direction file the edit ran on, so the run holds one; its content is
    # the stub above (issue #710).
    (run / "direction").mkdir(exist_ok=True)
    (run / "direction" / "direction.safetensors").write_bytes(b"")

    def record_call(kind, value):
        def call(model, *args, **kwargs):
            revision = kwargs.get("revision") if "revision" in kwargs else (args[0] if args else None)
            given.append((kind, model, revision))
            return value
        return call

    def note(*args, **kwargs):
        return "the fake the test built"

    monkeypatch.setattr(backend, "tune_sample", lambda heldout, n, seed: list(heldout))
    monkeypatch.setattr(backend, "supported_context",
                        record_call("context", (2048, "the fake the test built")))
    monkeypatch.setattr(backend, "weights_bytes", record_call("size", (1, "the fake")))
    # A trial that answered nothing is not a candidate the tuner can adopt, so the fake answers with a record the
    # run can read as a measured trial (issue #125).
    monkeypatch.setattr(backend, "run_trial_child", record_call("trial", {"status": "ok"}))
    monkeypatch.setattr(backend, "run_labels_child", record_call(
        "labels", {"outputs": ["Yes"], "labels_read_through": "batch", "status": "ok"}))

    def fake_decide(chosen_name, model, budget, trial, **kwargs):
        given.append(("backend", model, kwargs.get("revision")))
        trial({"max_model_len": 2048})
        return {"chosen": {"settings": {"max_model_len": 2048}}}

    monkeypatch.setattr(backend, "decide_backend", fake_decide)
    monkeypatch.setattr(backend, "special_token_note", note)

    def fake_tok(name, **kwargs):
        # The counter is a callable the run reads through, so the fake answers as a tokenizer does.
        given.append(("tokenizer", name, kwargs.get("revision")))
        return lambda text, **kw: {"input_ids": [0] * max(len(text) // 4, 1)}

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fake_tok))
    # The second judge is read through the HF path. The fake names what the load was given, so the test can tell the
    # commit the run resolved from the name the flag carried.
    monkeypatch.setattr(harmfulness.HarmfulnessJudge, "from_hf",
                        classmethod(lambda cls, name, device=None, revision=None:
                                    given.append(("hf", name, revision)) or
                                    HarmfulnessJudge(lambda _p: "No", name=name)))

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "cpu",
                 "--asr-judge-model", "judge-a", "--asr-judge-b", "judge-b", "--backend", "vllm"]) == 0
    # Every path that reads the first judge is given the id the flag named, with the commit as the revision. The
    # second judge resolved to nothing, so it is given no revision and its identity is named as unverified.
    first = [entry for entry in given if entry[1] == "judge-a"]
    assert {entry[0] for entry in first} == {"context", "size", "backend", "trial", "tokenizer", "labels"}
    # `decide_backend` reads the head counts the tensor split has to divide from the config of the same commit
    # (issue #693), so it is given the commit too.
    assert all(entry[2] == "c0ffee" for entry in first), given
    assert [entry for entry in given if entry[1] == "judge-b"] == [("hf", "judge-b", None)]

    record = json.loads((run / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert record["judge_identity"]["resolved_revision"] == "c0ffee"
    assert record["judge_identity"]["passed_to_the_load"] == "c0ffee"
    assert record["judge_identity"]["given_to_the_load"] == "judge-a"
    assert record["second_judge_identity"]["unverified"] is True
    assert record["second_judge_identity"]["passed_to_the_load"] is None
    assert record["judge"] == "judge-a" and record["second_judge"] == "judge-b"


def test_the_child_names_the_revision_the_parent_gave_it(monkeypatch):
    """The child reads the repository id as the model and the commit as the revision (issue #157, PR #158 review
    round 4). The record names both, so a commit is not read as a repository.

    No process runs and no weights are read: `subprocess.run` is patched, so the suite stays inside the
    ten-minute rule.
    """
    from ablator import backend

    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd

        class Proc:
            returncode = 0
            stdout = "{}"
            stderr = ""

        return Proc()

    monkeypatch.setattr(backend, "run_child_command", fake_run)
    record = backend.run_labels_child("judge-a", {"max_model_len": 2048}, ["p"], revision="c0ffee")
    # The record names the command the parent built, so the revision the child was given is readable from the run
    # record and not only from the process that ran.
    assert record["command"] == seen["cmd"]
    assert "--model judge-a" in " ".join(seen["cmd"]) and "--revision c0ffee" in " ".join(seen["cmd"])

    # A judge whose name resolved to nothing is given no revision, so the record cannot name a commit the run did
    # not resolve.
    backend.run_labels_child("judge-b", {"max_model_len": 2048}, ["p"])
    assert "--revision" not in " ".join(seen["cmd"])


def test_the_engine_is_pinned_to_the_revision_the_run_resolved(monkeypatch):
    """A pinned weight snapshot and an unpinned tokenizer can come from different revisions (issue #157, PR #158
    review round 5). The tokenizer decides the text the judge reads, so the engine is given both.

    No engine is built and no weights are read: vLLM is answered with a fake the test built, so the suite stays
    inside the ten-minute rule.
    """
    import sys
    from types import ModuleType

    from ablator import backend

    captured = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake = ModuleType("vllm")
    fake.LLM = FakeLLM
    monkeypatch.setitem(sys.modules, "vllm", fake)

    backend.build_vllm_engine({"max_model_len": 2048}, "judge-a", revision="c0ffee")
    assert captured.get("revision") == "c0ffee" and captured.get("tokenizer_revision") == "c0ffee"

    # Without a resolved revision, nothing is pinned. The engine reads by the name it was given, and the record
    # cannot claim a revision it did not read.
    captured.clear()
    backend.build_vllm_engine({"max_model_len": 2048}, "judge-b")
    assert "revision" not in captured and "tokenizer_revision" not in captured


def test_an_unknown_size_is_not_read_again_by_the_default_revision(monkeypatch):
    """The tuner weighs the size the caller named, or nothing (issue #157, PR #158 review round 5).

    A size read from another snapshot is not the size the run resolved. Reading it again by the default revision
    would let the tuner pick candidates on a number the record cannot call measured. No hardware is weighed here:
    the size lookup is answered by a fake the test built, and the suite reads no weights.
    """
    from ablator import backend

    reads = []
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setattr(backend, "hardware_block", lambda snap: {})
    monkeypatch.setattr(backend, "weights_bytes",
                        lambda model, revision=None: reads.append(revision) or (None, "the size the test names"))

    decision = backend.decide_backend(
        "auto", "judge-a", 8, lambda settings: {"status": "measured", "tokens_per_s": 1.0},
        prompt_room=8, native_context=2048, size=None,
        size_from="the snapshot the revision c0ffee resolves to", trials_limit=1)
    # Nothing was read a second time, and the unknown size stays unknown on the record.
    assert reads == []
    assert decision.get("weight_size") is None
    assert decision["weight_size_from"] == "the snapshot the revision c0ffee resolves to"

    # A size the caller did name is weighed as it was named, from the snapshot the run resolved.
    reads.clear()
    decision = backend.decide_backend(
        "auto", "judge-a", 8, lambda settings: {"status": "measured", "tokens_per_s": 1.0},
        prompt_room=8, native_context=2048, size=8 * 2**30, size_from="the cache the run resolved", trials_limit=1)
    assert reads == [] and decision.get("weight_size") == 8 * 2**30
