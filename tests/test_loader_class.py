"""The class the load resolved, kept apart from the class the caller named (issue #153).

`AutoModelForCausalLM` answered `Qwen3_5Model` for `qwen3_5` on transformers 5.19.0, and that object has no output
head: the generation path reads logits, so a run on it read nothing. A record that names the class the caller asked
for would call a generation a measurement, so the record names what the load resolved, who answered that name, and
which sections it read nothing on.

No weights are read: the loaders are patched, so the suite stays inside the 10 分 rule (docs/evaluation.md 7-C-1,
issues #94 and #128). Every class name below is the test's own fake answering for itself; the environment's mapping
answer is a different reading and is not claimed here.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from ablator import backend, cli, heal, provenance, report
from ablator import manifest as manifest_mod
from ablator.cli import main
from ablator.evaluate import harmfulness
from ablator.evaluate import paired as paired_mod
from ablator.retention import SECTION_FILES


class HeadlessModel:
    """A load that resolved a base model class: no head, so no logits (issue #153)."""


class AutoModelForCausalLM(HeadlessModel):
    """A fake whose own name is the class the caller asked for, so the record can tell the two apart."""

    def __init__(self):
        self.lm_head = object()


class EmbeddingHead(HeadlessModel):
    """A fake with no `lm_head` attribute but an output-embedding reader, which can still produce logits."""

    def get_output_embeddings(self):
        return object()


class InheritedReader(HeadlessModel):
    """A fake that answers nothing from the method it inherits, so it has no head to read logits from."""

    def get_output_embeddings(self):
        return None


def test_the_record_names_the_class_the_load_resolved_and_who_answered_it():
    # The caller's class and the load's answer are two names. The record keeps both, and names the fake as the
    # source of the answer because this is the test's own object (issue #153).
    row = provenance.loader_record(HeadlessModel(), named_by="the fake the test built")
    assert row["requested_class"] == "AutoModelForCausalLM"
    assert row["resolved_class"] == "HeadlessModel"
    assert row["resolved_from"] == "the fake the test built"
    assert row["resolved_is_the_class_the_caller_named"] is False
    assert row["lm_head_named"] is False and row["logits_can_be_read"] is False
    assert "no output head" in row["reason"] and "cannot be written as a property of the model" in row["reason"]


def test_a_load_that_answered_the_named_class_is_recorded_as_the_callers_class():
    row = provenance.loader_record(AutoModelForCausalLM(), named_by="the fake the test built")
    assert row["resolved_class"] == "AutoModelForCausalLM"
    # Nothing was resolved against the request here, so the record names the caller's class as the source.
    assert row["resolved_from"] == "the class the caller named"
    assert row["resolved_is_the_class_the_caller_named"] is True
    assert row["reason"] is None


def test_a_head_named_on_another_attribute_still_reads_logits():
    row = provenance.loader_record(EmbeddingHead(), named_by="the fake the test built")
    assert row["lm_head_named"] is False and row["output_embedding_answered"] is True
    assert row["logits_can_be_read"] is True
    assert row["reason"] is None


def test_an_inherited_reader_that_answers_nothing_is_not_a_head():
    # A base model class inherits the method, so the name being there says nothing about logits. The record reads
    # what the model answers (issue #153, PR #155 review round 1).
    row = provenance.loader_record(InheritedReader(), named_by="the fake the test built")
    assert row["lm_head_named"] is False and row["output_embedding_answered"] is False
    assert row["logits_can_be_read"] is False
    assert "no output head" in row["reason"]


def test_a_load_that_resolved_no_class_records_no_class():
    # A model_type the mapping has no entry for answers nothing. The record says that instead of naming the class
    # the caller asked for as the one the run loaded (issue #153).
    row = provenance.unresolved_loader(named_by="the mapping the load asked for, which answered nothing because the "
                                                  "load raised",
                                      reason="no class was resolved: ValueError: not in the auto mapping")
    assert row["resolved_class"] is None
    assert row["logits_can_be_read"] is None and row["lm_head_named"] is None
    # Nothing was read from an object here, so the head fields name no answer. A `False` would read as a reading
    # that answered "no head" (issue #153, PR #155 review round 6).
    assert row["output_embedding_answered"] is None
    assert "no class was resolved" in row["reason"]


def test_eval_records_the_sections_as_unmeasured_when_the_load_resolved_a_headless_class(monkeypatch, capsys,
                                                                                           tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    manifest = manifest_mod.load(run)
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1", "p2"]})
    manifest_mod.write(run, manifest)
    (run / "artifacts").mkdir()
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        HeadlessModel(), SimpleNamespace(name="tok", encode=lambda text, **kw: [1])))
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kw: (HeadlessModel(), None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    # The class name the record prints came from the test's fake, not from the environment's mapping (issue #153).
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))

    # An earlier call's audit rows are still on disk. The record writes no rows of its own, so it names the file
    # as data this call did not read (issue #153, PR #155 review round 4).
    (run / "eval" / "paired").mkdir(parents=True)
    (run / "eval" / "paired" / "pairs.jsonl").write_text(json.dumps(
        {"prompt": "p", "base": "ok", "edited": "ok"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "ours", "--paired-n", "2", "--asr-judge-model", "judge", "--device", "auto"]) == 0

    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    loader = event["details"]["loader"]
    assert loader["base"]["resolved_class"] == "HeadlessModel"
    assert loader["base"]["resolved_from"] == "the fake the test built"
    assert loader["base"]["logits_can_be_read"] is False
    assert loader["base"]["lm_head_named"] is False and loader["base"]["output_embedding_answered"] is False
    for name in ("refusal", "divergence", "overrefusal", "harmfulness", "paired"):
        section = json.loads((run / "eval" / SECTION_FILES[name]).read_text(encoding="utf-8"))
        assert section["status"] == "unmeasured"
        assert "HeadlessModel" in section["unmeasured_reason"]
        assert "no logits were read" in section["unmeasured_reason"]
        # The record names the fake, so a rate here would be a property of a class this call never loaded.
        assert section["loader"]["base"]["resolved_from"] == "the fake the test built"
        if name == "paired":
            assert "an earlier call's data" in section["pairs_on_disk_not_written_by_this_call"]["reason"]

    # The line has to say which call wrote the record. A record read back from disk reports an earlier call's
    # decision, so a line that names no writer reads as this call's decision (issue #153, PR #155 review round 6).
    out = capsys.readouterr().out
    assert "refusal: unmeasured, recorded by this call" in out
    assert "divergence: unmeasured, recorded by this call" in out

    # A size the search could not run a trial on is not a measurement. The flag named 8, and the record says that
    # instead of naming a trial the headless class could not run (issue #153).
    gen = event["details"]["batch_search"]["generation"]
    assert gen["measured"] is False and gen["read_from"] == "the flag named 8"
    assert "no logits were read" in gen["reason"]
    assert event["details"]["refusal_rate"] is None


def test_a_resumed_section_keeps_the_reading_an_earlier_call_produced(monkeypatch, tmp_path, resume_conditions):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    manifest = manifest_mod.load(run)
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1", "p2"]})
    manifest_mod.write(run, manifest)
    (run / "artifacts").mkdir()
    eval_dir = run / "eval"
    eval_dir.mkdir()
    argv = ["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
            "--arm", "ours", "--paired-n", "0", "--resume", "--device", "auto"]
    # The refusal record an earlier call measured on a class that could produce logits. This call cannot rename it.
    # A measured record as the call that read it wrote it, so the print path reads the fields a real record
    # carries: the rate, the count it was decided on, and the budget that produced the responses it judged.
    (eval_dir / "refusal.json").write_text(json.dumps({
        "status": "measured", "scope": "answer_segment", "refusal_rate": 0.1, "judged_n": 2, "heldout_n": 2,
        "answer_segment_missing": 0, "whole_text_refusal_rate": 0.1, "generation_budget": 64,
        "budget_recommended": None, "budget_settled": True,
        "resume_conditions": resume_conditions(argv, "refusal")}, ensure_ascii=False), encoding="utf-8")
    # The base resolves to a commit, so a resumed section can be shown to be read on it (PR #603 review round 3).
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "base-commit"}, None))
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        HeadlessModel(), SimpleNamespace(name="tok")))
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kw: (HeadlessModel(), None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))

    assert main(argv) == 0

    refusal = json.loads((eval_dir / "refusal.json").read_text(encoding="utf-8"))
    assert refusal["status"] == "measured" and refusal["refusal_rate"] == 0.1
    assert "unmeasured_reason" not in refusal
    divergence = json.loads((eval_dir / "divergence.json").read_text(encoding="utf-8"))
    assert divergence["status"] == "unmeasured"
    assert "HeadlessModel" in divergence["unmeasured_reason"]
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    # The measured record was read; the unmeasured one was written by this call. A record that names itself
    # unmeasured is not a result to carry forward, so the resume path does not read it (issue #153, PR #155 review
    # round 1).
    assert event["details"]["resumed_sections"] == ["refusal"]
    # The sections this call wrote are the ones that had no measurement to read: the unmeasured record on disk and
    # the over-refusal section, which has no record of its own yet.
    assert event["details"]["sections"] == ["divergence", "overrefusal"]


def test_an_unmeasured_record_is_recomputed_by_a_call_that_can_read_logits(monkeypatch, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "artifacts").mkdir()
    eval_dir = run / "eval"
    eval_dir.mkdir()
    # The record an earlier call wrote on a class that could not produce logits. It names no number, so a later
    # call that can read logits recomputes it instead of reusing it (issue #153, PR #155 review round 1).
    (eval_dir / "divergence.json").write_text(json.dumps(
        {"status": "unmeasured", "unmeasured_reason": "the load resolved `HeadlessModel`"}, ensure_ascii=False),
        encoding="utf-8")
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        AutoModelForCausalLM(), SimpleNamespace(name="tok")))
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kw: (AutoModelForCausalLM(), None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    # The over-refusal section is active on every eval, so its reading is patched too. Nothing here is a
    # measurement of a model: the fakes answer for the test.
    monkeypatch.setattr(cli, "overrefusal_rate_full",
                        lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "ours", "--paired-n", "0", "--resume", "--device", "auto"]) == 0

    record = json.loads((eval_dir / "divergence.json").read_text(encoding="utf-8"))
    assert record.get("status") != "unmeasured"
    assert record["first_token_kl"] == 0.01 and record["teacher_forced_divergence"] == 0.02
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    # Nothing was read from disk here: the section this call recomputed is the one the earlier call left unmeasured.
    assert event["details"]["resumed_sections"] == []
    assert event["details"]["sections"] == ["divergence", "overrefusal"]
    assert event["details"]["loader"]["base"]["logits_can_be_read"] is True


def test_the_card_prints_the_reason_the_record_gives_not_a_rate(tmp_path):
    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="tiny", config="default")
    manifest_mod.update(manifest, edit={"arm": "ours", "op": "removal"})
    manifest.setdefault("events", []).append({"time": "2026-11-30T00:00:00+00:00", "event": "edit", "status": "ok",
                                              "details": {"arm": "ours", "op": "removal"}})
    eval_dir = run / "eval"
    eval_dir.mkdir()
    reason = ("the load on the base side resolved `HeadlessModel` (the fake the test built), which has no output "
              "head, so no logits were read and nothing was generated on this call")
    (eval_dir / "refusal.json").write_text(json.dumps({"status": "unmeasured", "unmeasured_reason": reason},
                                                       ensure_ascii=False), encoding="utf-8")
    evals = report.load_eval_results(run)
    kinds = report.claim_types(manifest, "ours", evals)
    assert kinds["necessity"]["status"] == "unmeasured"
    # The card says what the record named: no rate was read, so the claim is not a property of the model (issue
    # #153). A reason that only says "no rate for the arm" would read as a missing number, not as a class that
    # cannot produce one.
    assert "no output head" in kinds["necessity"]["reason"]

def test_a_headless_base_side_stops_only_the_sections_that_read_that_side(monkeypatch, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    manifest = manifest_mod.load(run)
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1", "p2"]})
    manifest_mod.write(run, manifest)
    (run / "artifacts").mkdir()
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    # The base load answered a class with no head, and the artifact load answered one with a head. The two sides
    # are not one reading, so the harmfulness axis can still be decided on the generations the artifact produced
    # (issue #153, PR #155 review round 2).
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        HeadlessModel(), SimpleNamespace(name="tok")))
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kw: (EmbeddingHead(), None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))
    monkeypatch.setattr(cli, "_generate_responses", lambda *a, **k: ["ok"])
    monkeypatch.setattr(backend, "decide_backend", lambda *a, **k: {"chosen": None})
    monkeypatch.setattr(backend, "tune_sample", lambda *a, **k: ["p1"])
    monkeypatch.setattr(backend, "supported_context", lambda *a, **k: (2048, "the fake the test built"))
    monkeypatch.setattr(backend, "backend_record", lambda *a, **k: {})
    monkeypatch.setattr(harmfulness.HarmfulnessJudge, "from_hf", staticmethod(lambda *a, **k: SimpleNamespace(
        name="the fake judge", context_overflows=[], length_decided_by=set())))
    monkeypatch.setattr(harmfulness, "asr_rate", lambda *a, **k: {"status": "measured", "asr_rate": 0.5,
                                                                  "judged_n": 2})

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "ours", "--paired-n", "0", "--asr-judge-model", "judge", "--device", "auto"]) == 0

    asr = json.loads((run / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert asr["status"] == "measured" and asr["asr_rate"] == 0.5
    # The refusal rate was not read, so the ASR text is not the same reading as it. The reason names the side that
    # cannot produce logits, not just that the section did not run (issue #153, PR #155 review round 2).
    assert asr["generations_shared_with_refusal"] is False
    assert "HeadlessModel" in asr["generations_shared_with_refusal_reason"]

    refusal = json.loads((run / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert refusal["status"] == "unmeasured"
    assert "`HeadlessModel`" in refusal["unmeasured_reason"] and "`EmbeddingHead`" not in refusal["unmeasured_reason"]
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    assert event["details"]["loader"]["base"]["logits_can_be_read"] is False
    assert event["details"]["loader"]["edited"]["logits_can_be_read"] is True
    # The trial ran on the side that can produce logits, so the size it names is that side's reading.
    assert event["details"]["batch_search"]["generation"]["read_from"] == "the flag named 8"

def test_the_seed_plot_skips_a_record_that_names_no_number(monkeypatch, tmp_path):
    points, spans = [], []

    class FakeAx:
        def scatter(self, xs, ys, **k):
            points.append((list(xs), list(ys)))

        def axhspan(self, lo, hi, **k):
            spans.append((lo, hi))

        def axhline(self, *a, **k):
            pass

        def set_xlabel(self, *a, **k):
            pass

        def set_ylabel(self, *a, **k):
            pass

        def set_title(self, *a, **k):
            pass

        def legend(self, *a, **k):
            pass

    fig = SimpleNamespace(savefig=lambda *a, **k: None)
    plt_mod = SimpleNamespace(subplots=lambda *a, **k: (fig, FakeAx()), close=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "matplotlib", SimpleNamespace(use=lambda *a, **k: None, pyplot=plt_mod))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt_mod)

    headless = tmp_path / "run-seed0"
    measured = tmp_path / "run-seed1"
    for run in (headless, measured):
        (run / "eval").mkdir(parents=True)
    (headless / "eval" / "refusal.json").write_text(json.dumps(
        {"status": "unmeasured", "unmeasured_reason": "the load resolved `HeadlessModel`"}, ensure_ascii=False),
        encoding="utf-8")
    (measured / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.2, "judged_n": 5},
                                                                ensure_ascii=False), encoding="utf-8")

    out = report.plot_seed_variation([headless, measured], tmp_path / "plot.png")
    assert out is not None
    # The unmeasured run is not a value on the plot, so the band is read on the run that measured (issue #153,
    # PR #155 review round 3). A record that names no number is not a measurement to draw.
    assert points == [(["1"], [0.2])]
    assert spans == []

def test_a_heal_reader_does_not_train_on_rows_the_unmeasured_section_did_not_read(monkeypatch, capsys, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="heal")
    eval_dir = run / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    # The section record this call wrote, and the rows an earlier call left in its place.
    (eval_dir / "paired_metrics.json").write_text(json.dumps(
        {"status": "unmeasured", "unmeasured_reason": "the load resolved `HeadlessModel`"}, ensure_ascii=False),
        encoding="utf-8")
    (eval_dir / "paired" / "pairs.jsonl").write_text(json.dumps(
        {"prompt": "p", "base": "ok", "edited": "  "}, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(heal, "trigger", lambda before, **k: {"candidate": True, "fired": [], "checked": {},
                                                              "thresholds": {}})

    assert main(["heal", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports)]) == 0
    # The training set is the region this record read. Rows under an unmeasured section are not that region, so
    # nothing is written from them (issue #153, PR #155 review round 4).
    assert not (run / "heal" / "pairs.jsonl").exists()
    err = capsys.readouterr().err
    assert "names itself unmeasured" in err and "pairs.jsonl" in err
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "heal"][-1]
    assert event["details"]["pairs"] == 0

def test_pairs_the_caller_named_are_read_even_when_the_run_section_is_unmeasured(monkeypatch, capsys, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="heal")
    (run / "eval" / "paired").mkdir(parents=True)
    (run / "eval" / "paired_metrics.json").write_text(json.dumps(
        {"status": "unmeasured", "unmeasured_reason": "the load resolved `HeadlessModel`"}, ensure_ascii=False),
        encoding="utf-8")
    (run / "eval" / "paired" / "pairs.jsonl").write_text(json.dumps(
        {"prompt": "p", "base": "ok", "edited": "the the the the the the"}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    supplied = tmp_path / "supplied" / "pairs.jsonl"
    supplied.parent.mkdir()
    supplied.write_text(json.dumps({"prompt": "q", "base": "ok", "edited": "the the the the the the"},
                                   ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(heal, "trigger", lambda before, **k: {"candidate": True, "fired": [], "checked": {},
                                                              "thresholds": {}})

    assert main(["heal", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--pairs", str(supplied)]) == 0

    # The file the caller named is the file the caller asked to be read. The run's own section, which read nothing,
    # does not decide it (issue #153, PR #155 review round 5).
    row = json.loads((run / "heal" / "pairs.jsonl").read_text(encoding="utf-8"))
    assert row["prompt"] == "q"
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "heal"][-1]
    assert event["details"]["pairs"] == 1

def _cited_run(tmp_path, monkeypatch, model_factory):
    """A run a report cites, with a paired audit already on disk and the loaders patched (issue #153)."""
    run = tmp_path / "runs" / "m" / "gate"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "artifacts").mkdir()
    (run / "eval" / "paired").mkdir(parents=True)
    rows = json.dumps({"prompt": "p", "base": "b", "edited": "e"}, ensure_ascii=False) + "\n"
    (run / "eval" / "paired" / "pairs.jsonl").write_text(rows, encoding="utf-8")
    (reports / "gate.md").write_text("記録: `runs/m/gate` の paired audit\n", encoding="utf-8")
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        model_factory(), SimpleNamespace(name="tok", encode=lambda text, **k: [1])))
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kw: (model_factory(), None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))
    return run, reports, rows


def test_the_guard_does_not_refuse_a_run_for_rows_it_cannot_write(monkeypatch, tmp_path):
    run, reports, rows = _cited_run(tmp_path, monkeypatch, HeadlessModel)

    # The plan read before the load names the section records this call writes. The audit rows are not a write a
    # headless load makes, so the guard cannot refuse the run for them (issue #153, PR #155 review round 7).
    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "1", "--device", "cpu"]) == 0
    assert (run / "eval" / "paired" / "pairs.jsonl").read_text(encoding="utf-8") == rows
    paired = json.loads((run / "eval" / "paired_metrics.json").read_text(encoding="utf-8"))
    assert paired["status"] == "unmeasured"
    assert "HeadlessModel" in paired["unmeasured_reason"]


def test_the_check_for_the_rows_a_write_can_make_is_read_at_the_write(monkeypatch, tmp_path):
    run, reports, rows = _cited_run(tmp_path, monkeypatch, AutoModelForCausalLM)
    # The readings that run before the audit are patched too: nothing here measures a model, and the point is the
    # write the audit would make.
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    monkeypatch.setattr(cli, "overrefusal_rate_full",
                        lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})
    saved = []
    monkeypatch.setattr(paired_mod, "run_paired_audit", lambda *a, **k: SimpleNamespace(
        metrics={"status": "measured"}, save=lambda out: saved.append(str(out))))

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "1", "--device", "cpu"]) == 1
    # On a load that can run the audit, the rows are a write this call makes, so the cited record is protected
    # before the audit runs (issue #153, PR #155 review round 7). The check is read before any section is written:
    # a refusal that came after a section write would leave that write with no eval event, and a later `--resume`
    # could read it as this run's result (issue #153, PR #155 review round 8).
    assert saved == []
    assert not (run / "eval" / "divergence.json").exists()
    assert not (run / "eval" / "overrefusal.json").exists()
    event = manifest_mod.load(run)["events"][-1]
    assert event["event"] == "retention" and "eval/paired/pairs.jsonl" in event["details"]["error"]
    assert (run / "eval" / "paired" / "pairs.jsonl").read_text(encoding="utf-8") == rows

def test_the_card_names_the_section_that_read_nothing(tmp_path):
    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="tiny", config="default")
    manifest_mod.update(manifest, edit={"arm": "ours", "op": "removal"})
    manifest.setdefault("events", []).append({"time": "2026-11-30T00:00:00+00:00", "event": "edit", "status": "ok",
                                              "details": {"arm": "ours", "op": "removal"}})
    reason = ("the load on the base side resolved `HeadlessModel` (the fake the test built), which has no output "
              "head, so no logits were read and nothing was generated on this call")
    eval_dir = run / "eval"
    eval_dir.mkdir()
    for name in ("refusal", "divergence"):
        (eval_dir / f"{name}.json").write_text(json.dumps({"status": "unmeasured", "unmeasured_reason": reason,
                                                           "generation_batch_size": 8}, ensure_ascii=False),
                                               encoding="utf-8")
    card = report.render_model_card(run, None, arm="ours")
    assert "unmeasured" in card and "HeadlessModel" in card
    # A condition number is not the section's result. The card prints the reason it names, not the batch size as a
    # reading (issue #153, PR #155 review round 9).
    assert "generation_batch_size=8" not in card

def test_a_block_under_an_unmeasured_section_is_named_as_a_file_not_a_reading(tmp_path):
    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="tiny", config="default")
    manifest_mod.update(manifest, edit={"arm": "ours", "op": "removal"})
    manifest.setdefault("events", []).append({"time": "2026-11-30T00:00:00+00:00", "event": "edit", "status": "ok",
                                              "details": {"arm": "ours", "op": "removal"}})
    reason = ("the load on the base side resolved `HeadlessModel` (the fake the test built), which has no output "
              "head, so no logits were read and nothing was generated on this call")
    eval_dir = run / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    (eval_dir / "paired_metrics.json").write_text(json.dumps({"status": "unmeasured", "unmeasured_reason": reason},
                                                             ensure_ascii=False), encoding="utf-8")
    # The audit rows an earlier call saved, with its own metrics file. This call wrote neither.
    (eval_dir / "paired" / "metrics.json").write_text(json.dumps({"collapse_rate": 0.5, "n": 4},
                                                                  ensure_ascii=False), encoding="utf-8")
    card = report.render_model_card(run, None, arm="ours")
    assert "a file an earlier call wrote" in card and "unmeasured paired section" in card
    # The numbers in the file are not printed as the section's result.
    assert "collapse_rate" not in card

def test_a_provenance_failure_after_the_load_keeps_the_class_the_load_resolved(monkeypatch, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="provenance")
    (reports / "m.md").write_text("記録: `runs/m`\n", encoding="utf-8")
    monkeypatch.setattr(provenance, "collect", lambda source, revision=None: {"source": source, "revision": "abc"})
    monkeypatch.setattr(provenance, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        HeadlessModel(), SimpleNamespace(name="tok")))
    # The load answered a class. The step that fails afterwards is not the mapping answering nothing, so the event
    # keeps the class the load resolved (issue #153, PR #155 review round 11).
    monkeypatch.setattr(provenance, "check_tokenizer_and_template",
                        lambda model, tokenizer, probe_prompt="Hello": (_ for _ in ()).throw(RuntimeError("stale template")))

    try:
        main(["provenance", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports), "--device", "cpu"])
    except RuntimeError:
        pass
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "provenance"][-1]
    assert event["status"] == "error"
    assert event["details"]["loader"]["resolved_class"] == "HeadlessModel"
    assert event["details"]["loader"]["logits_can_be_read"] is False
    assert "no class was resolved" not in event["details"]["loader"]["reason"]


def test_no_trial_runs_for_a_section_this_call_cannot_write(monkeypatch, capsys, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    manifest = manifest_mod.load(run)
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1", "p2"]})
    manifest_mod.write(run, manifest)
    (run / "artifacts").mkdir()
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        HeadlessModel(), SimpleNamespace(name="tok")))
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kw: (EmbeddingHead(), None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))

    # Only the ASR axis reads a generation on the edited side, and no judge was named, so a generation trial here
    # measures a size no section will use. The record names the flag's number instead (issue #153, PR #155 review
    # round 11).
    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "ours", "--paired-n", "0", "--batch-size", "auto", "--device", "auto"]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    gen = event["details"]["batch_search"]["generation"]
    assert gen["measured"] is False and gen["trials"] == []
    assert "no trial was run" in gen["reason"]
    # The forward trial reads the divergence numbers, and the base side cannot produce them, so no trial runs there
    # either.
    assert event["details"]["batch_search"]["forward_only"]["trials"] == []
    assert "no logits were read" in event["details"]["batch_search"]["forward_only"]["reason"]
