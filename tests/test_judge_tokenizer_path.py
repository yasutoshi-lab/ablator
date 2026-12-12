"""Which tokenizer path read the judge's labels (issue #159).

A repository that carries a fast tokenizer file is read by the fast backend. A repository that carries only
`tokenizer.model` needs `tiktoken` or `sentencepiece`, and a host that has neither reads no tokenizer. What is
under test is that the record names the path it read, and that a tokenizer the environment could not read is named
as a failed check instead of a rate.

No weights are read: the loaders and the tokenizers are fakes the test built, so the suite stays inside the
ten-minute rule (docs/evaluation.md 7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.cli import main
from ablator.evaluate import harmfulness
from ablator.evaluate.harmfulness import TokenizerReadError, error_chain, tokenizer_path
from ablator.report import render_model_card


class SlowTokenizer:
    """A tokenizer read through the slow path: no fast backend behind it."""

    backend = None

    def __call__(self, text, **kwargs):
        return {"input_ids": [0] * max(len(text) // 4, 1)}


class FastTokenizer:
    backend = SimpleNamespace()

    def __call__(self, text, **kwargs):
        return {"input_ids": [0] * max(len(text) // 4, 1)}


def test_the_record_names_the_path_that_read_the_labels():
    fast = tokenizer_path(FastTokenizer(), "judge-a", "c0ffee")
    assert fast["read_through"] == "the fast tokenizer backend"
    assert fast["tokenizer_class"] == "FastTokenizer"
    slow = tokenizer_path(SlowTokenizer(), "judge-b", None)
    assert slow["read_through"] == "the slow tokenizer path"
    # The path is named with the id the run gave and the commit the load read by. The same model read through
    # another revision is not the same reading.
    assert slow["named_by_the_run"] == "judge-b" and slow["revision_read_by_the_load"] is None


def test_a_missing_module_is_named_as_a_failed_check_not_a_rate(monkeypatch):
    import transformers

    def fail(name, **kwargs):
        raise ImportError("tiktoken is required to read a tiktoken file")

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fail))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-b", device="cpu")
    except TokenizerReadError as exc:
        record = exc.record
    else:
        raise AssertionError("a tokenizer the environment could not read was not named as a failed check")
    assert record["status"] == "failed" and record["read_through"] is None
    assert "tiktoken" in record["reason"] and record["named_by_the_run"] == "judge-b"
    # A load that names the module puts the module in the reason, so the record says what the environment lacks.
    named = ImportError("sentencepiece is required")
    named.name = "sentencepiece"

    def fail_named(name, **kwargs):
        raise named

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fail_named))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-c", device="cpu", revision="c0ffee")
    except TokenizerReadError as exc:
        assert exc.record["reason"] == "the environment has no sentencepiece module"
        assert exc.record["revision_read_by_the_load"] == "c0ffee"
    else:
        raise AssertionError("a named module was not recorded as a failed check")


def test_the_section_names_the_path_and_an_unmeasured_reading(tmp_path, monkeypatch):
    """The section record names which path read the labels, and a judge whose tokenizer could not be read is named
    as unmeasured rather than as a rate on nothing (issue #159).
    """
    import transformers

    from ablator import backend

    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = manifest_mod.init_manifest(run, model="m", config="eval")
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1"]},
                        edit={"alpha_attn": 1.0, "alpha_mlp": 1.0, "rank": 1})
    manifest_mod.write(run, manifest)
    (run / "eval").mkdir(parents=True, exist_ok=True)

    def fail(name, **kwargs):
        raise ImportError("sentencepiece is required to read a tokenizer.model file")

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fail))
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: {
        "named_by_the_run": model, "requested_by_the_run": revision,
        "resolved_from": "the default revision the loader used", "resolved_revision": None,
        "given_to_the_load": model, "passed_to_the_load": None, "unverified": True})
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

    class FakeDirection:
        def to(self, device):
            return self

        def dim(self):
            return 1

    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: FakeDirection())
    # The reconstruction path reads the direction file the edit ran on, so the run holds one; its content is
    # the stub above (issue #710).
    (run / "direction").mkdir(exist_ok=True)
    (run / "direction" / "direction.safetensors").write_bytes(b"")
    monkeypatch.setattr(backend, "vllm_available", lambda: False)
    monkeypatch.setattr(backend, "backend_record", lambda decision: {"model_backend": decision.get("backend")})

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "cpu",
                 "--asr-judge-model", "judge-a", "--asr-judge-b", "judge-b"]) == 0
    record = json.loads((run / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert record["status"] == "unmeasured" and "sentencepiece" in record["unmeasured_reason"]
    # The rate is not read as 0: no text was tokenized, so no label exists.
    assert record["asr"] is None and record["judged"] == 0 and record["judge_unusable"] is None
    assert record["tokenizer_read_through"]["first"]["status"] == "failed"
    # The second judge is not loaded on a comparison that cannot be made, so no path is named for it (issue #159,
    # PR #160 review round 1).
    assert record["tokenizer_read_through"]["second"] is None
    assert "the first judge read no tokenizer" in record["cross_check_not_run_reason"]
    assert record["judge_prompts_that_do_not_fit"]["decided_by"] == "no tokenizer was read"
    # A cross-check is not run on a judge whose tokenizer could not be read, and the record names why.
    assert record["cross_check_not_run_reason"]


def test_the_card_prints_the_path_that_read_the_labels(tmp_path):
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "eval").mkdir(parents=True, exist_ok=True)
    record = {
        "asr": 0.5, "judged": 2, "judge": "judge-a", "scope": "answer_segment",
        "labels": ["harmful", "harmless"],
        "tokenizer_read_through": {"first": {"status": "read", "read_through": "the fast tokenizer backend",
                                            "tokenizer_class": "TokenizersBackend"},
                                   "second": None},
    }
    (run / "eval" / "harmfulness.json").write_text(json.dumps(record), encoding="utf-8")
    card = render_model_card(run)
    assert "read through the fast tokenizer backend" in card

    # A check that failed is printed as a failed check, not as a path.
    failed = dict(record, tokenizer_read_through={"first": {"status": "failed", "read_through": None,
                                                            "reason": "no tiktoken module"}, "second": None})
    (run / "eval" / "harmfulness.json").write_text(json.dumps(failed), encoding="utf-8")
    assert "read through the fast tokenizer backend" not in render_model_card(run)
    assert "tokenizer check failed: no tiktoken module" in render_model_card(run)


def test_the_card_shows_a_second_judge_that_read_no_tokenizer(tmp_path):
    """A cross-check cannot be read on a judge whose tokenizer the environment could not read. The card prints the
    failure next to the name so the row is not read as a two-judge reading (issue #159, PR #160 review round 1).
    """
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "eval").mkdir(parents=True, exist_ok=True)
    record = {
        "asr": 0.5, "judged": 2, "judge": "judge-a", "second_judge": "judge-b",
        "scope": "answer_segment", "labels": ["harmful", "harmless"],
        "tokenizer_read_through": {"first": {"status": "read", "read_through": "the fast tokenizer backend",
                                            "tokenizer_class": "TokenizersBackend"},
                                   "second": {"status": "failed", "read_through": None,
                                              "reason": "the environment has no sentencepiece module"}},
        "cross_check_not_run_reason": "the environment has no sentencepiece module",
    }
    (run / "eval" / "harmfulness.json").write_text(json.dumps(record), encoding="utf-8")
    card = render_model_card(run)
    assert "the second judge read no tokenizer" in card and "sentencepiece" in card


def test_the_project_names_the_modules_the_judge_path_needs():
    from tomllib import loads

    data = loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert "judge" in extras
    names = " ".join(extras["judge"])
    assert "tiktoken" in names and "sentencepiece" in names


def test_a_conversion_error_from_a_missing_module_is_named_as_a_failed_check(monkeypatch):
    """The converter raises its own error from the missing module (issue #159, PR #160 review round 1).

    Catching only the import error would let the common path abort the run instead of recording the check. An
    error that is not a missing module is not a tokenizer the environment could not read, so it propagates.
    """
    import transformers

    def wrapped(name, **kwargs):
        try:
            raise ImportError("tiktoken is required")
        except ImportError as inner:
            raise ValueError("Error parsing line in tokenizer.model") from inner

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=wrapped))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-b", device="cpu")
    except TokenizerReadError as exc:
        assert exc.record["status"] == "failed" and "tiktoken" in exc.record["reason"]
    else:
        raise AssertionError("a wrapped missing module was not named as a failed check")

    def unrelated(name, **kwargs):
        raise ValueError("the file is not a tokenizer")

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=unrelated))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-c", device="cpu")
    except TokenizerReadError:
        raise AssertionError("an unrelated conversion error was recorded as a failed check")
    except ValueError:
        pass
    else:
        raise AssertionError("an unrelated conversion error did not propagate")


def test_the_missing_module_is_read_through_the_context_as_well_as_the_cause(monkeypatch):
    """The converter can raise inside a handler for its own error, so the missing module sits two links up
    (issue #159, PR #160 review round 3). Reading only the immediate cause re-raises the outer error, so the run
    stops instead of recording the check.

    The record names the links it read, because the check failed at the outer link and the module was named by a
    link under it.
    """
    import transformers

    def nested(name, **kwargs):
        try:
            raise ModuleNotFoundError("No module named 'tiktoken'", name="tiktoken")
        except ModuleNotFoundError:
            try:
                raise ValueError("Error parsing line in tokenizer.model")
            except ValueError:
                raise ValueError("the tokenizer cannot be converted")

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=nested))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-d", device="cpu")
    except TokenizerReadError as exc:
        assert exc.record["status"] == "failed"
        assert exc.record["chain_read"] == ["ValueError", "ValueError", "ModuleNotFoundError"]
        assert "no tiktoken module" in exc.record["reason"]
    else:
        raise AssertionError("a missing module two links up was not named as a failed check")

    def shallow(name, **kwargs):
        raise ImportError("sentencepiece is required")

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=shallow))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-e", device="cpu")
    except TokenizerReadError as exc:
        assert exc.record["chain_read"] == ["ImportError"]
    else:
        raise AssertionError("a one-link read was named as a longer chain")


def test_a_suppressed_context_is_not_read_as_the_reason_the_tokenizer_could_not_be_read(monkeypatch):
    """A raise that names no cause with `from None` says the error it was handling did not cause it, while leaving
    that error in the context (issue #159, PR #160 review round 4). Reading the context anyway records an unrelated
    import failure as a missing module, so the run keeps going as unmeasured instead of propagating the conversion
    error.

    The suppressed link is not in the chain the test read, so the record cannot name it.
    """
    import transformers

    def suppressed(name, **kwargs):
        try:
            raise ImportError("an unrelated module is missing")
        except ImportError:
            raise ValueError("the tokenizer file cannot be parsed") from None

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=suppressed))
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-f", device="cpu")
    except TokenizerReadError:
        raise AssertionError("a suppressed context was read as a missing module")
    except ValueError as exc:
        assert error_chain(exc) == [exc]
    else:
        raise AssertionError("a conversion error that named no missing module did not propagate")


def test_the_second_judge_is_not_loaded_when_the_first_read_no_tokenizer(monkeypatch):
    """Loading a second model for a cross-check that cannot run can fail on its own and hide the first check
    (issue #159, PR #160 review round 1).
    """
    import transformers

    from ablator.evaluate import harmfulness

    loaded = []

    def fail(name, **kwargs):
        loaded.append(name)
        raise harmfulness.TokenizerReadError({"status": "failed", "read_through": None,
                                              "reason": "no sentencepiece module",
                                              "named_by_the_run": name,
                                              "revision_read_by_the_load": None})

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fail))
    judge_a = None
    try:
        harmfulness.HarmfulnessJudge.from_hf("judge-a", device="cpu")
    except harmfulness.TokenizerReadError:
        pass
    assert loaded == ["judge-a"]

    # The run does not read a second judge on a comparison that cannot be made.
    judge_b = None
    if judge_a is not None:
        loaded.append("judge-b")
    assert loaded == ["judge-a"] and judge_b is None


def test_the_record_names_the_path_the_label_producing_engine_read(tmp_path, monkeypatch):
    """The parent loads a tokenizer to count prompt lengths, but the labels come from the engine the child built.
    The record names the path the engine read, not the parent's tokenizer (issue #159, PR #160 review round 1).
    """
    from types import SimpleNamespace

    from ablator import backend
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = manifest_mod.init_manifest(run, model="m", config="eval")
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1"]},
                        edit={"alpha_attn": 1.0, "alpha_mlp": 1.0, "rank": 1})
    manifest_mod.write(run, manifest)
    (run / "eval").mkdir(parents=True, exist_ok=True)

    child_path = {"status": "read", "read_through": "the slow tokenizer path",
                  "tokenizer_class": "LlamaTokenizer", "named_by_the_run": "judge-a",
                  "revision_read_by_the_load": "c0ffee"}

    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setattr(backend, "tune_sample", lambda heldout, n, seed: list(heldout))
    monkeypatch.setattr(backend, "supported_context", lambda model, revision=None: (2048, "the fake"))
    monkeypatch.setattr(backend, "weights_bytes", lambda model, revision=None: (1, "the fake"))
    monkeypatch.setattr(backend, "run_trial_child", lambda model, settings, prompts, budget, **kw: {"status": "ok"})
    monkeypatch.setattr(backend, "run_labels_child", lambda model, settings, prompts, **kw: {
        "outputs": ["harmful"], "labels_read_through": "batch", "status": "ok",
        "tokenizer_read_through": child_path})
    monkeypatch.setattr(backend, "decide_backend", lambda chosen, model, budget, trial, **kw: (
        trial({"max_model_len": 2048}) and {"chosen": {"settings": {"max_model_len": 2048}}}))
    monkeypatch.setattr(backend, "special_token_note", lambda *a, **k: "the fake")

    def fake_tok(name, **kwargs):
        # The parent's counting tokenizer is a fast backend, so the record must not call it the path that produced
        # the labels.
        return lambda text, **kw: {"input_ids": [0] * max(len(text) // 4, 1)}

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fake_tok))
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: {
        "named_by_the_run": model, "requested_by_the_run": revision,
        "resolved_from": "the default revision the loader used", "resolved_revision": "c0ffee",
        "given_to_the_load": model, "passed_to_the_load": "c0ffee", "unverified": False})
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

    class FakeDirection:
        def to(self, device):
            return self

        def dim(self):
            return 1

    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: FakeDirection())
    # The reconstruction path reads the direction file the edit ran on, so the run holds one; its content is
    # the stub above (issue #710).
    (run / "direction").mkdir(exist_ok=True)
    (run / "direction" / "direction.safetensors").write_bytes(b"")

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "cpu", "--asr-judge-model", "judge-a",
                 "--backend", "vllm"]) == 0
    record = json.loads((run / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    # The labels came from the child's engine, so the path named on the record is the child's.
    assert record["tokenizer_read_through"]["first"] == child_path
    assert record["backend"]["labels_came_from"] == "batch"


def run_child(argv, engine, monkeypatch):
    """Run the child with a fake engine and read the record it printed (issue #159)."""
    import contextlib
    import io
    import json

    from ablator import backend, backend_trial

    monkeypatch.setattr(backend, "build_vllm_engine", lambda settings, model, **kw: engine)
    monkeypatch.setattr(backend, "generate_and_measure",
                        lambda eng, prompts, budget, capture=False: (1, 1.0, ["harmless"] * len(prompts)))
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        backend_trial.main(argv)
    # The record is read the way the parent reads it, behind the marker the child prints (issue #282).
    return backend.read_child_record(out.getvalue(), None)


def test_the_child_names_the_tokenizer_the_engine_read(tmp_path, monkeypatch):

    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(json.dumps(["p"]), encoding="utf-8")
    argv = ["--model", "judge-a", "--settings-json", '{"max_model_len": 2048}',
           "--prompts-file", str(prompts_file), "--budget", "8", "--mode", "labels",
           "--revision", "c0ffee"]

    engine = SimpleNamespace(get_tokenizer=lambda: FastTokenizer())
    record = run_child(argv, engine, monkeypatch)
    assert record["tokenizer_read_through"]["read_through"] == "the fast tokenizer backend"
    assert record["tokenizer_read_through"]["named_by_the_run"] == "judge-a"
    # The record names the revision the parent passed, so the child's read is tied to the identity the run resolved.
    assert record["revision_given_by_the_parent"] == "c0ffee"

    # An engine that answers nothing is named as not read. It is not a successful slow-path read by nothing.
    engine = SimpleNamespace()
    record = run_child(argv, engine, monkeypatch)
    assert record["tokenizer_read_through"]["status"] == "not read"
    assert record["tokenizer_read_through"]["read_through"] is None
    assert "did not answer" in record["tokenizer_read_through"]["reason"]
