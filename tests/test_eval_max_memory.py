"""The memory cap a saved artifact is read under (issue #83).

`ABULATOR_MAX_MEMORY` named a budget that only the base load used, so the same run measured under two budgets
depending on whether `--save` was used. What is under test is that the cap is read at the moment of each load,
that a saved artifact is loaded under it, and that the record names the value each side was read under instead of
the value the environment asked for.

No weights are read: the loaders are patched, so the suite stays inside the 10 分 rule (docs/evaluation.md 7-C-1,
issues #94 and #128).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from ablator import cli, provenance
from ablator import manifest as manifest_mod
from ablator.cli import main

GIB = 2**30


def test_the_environment_names_no_cap_when_it_is_not_set(monkeypatch):
    monkeypatch.delenv("ABULATOR_MAX_MEMORY", raising=False)
    assert provenance.max_memory_for_load() is None
    # A run that asked for no budget cannot have been read under one, so the record names None rather than a
    # number the loader chose on its own.
    assert provenance.max_memory_for_load() is None


def test_the_cap_is_read_at_the_moment_of_each_load(monkeypatch):
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    reads = [(8 * GIB, 24 * GIB), (4 * GIB, 24 * GIB)]
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: reads.pop(0))
    # Headroom is total // 20, so the first load is capped to what the card had and the second to what the first
    # left. The two numbers are not the same budget, and naming one for both would name a budget neither load was
    # read under (issue #83).
    first = provenance.max_memory_for_load()
    second = provenance.max_memory_for_load()
    assert first[0] == 8 * GIB - 24 * GIB // 20
    assert second[0] == 4 * GIB - 24 * GIB // 20 and second[0] < first[0]
    # A card key is a device number and `cpu` is a name. The env's shape is kept apart, not merged.
    assert first["cpu"] == 64 * 2**30 and isinstance(first[0], int)  # bytes, as the cards are (issue #853)


def test_each_gpu_key_is_capped_on_its_own_card(monkeypatch):
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "1": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    per_card = {0: (4 * GIB, 24 * GIB), 1: (22 * GIB, 24 * GIB)}
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx: per_card[idx])
    # The base filled card 0, and card 1 is free. One card's reading for every key would cap card 1 on card 0's
    # memory, so a free card is handed a budget it was not asked for and the load offloads for no reason the card
    # explains (issue #83, PR #117 review round 1).
    cap = provenance.max_memory_for_load()
    assert cap[0] == 4 * GIB - 24 * GIB // 20
    # Card 1 can hold more than the env asked for, so the request stays. Card 0 cannot, so its cap is
    # the reading, not the request (issue #83).
    assert cap[1] == 20 * GIB
    assert cap[1] > cap[0] and cap["cpu"] == 64 * 2**30
    # A card with less free than the headroom cannot hold anything, so it contributes 0 instead of a negative
    # budget (issue #83, PR #117 review round 1).
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx: (GIB // 2, 24 * GIB))
    assert provenance.max_memory_for_load()[0] == 0


def test_a_saved_artifact_is_read_under_the_cap_and_not_without_one(monkeypatch, tmp_path):
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    seen = {}

    def fake_from_pretrained(source, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(eval=lambda: None)

    monkeypatch.setattr(provenance, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=fake_from_pretrained))
    model, cap = provenance.load_artifact_model(tmp_path / "artifacts", device="cuda:0")
    # Read as bytes on a host with no CUDA too, so accelerate reads any text the run named (issue #853).
    assert cap == {0: 20 * 2**30, "cpu": 64 * 2**30}
    # bf16 stays bf16: the cap moves modules off the card, it does not quantize them (docs/evaluation.md 3.2 [1]).
    assert seen["max_memory"] == cap and seen["device_map"] == "cuda:0" and seen["dtype"] is provenance.BF16
    assert model is not None


def test_an_incomplete_artifact_is_not_read_under_a_cap(monkeypatch, tmp_path):
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB"}')
    monkeypatch.setattr(provenance, "check_message", lambda path: "artifact incomplete (missing part)")
    calls = []
    monkeypatch.setattr(provenance, "AutoModelForCausalLM",
                        SimpleNamespace(from_pretrained=lambda source, **kwargs: calls.append(source)))
    try:
        provenance.load_artifact_model(tmp_path / "artifacts", device="cuda:0")
    except RuntimeError as exc:
        assert "issue #26" in str(exc)
    else:
        raise AssertionError("a half-written artifact was read instead of named as incomplete")
    assert calls == []


def test_a_cap_named_on_an_explicit_device_is_not_read_as_the_cap_that_constrained_the_load():
    cap = {0: "20GiB", "cpu": "64GiB"}
    # A device named as it is carries the whole model. `max_memory` decides where modules go only when the device
    # map is inferred, which is what `--device auto` asks for (issue #83, PR #117 review round 1).
    row = provenance.cap_record("cuda:1", cap, loaded=True)
    assert row["cap_enforced_by_the_device_map"] is False and "did not decide" in row["reason"]
    row = provenance.cap_record("auto", cap, loaded=True)
    assert row["cap_enforced_by_the_device_map"] is True and "device map was inferred" in row["reason"]
    # A run that named no budget cannot have been read under one. On an explicit device nothing was inferred, so
    # the record says the model went to that device instead of saying a default limit bounded it (issue #83,
    # PR #117 review round 3).
    row = provenance.cap_record("cpu", None, loaded=True)
    assert row["cap_enforced_by_the_device_map"] is False and "whole model went to that device" in row["reason"]
    assert "no cap was read" in row["reason"] and "default limits" not in row["reason"]
    # The default-limits explanation belongs to an inferred device map, where a falsy budget really does fall back
    # to the loader's own limits (issue #83, PR #117 review rounds 2 and 3).
    row = provenance.cap_record("auto", {}, loaded=True)
    assert row["cap_enforced_by_the_device_map"] is False and "the loader's own default limits" in row["reason"]
    row = provenance.cap_record("auto", None, loaded=True)
    assert "the loader's own default limits" in row["reason"]
    # A call that loaded nothing is not a call that named no budget. The environment named one, and this call never
    # used it (issue #83, PR #117 review round 2).
    row = provenance.cap_record("auto", None, loaded=False)
    assert row["cap_enforced_by_the_device_map"] is False and "loaded no model" in row["reason"]


def test_eval_records_the_cap_each_side_was_read_under(tmp_path, monkeypatch):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "artifacts").mkdir()
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    reads = [(8 * GIB, 24 * GIB), (4 * GIB, 24 * GIB)]
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: reads.pop(0))

    def fake_model(source, revision=None, *, dtype=None, device=None, max_memory=None):
        # The head is what the record reads to say that logits could be read. A fake without one would be recorded
        # as a load that produced nothing, so the rates it names would not be this test's measurements (issue #153).
        return (SimpleNamespace(name=str(source), read_on=device, under=max_memory, lm_head=object()),
                SimpleNamespace(name="tok"))

    monkeypatch.setattr(cli, "load_model_and_tokenizer", fake_model)
    # The cap the record names is the number the load was given, so the fake answers with the value it received
    # instead of reading the card a second time. A second reading would put two numbers in one record for one card
    # (issue #154, PR #156 review round 1).
    monkeypatch.setattr(cli, "load_artifact_model",
                        lambda source, **kwargs: (SimpleNamespace(name=str(source), under=kwargs.get("max_memory"),
                                                                  lm_head=object()), kwargs.get("max_memory")))
    # The class name here is the test's own fake answering, not the environment's mapping. The record keeps who
    # answered as a field the caller fills, so this suite names itself (issue #153).
    monkeypatch.setattr(cli, "loader_record", lambda model, *, named_by: provenance.loader_record(
        model, named_by="the fake the test built"))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    monkeypatch.setattr(cli, "overrefusal_rate_full",
                        lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "auto", "--edited-device", "cpu"]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    read_under = event["details"]["read_under"]
    assert read_under["loaded_by_this_call"] is True
    assert read_under["base"]["device"] == "auto" and read_under["base"]["cap_enforced_by_the_device_map"] is True
    assert read_under["edited"]["device"] == "cpu"
    # `--edited-device cpu` names a device as it is, so the cap did not decide where the artifact's modules went.
    # The record says that instead of printing the number as a budget the load was read under (issue #83,
    # PR #117 review round 1).
    assert read_under["edited"]["cap_enforced_by_the_device_map"] is False
    assert "did not decide" in read_under["edited"]["reason"]
    # The artifact is read after the base is on the card, so its cap is the number that load saw, not the number
    # the run asked for (issue #83).
    assert read_under["base"]["max_memory"][0] == 8 * GIB - 24 * GIB // 20
    assert read_under["edited"]["max_memory"][0] == 4 * GIB - 24 * GIB // 20
    assert read_under["edited"]["max_memory"][0] < read_under["base"]["max_memory"][0]
    # A device named by word keeps the env's shape, so the record does not turn `cpu` into a device number.
    assert read_under["base"]["max_memory"]["cpu"] == 64 * 2**30
    # The event names the class the load resolved, not the class the caller named. On this suite the name is the
    # fake's, and the record says so (issue #153).
    loader = event["details"]["loader"]
    assert loader["base"]["requested_class"] == "AutoModelForCausalLM"
    assert loader["base"]["resolved_class"] == "SimpleNamespace"
    assert loader["base"]["resolved_from"] == "the fake the test built"
    assert loader["base"]["logits_can_be_read"] is True and loader["edited"]["logits_can_be_read"] is True


def test_an_eval_that_loaded_nothing_names_no_cap(tmp_path, monkeypatch, resume_conditions):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    argv = ["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
            "--arm", "gate", "--paired-n", "0", "--resume", "--device", "auto"]
    # The sections as an earlier call wrote them, with the conditions it wrote them under (issue #562).
    written = {"divergence": {"first_token_kl": 0.0, "teacher_forced_divergence": 0.0},
               "overrefusal": {"edited": {}, "base": {}}, "paired": {}}
    (run / "eval").mkdir(parents=True, exist_ok=True)
    for section, name in (("divergence", "divergence.json"), ("overrefusal", "overrefusal.json"),
                          ("paired", "paired_metrics.json")):
        record = {**written[section], "resume_conditions": resume_conditions(argv, section)}
        (run / "eval" / name).write_text(json.dumps(record), encoding="utf-8")
    # The base resolves to a commit, so a resumed section can be shown to be read on it (PR #603 review round 3).
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "base-commit"}, None))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: (8 * GIB, 24 * GIB))

    assert main(argv) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    # Nothing was loaded, so the record cannot name a budget as the cap a load was read under. The environment did
    # name one, and the reason has to say that this call never used it (issue #83, PR #117 review round 2).
    read_under = event["details"]["read_under"]
    assert read_under["loaded_by_this_call"] is False
    assert read_under["base"]["max_memory"] is None and read_under["edited"]["max_memory"] is None
    assert read_under["base"]["cap_enforced_by_the_device_map"] is False
    assert "loaded no model" in read_under["base"]["reason"] and "loaded no model" in read_under["edited"]["reason"]


def test_heal_records_the_cap_the_trained_model_was_read_under(tmp_path, monkeypatch):
    import transformers

    from ablator import heal

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="heal")
    (run / "artifacts").mkdir()
    # heal trains on the artifact, and an empty dir holds none (issue #709).
    (run / "artifacts" / "config.json").write_text("{}")
    _weights(run / "artifacts")
    (run / "eval" / "paired").mkdir(parents=True)
    (run / "eval" / "paired" / "pairs.jsonl").write_text('{"prompt": "p", "base": "a", "edited": "b"}\n',
                                                          encoding="utf-8")
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli, "load_artifact_model",
                        lambda source, **kwargs: (SimpleNamespace(name=str(source)),
                                                  provenance.max_memory_for_load()))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: SimpleNamespace(name="tok")))
    monkeypatch.setattr(heal, "compose_eval", lambda run_dir, manifest: {})
    monkeypatch.setattr(heal, "trigger", lambda before, **kw: {"candidate": True, "fired": [], "checked": {},
                                                               "thresholds": {}})
    monkeypatch.setattr(heal, "pairs_from_file", lambda path, **kw: [{"prompt": "p"}])
    monkeypatch.setattr(heal, "train_lora", lambda model, tokenizer, pairs, **kw: {"saved": str(kw["out_dir"])})
    monkeypatch.setattr(heal, "load_eval", lambda *a, **k: {})
    monkeypatch.setattr(heal, "heal_pass", lambda *a, **k: {"passed": True, "reasons": []})

    assert main(["heal", "--model", "m", "--run-dir", str(run), "--train"]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "heal"][-1]
    row = event["details"]["read_under"]["read"]
    assert row["max_memory"] == {"cpu": 64 * 2**30} and row["device"] == "cpu"
    # `cpu` is named as it is, so the budget did not decide where the modules went (issue #83, PR #117
    # review round 1).
    assert row["cap_enforced_by_the_device_map"] is False
    assert event["details"]["read_under"]["loaded_by_this_call"] is True


def test_a_heal_that_trained_nothing_names_no_cap(tmp_path, monkeypatch):
    from ablator import heal

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="heal")
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"cpu": "64GiB"}')
    monkeypatch.setattr(heal, "compose_eval", lambda run_dir, manifest: {})
    monkeypatch.setattr(heal, "trigger", lambda before, **kw: {"candidate": False, "fired": [], "checked": {},
                                                               "thresholds": {}})

    assert main(["heal", "--model", "m", "--run-dir", str(run)]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "heal"][-1]
    row = event["details"]["read_under"]["read"]
    assert row["max_memory"] is None and row["cap_enforced_by_the_device_map"] is False
    # The environment named a budget. A call that trained nothing cannot be read as having been measured under it
    # (issue #83, PR #117 review round 2).
    assert "loaded no model" in row["reason"]
    assert event["details"]["read_under"]["loaded_by_this_call"] is False


def _weights(artifacts):
    """A weights file the artifact check reads as complete; the loader itself is a stub (issue #709)."""
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(artifacts / "model.safetensors"))
