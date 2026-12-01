"""The memory cap a saved artifact is read under (issue #83).

`ABULATOR_MAX_MEMORY` named a budget that only the base load used, so the same run measured under two budgets
depending on whether `--save` was used. What is under test is that the cap is read at the moment of each load,
that a saved artifact is loaded under it, and that the record names the value each side was read under instead of
the value the environment asked for.

No weights are read: the loaders are patched, so the suite stays inside the 1 分 rule (docs/proposal.md 7-C-1,
issue #94).
"""

from __future__ import annotations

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
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    reads = [(8 * GIB, 24 * GIB), (4 * GIB, 24 * GIB)]
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda: reads.pop(0))
    # Headroom is total // 20, so the first load is capped to what the card had and the second to what the first
    # left. The two numbers are not the same budget, and naming one for both would name a budget neither load was
    # read under (issue #83).
    first = provenance.max_memory_for_load()
    second = provenance.max_memory_for_load()
    assert first[0] == 8 * GIB - 24 * GIB // 20
    assert second[0] == 4 * GIB - 24 * GIB // 20 and second[0] < first[0]
    # A card key is a device number and `cpu` is a name. The env's shape is kept apart, not merged.
    assert first["cpu"] == "64GiB" and isinstance(first[0], int)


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
    assert cap == {0: "20GiB", "cpu": "64GiB"}
    # bf16 stays bf16: the cap moves modules off the card, it does not quantize them (docs/proposal.md 3.2 [1]).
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


def test_eval_records_the_cap_each_side_was_read_under(tmp_path, monkeypatch):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    (run / "artifacts").mkdir()
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    reads = [(8 * GIB, 24 * GIB), (4 * GIB, 24 * GIB)]
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda: reads.pop(0))

    def fake_model(source, revision=None, *, dtype=None, device=None, max_memory=None):
        return SimpleNamespace(name=str(source), read_on=device, under=max_memory), SimpleNamespace(name="tok")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", fake_model)
    monkeypatch.setattr(cli, "load_artifact_model",
                        lambda source, **kwargs: (SimpleNamespace(name=str(source), under=kwargs.get("max_memory")),
                                                  provenance.max_memory_for_load()))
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
    assert read_under["base_device"] == "auto" and read_under["edited_device"] == "cpu"
    # The artifact is read after the base is on the card, so its cap is the number that load saw, not the number
    # the run asked for (issue #83).
    assert read_under["base_max_memory"][0] == 8 * GIB - 24 * GIB // 20
    assert read_under["edited_max_memory"][0] == 4 * GIB - 24 * GIB // 20
    assert read_under["edited_max_memory"][0] < read_under["base_max_memory"][0]
    # A device named by word keeps the env's shape, so the record does not turn `cpu` into a device number.
    assert read_under["base_max_memory"]["cpu"] == "64GiB" and read_under["edited_max_memory"]["cpu"] == "64GiB"


def test_an_eval_that_loaded_nothing_names_no_cap(tmp_path, monkeypatch):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    for name in ("divergence.json", "overrefusal.json", "paired_metrics.json"):
        (run / "eval").mkdir(parents=True, exist_ok=True)
        (run / "eval" / name).write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda: (8 * GIB, 24 * GIB))

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--resume", "--device", "auto"]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    # Nothing was loaded, so the record cannot name a budget as the cap a load was read under.
    assert event["details"]["read_under"] == {"loaded_by_this_call": False, "base_device": "auto",
                                              "edited_device": "auto", "base_max_memory": None,
                                              "edited_max_memory": None}


def test_heal_records_the_cap_the_trained_model_was_read_under(tmp_path, monkeypatch):
    import transformers

    from ablator import heal

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="heal")
    (run / "artifacts").mkdir()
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
    assert event["details"]["read_under"]["max_memory"] == {"cpu": "64GiB"}
    assert event["details"]["read_under"]["device"] == "cpu"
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
    assert event["details"]["read_under"]["max_memory"] is None
    assert event["details"]["read_under"]["loaded_by_this_call"] is False
