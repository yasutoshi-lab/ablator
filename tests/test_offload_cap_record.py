"""The cap a load read, the file that cannot fit under it, and the trials a run must not lose (issue #154).

Nothing here reads weights: the loaders are patched, so the suite stays inside the 5 分 rule (docs/proposal.md
7-C-1, issues #94 and #128). No card is read: the numbers the tests weigh are the readings the test names, so the
suite does not claim a GPU measurement on a runner that has no GPU.

A shard file is assigned to a device as a unit. A weight budget is the amount held for weights; activations are
held outside it. The record keeps the two apart, and it keeps each trial the search ran even when the run raises.
"""

from __future__ import annotations

from types import SimpleNamespace

from ablator import cli, provenance
from ablator import manifest as manifest_mod
from ablator.cli import main

GIB = 2**30
HEADROOM = 24 * GIB // 20


def _run(tmp_path, monkeypatch, model_factory):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="provenance")
    monkeypatch.delenv("ABULATOR_MAX_MEMORY", raising=False)
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(provenance, "collect", lambda source, revision=None: {"source": source, "revision": "abc"})
    monkeypatch.setattr(provenance, "check_tokenizer_and_template",
                        lambda model, tokenizer, probe_prompt="Hello": {})
    monkeypatch.setattr(provenance, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        model_factory(), SimpleNamespace(name="tok")))
    return run, reports


class FakeModel:
    """The test's own fake. Its class name is the answer the fake gives, not the environment's mapping answer."""

    def __init__(self):
        self.lm_head = object()
        self.config = SimpleNamespace(architectures=["FakeModel"], model_type="fake")


def test_the_provenance_event_names_the_cap_read_at_the_moment_of_the_load(monkeypatch, tmp_path):
    run, reports = _run(tmp_path, monkeypatch, FakeModel)
    # The card reading the test names: 8 GiB free on a 24 GiB card, so the weight budget is 8 GiB minus the
    # headroom, and the env's request of 20 GiB is not the number the load was read under.
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: (8 * GIB, 24 * GIB))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')

    assert main(["provenance", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--device", "auto"]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "provenance"][-1]
    read_under = event["details"]["read_under"]
    assert read_under["loaded_by_this_call"] is True
    assert read_under["read"]["device"] == "auto" and read_under["read"]["cap_enforced_by_the_device_map"] is True
    assert read_under["read"]["max_memory"][0] == 8 * GIB - HEADROOM
    # A CPU key is the env's request as it stands: no card is read there, so the record names no headroom for it.
    parts = read_under["read"]["weight_budget_parts"]["per_device"]
    assert parts["cpu"]["activation_headroom_read_from_the_card_total"] is None
    assert parts["cpu"]["requested_by_the_environment"] == "64GiB"
    assert parts["0"]["requested_by_the_environment"] == "20GiB"
    assert parts["0"]["activation_headroom_read_from_the_card_total"] == HEADROOM
    assert parts["0"]["weight_budget_used"] == 8 * GIB - HEADROOM
    assert "weight budget" in read_under["read"]["note"]


def test_a_failed_load_names_the_cap_it_read_before_the_raise(monkeypatch, tmp_path):
    run, reports = _run(tmp_path, monkeypatch, FakeModel)
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: (5 * GIB, 24 * GIB))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "5GiB", "cpu": "64GiB"}')

    def failing_load(source, revision=None, **kw):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(provenance, "load_model_and_tokenizer", failing_load)
    try:
        main(["provenance", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
             "--device", "auto"])
    except RuntimeError:
        pass
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "provenance"][-1]
    assert event["status"] == "error"
    read_under = event["details"]["read_under"]
    # The cap was read at the moment of the load, and that load did not happen. The record cannot call the number a
    # cap the measurement was read under.
    assert read_under["loaded_by_this_call"] is False
    assert read_under["read"]["max_memory"][0] == 5 * GIB - HEADROOM
    assert "loaded no model" in read_under["read"]["reason"]
    # The load answered no class, so the record keeps the class the caller asked for apart from the answer.
    assert event["details"]["loader"]["resolved_class"] is None


def test_a_shard_file_larger_than_the_per_device_budget_is_not_read_as_an_enforced_cap(tmp_path):
    artifact = tmp_path / "artifacts"
    artifact.mkdir()
    (artifact / "model-00001-of-00002.safetensors").write_bytes(b"x" * 4096)
    (artifact / "model-00002-of-00002.safetensors").write_bytes(b"y" * 9000)
    shard = provenance.largest_shard_file(artifact)
    assert shard["file"] == "model-00002-of-00002.safetensors" and shard["size_bytes"] == 9000
    assert shard["read_from"] == "the file sizes on the disk the run names"
    assert shard["is_the_unit_the_device_map_moves"] is True

    parts = {"named_by": "the environment (ABULATOR_MAX_MEMORY)",
            "per_device": {"0": {"requested_by_the_environment": "12GiB", "weight_budget_used": 5_000,
                                 "activation_headroom_read_from_the_card_total": 1_200}}}
    row = provenance.cap_record("auto", {0: 5_000}, loaded=True, parts=parts, largest_shard=shard)
    # The file is bigger than the budget for that device, and a file is not split, so the cap could not have
    # constrained this load. The record names the two numbers apart.
    # The file size does not answer which device the shard went to, so the enforcement flag stays the device map's
    # own reading. The record names the two numbers apart instead of claiming a placement (issue #154, PR #156
    # review round 1).
    assert row["cap_enforced_by_the_device_map"] is True
    assert "could not hold the unit" in row["shard_cannot_fit_note"] and "9000" in row["shard_cannot_fit_note"]
    assert "does not claim which device" in row["shard_cannot_fit_note"]
    assert row["largest_shard_file"]["size_bytes"] == 9000
    assert row["weight_budget_parts"]["per_device"]["0"]["weight_budget_used"] == 5_000
    assert row["weight_budget_parts"]["per_device"]["0"]["activation_headroom_read_from_the_card_total"] == 1_200
    # The headroom is not the budget. A record that calls one number by both names loses which side it names.
    assert row["weight_budget_parts"]["per_device"]["0"]["activation_headroom_read_from_the_card_total"] != \
        row["weight_budget_parts"]["per_device"]["0"]["weight_budget_used"]


def test_the_trials_are_written_before_the_search_raises(monkeypatch, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="eval")
    manifest = manifest_mod.load(run)

    def failing_trial(sample, size):
        raise RuntimeError("CUDA out of memory at the first call")

    args = SimpleNamespace(batch_size="auto", max_new_tokens=64, batch_search_limit=4, batch_search_warmup=1,
                           batch_search_sample=8, batch_search_cache=None, model="m", seed=7)
    # The device the record names is the one the trial ran on. A fake that cannot answer it would make the record
    # name a device the test never read. The test names its own device state: no card is visible, so the clearing is
    # named as an action that freed nothing, not as a reading of the host's memory.
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fake_model = SimpleNamespace(name="model", parameters=lambda: iter([SimpleNamespace(device="cpu")]))
    try:
        cli._resolve_batch(args, fake_model, SimpleNamespace(name="tok"), ["p1"], "generation",
                           "the run's own prompts", 7, "the run's own record", run_dir=run, manifest=manifest,
                           event="eval", run_trial=failing_trial)
    except RuntimeError:
        pass
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    trials = event["details"]["batch_search"]["trials"]
    # The run raises, but the trial it ran is in the record: size, status and reason, with the clearing named as an
    # action rather than as a reading of memory (issue #124, issue #154).
    assert trials[0]["batch_size"] == 1 and trials[0]["status"] == "failed"
    assert "out of memory" in trials[0]["reason"]
    assert trials[0]["cache_cleared"]["cleared"] is False
    assert event["details"]["batch_search"]["adopted"] is None
    assert event["status"] == "error"

def test_the_eval_event_names_the_parts_of_the_cap_it_read(monkeypatch, tmp_path):
    run, reports = _run(tmp_path, monkeypatch, FakeModel)
    # Two loads on one card read different free memory, so the parts named for each side are that load's reading.
    # One number for both would name a budget neither load was read under (issue #83).
    reads = [(10 * GIB, 24 * GIB), (6 * GIB, 24 * GIB), (3 * GIB, 24 * GIB)]
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: reads.pop(0))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    monkeypatch.setattr(cli, "pinned_commit", lambda record, prov, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p"]))
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    monkeypatch.setattr(cli, "overrefusal_rate_full", lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})
    (run / "artifacts").mkdir()
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    # The artifact side names the parts from the same reading the load used, not from a second card reading.
    monkeypatch.setattr(cli, "load_artifact_model",
                        lambda source, **kwargs: (FakeModel(), kwargs.get("max_memory")))
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        FakeModel(), SimpleNamespace(name="tok")))

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "auto"]) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    read_under = event["details"]["read_under"]
    base_parts = read_under["base"]["weight_budget_parts"]["per_device"]["0"]
    edited_parts = read_under["edited"]["weight_budget_parts"]["per_device"]["0"]
    assert base_parts["weight_budget_used"] == 10 * GIB - HEADROOM
    assert edited_parts["weight_budget_used"] == 6 * GIB - HEADROOM
    assert base_parts["weight_budget_used"] != edited_parts["weight_budget_used"]
    # The headroom is named apart from the budget. The record does not call one number by both names.
    assert base_parts["activation_headroom_read_from_the_card_total"] == HEADROOM
    assert "weight budget" in read_under["base"]["note"]
    # The two loads consumed the two readings the test named for them. The reading left here belongs to
    # a step this test does not name, so the record cannot carry it as either load's cap (issue #154).
    assert len(reads) == 1
