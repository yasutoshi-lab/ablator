"""The cap a load read, the file that cannot fit under it, and the trials a run must not lose (issue #154).

Nothing here reads weights: the loaders are patched, so the suite stays inside the 10 分 rule (docs/evaluation.md
7-C-1, issues #94 and #128). No card is read: the numbers the tests weigh are the readings the test names, so the
suite does not claim a GPU measurement on a runner that has no GPU.

A shard file is assigned to a device as a unit. A weight budget is the amount held for weights; activations are
held outside it. The record keeps the two apart, and it keeps each trial the search ran even when the run raises.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import transformers

from ablator import cli, heal, provenance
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


def test_a_shard_file_larger_than_the_per_device_budget_is_not_read_as_an_enforced_cap(monkeypatch, tmp_path):
    artifact = tmp_path / "artifacts"
    artifact.mkdir()
    (artifact / "model-00001-of-00002.safetensors").write_bytes(b"x" * 4096)
    (artifact / "model-00002-of-00002.safetensors").write_bytes(b"y" * 9000)
    # The loader selects the files the index names, so the record names the index as the source of the selection
    # (issue #154, PR #156 review round 5).
    (artifact / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 13096}, "weight_map": {"a": "model-00001-of-00002.safetensors",
                                                           "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8")
    shard = provenance.largest_shard_file(artifact)
    assert shard["file"] == "model-00002-of-00002.safetensors" and shard["size_bytes"] == 9000
    assert "selected by the index the run read (model.safetensors.index.json)" in shard["read_from"]

    # A pytorch checkpoint is a format the loader supports, so its files are read too.
    pytorch = tmp_path / "pytorch"
    pytorch.mkdir()
    (pytorch / "pytorch_model-00001-of-00002.bin").write_bytes(b"z" * 15000)
    (pytorch / "pytorch_model-00002-of-00002.bin").write_bytes(b"w" * 8000)
    (pytorch / "pytorch_model.bin.index.json").write_text(json.dumps(
        {"weight_map": {"a": "pytorch_model-00001-of-00002.bin", "b": "pytorch_model-00002-of-00002.bin"}}),
        encoding="utf-8")
    read = provenance.largest_shard_file(pytorch)
    assert read["file"] == "pytorch_model-00001-of-00002.bin" and read["size_bytes"] == 15000
    assert "pytorch_model.bin.index.json" in read["read_from"]

    # Without an index, a file in the dir that the loader does not resolve to is not a shard the run read.
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "adapter.safetensors").write_bytes(b"q" * 40000)
    assert provenance.largest_shard_file(stray) is None
    assert "the device map assigns modules, not files" in shard["is_not_the_unit_the_device_map_moves"]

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
    assert "9000" in row["shard_note"] and "bigger than the weight budget for 0" in row["shard_note"]
    assert "does not claim which device" in row["shard_note"]
    # A string budget is not a number the record can compare, so the note names it as not compared instead of
    # claiming the file fits (issue #154, PR #156 review round 2).
    string_parts = {"per_device": {"cpu": {"requested_by_the_environment": "4GiB", "weight_budget_used": "4GiB"}}}
    row2 = provenance.cap_record("auto", {"cpu": "4GiB"}, loaded=True, parts=string_parts, largest_shard=shard)
    assert "cannot compare as a number" in row2["shard_note"]
    assert "the file is bigger than the weight budget for 0" in row["shard_note"]
    # A budget the record compared and found equal is not a budget the file is bigger than (issue #154, PR #156
    # review round 3).
    equal_parts = {"per_device": {"cpu": {"weight_budget_used": 9000},
                                  "0": {"weight_budget_used": 20_000, "requested_by_the_environment": "20GiB"}}}
    row3 = provenance.cap_record("auto", {0: 20_000, "cpu": 9000}, loaded=True, parts=equal_parts,
                                 largest_shard=shard)
    assert "the file fits inside the weight budget for 0" in row3["shard_note"]
    assert "the file equals the weight budget for cpu" in row3["shard_note"]
    assert "the file is bigger than the weight budget for 0" in row["shard_note"]
    # The record names only what it read as a number, and it does not claim a fit for a budget it could not read.
    assert "Only the budgets the record read as numbers" in row3["shard_note"]
    # The record names the dir it read. A repo id that resolves to no cache entry names no file (issue #154, PR
    # #156 review round 3).
    # The record names the snapshot the loader resolved, not a path the test built in the default home dir. The
    # cache location the loader uses comes from the hub library, so the test names that reading (issue #154, PR #156
    # review round 4).
    import huggingface_hub

    entry = tmp_path / "hub" / "models--org--model" / "snapshots" / "deadbeef"
    entry.mkdir(parents=True)
    (entry / "model-00001-of-00002.safetensors").write_bytes(b"z" * 15000)
    (entry / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors"}}), encoding="utf-8")
    seen_rev = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, revision=None, **kw: (seen_rev.append(revision), entry)[1])
    resolved = provenance.largest_shard_file("org/model", revision="deadbeef")
    assert resolved and resolved["size_bytes"] == 15000
    assert "the cache entry the loader resolved" in resolved["read_from"]
    assert seen_rev == ["deadbeef"]

    # A ref the cache cannot answer is not a snapshot the run read, so the record names no file for it.
    def unanswerable(repo, revision=None, **kw):
        raise OSError("cache entry for the requested revision was not found")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", unanswerable)
    missing = provenance.largest_shard_file("org/model", revision="main")
    assert missing is None or "could not answer the snapshot" in missing["read_from"]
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
    # A completed eval that an earlier call recorded. The failure record must not take its place for a reader that
    # picks the latest eval event (issue #154, PR #156 review round 3).
    manifest_mod.append_event(run, manifest, "eval", arm="gate", generation_budget=64, heldout_sha="abc")

    def failing_trial(sample, size):
        raise RuntimeError("CUDA out of memory at the first call")

    args = SimpleNamespace(batch_size="auto", max_new_tokens=64, batch_search_limit=4, batch_search_warmup=1,
                           batch_search_sample=8, batch_search_cache=None, model="m", seed=7)
    # The device the record names is the one the trial ran on. A fake that cannot answer it would make the record
    # name a device the test never read. The test names its own device state: no card is visible, so the clearing is
    # named as an action that freed nothing, not as a reading of the host's memory.
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fake_model = SimpleNamespace(name="model", parameters=lambda: iter([SimpleNamespace(device=torch.device("cpu"))]))
    try:
        cli._resolve_batch(args, fake_model, SimpleNamespace(name="tok"), ["p1"], "generation",
                           "the run's own prompts", 7, "the run's own record", run_dir=run, manifest=manifest,
                           event="eval", run_trial=failing_trial)
    except RuntimeError:
        pass
    events = manifest_mod.load(run)["events"]
    # The trial record is not written under the name a reader picks as the completed eval. A reader that takes the
    # latest `eval` event without checking its status would otherwise lose the earlier eval's conditions (issue
    # #154, PR #156 review round 3).
    event = [e for e in events if e["event"] == "batch_search"][-1]
    trials = event["details"]["batch_search"]["trials"]
    # The run raises, but the trial it ran is in the record: size, status and reason, with the clearing named as an
    # action rather than as a reading of memory (issue #124, issue #154).
    assert trials[0]["batch_size"] == 1 and trials[0]["status"] == "failed"
    assert "out of memory" in trials[0]["reason"]
    assert trials[0]["cache_cleared"]["cleared"] is False
    assert event["details"]["batch_search"]["adopted"] is None
    assert event["status"] == "error" and event["details"]["for_event"] == "eval"
    # The earlier eval stays the eval a reader reads.
    assert [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]["details"]["heldout_sha"] == "abc"

def test_the_eval_event_names_the_parts_of_the_cap_it_read(monkeypatch, tmp_path):
    run, reports = _run(tmp_path, monkeypatch, FakeModel)
    # Two loads on one card read different free memory, so the parts named for each side are that load's reading.
    # One number for both would name a budget neither load was read under (issue #83).
    reads = [(10 * GIB, 24 * GIB), (6 * GIB, 24 * GIB), (3 * GIB, 24 * GIB)]
    monkeypatch.setattr(provenance.torch.cuda, "mem_get_info", lambda idx=0: reads.pop(0))
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "20GiB", "cpu": "64GiB"}')
    # The base the call pins before loading is the revision the shard reading resolves against (issue #70, PR #95
    # review round 20), so the record names that revision as part of the source it read.
    monkeypatch.setattr(cli, "pinned_commit", lambda record, prov, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "deadbeef"}, "deadbeef"))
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

def test_the_shard_size_is_named_for_the_model_the_call_loaded(monkeypatch, tmp_path):
    run, reports = _run(tmp_path, monkeypatch, FakeModel)
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"cpu": "4GiB"}')
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    seen = []
    # The revision the call pinned before loading is part of the source the record names (issue #154, PR #156
    # review round 3, and the same rule as issue #70, PR #95 review round 20).
    monkeypatch.setattr(cli, "pinned_commit", lambda record, prov, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "deadbeef"}, "deadbeef"))
    monkeypatch.setattr(cli, "largest_shard_file",
                        lambda source, revision=None: seen.append(f"{source}@{revision}" if revision else str(source)) or None)
    # The reconstruction path reads no artifact, so the shard size can only be named for the model this call loaded
    # through the mapping (issue #154, PR #156 review round 2).
    fake_direction = SimpleNamespace(dim=lambda: 1, shape=[0])
    fake_direction.to = lambda device: fake_direction
    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: fake_direction)
    # The reconstruction path reads the direction file the edit ran on, so the run holds one; its content is
    # the stub above (issue #710).
    (run / "direction").mkdir(exist_ok=True)
    (run / "direction" / "direction.safetensors").write_bytes(b"")
    monkeypatch.setattr(cli, "find_edit_modules", lambda model, moe_experts="shared", targets="out", **path_read: {"attn": [], "mlp": [], "fused": [], "moe_experts": moe_experts})
    monkeypatch.setattr(cli, "real_device", lambda model: "cpu")
    monkeypatch.setattr(cli, "reproduced_recorded_edit", lambda *a, **k: None)
    monkeypatch.setattr(cli, "kernel_weights", lambda n, cfg: [])
    monkeypatch.setattr("ablator.edit.search.apply_final_edit", lambda *a, **k: None)
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    monkeypatch.setattr(cli, "overrefusal_rate_full", lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})
    manifest = manifest_mod.load(run)
    manifest_mod.update(manifest, edit={"arm": "gate", "op": "removal", "rank": 1, "alpha_attn": 1.0,
                                        "alpha_mlp": 1.0, "kernel": {}})
    manifest_mod.write(run, manifest)
    model = FakeModel()
    model.config = SimpleNamespace(architectures=["FakeModel"], model_type="fake", num_hidden_layers=3)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda source, revision=None, **kw: (
        model, SimpleNamespace(name="tok")))
    monkeypatch.setattr("torch.tensor", lambda *a, **k: [])

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "auto"]) == 0
    # Both sides read through the mapping here, so both name the same source. The record cannot name an artifact
    # this call did not read (issue #154, PR #156 review round 2).
    assert seen == ["m@deadbeef", "m@deadbeef"]

    # The artifact path names the artifact it actually read.
    seen.clear()
    (run / "artifacts").mkdir()
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kwargs: (model, kwargs.get("max_memory")))
    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", "auto"]) == 0
    # The artifact is read as it stands, so no revision is named for it; the base side names the revision it
    # pinned (issue #154, PR #156 review round 3).
    assert seen[-1] == str(run / "artifacts") and seen[0] == "m@deadbeef"

def test_heal_names_the_artifact_it_loaded_and_not_a_shard_it_read_nothing_from(monkeypatch, tmp_path):
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest_mod.init_manifest(run, model="m", config="heal")
    (run / "artifacts").mkdir()
    # heal trains on the artifact, and an empty dir holds none (issue #709).
    (run / "artifacts" / "config.json").write_text("{}")
    _weights(run / "artifacts")
    seen = []

    def fake_shard(source, revision=None):
        source = str(source)
        seen.append(f"{source}@{revision}" if revision else source)
        # The fake answers only for the dir the run read. A repo id is not a dir on disk, so nothing is read there.
        return None if "artifacts" not in source else {"file": "model.safetensors", "size_bytes": 9000,
                                                       "files_read": 1, "read_from": "the fake the test built",
                                                       "is_not_the_unit_the_device_map_moves": "the test names it"}

    monkeypatch.setattr(cli, "largest_shard_file", fake_shard)
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kwargs: (FakeModel(), kwargs.get("max_memory")))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: SimpleNamespace(name="tok")))
    monkeypatch.setattr(heal, "train_lora", lambda model, tokenizer, pairs, **kw: {"saved": str(kw["out_dir"])})
    monkeypatch.setattr(heal, "trigger", lambda before, **k: {"candidate": True, "fired": [], "checked": {},
                                                              "thresholds": {}})
    monkeypatch.setattr(heal, "compose_eval", lambda run_dir, manifest: {})
    (run / "eval" / "paired").mkdir(parents=True)
    (run / "eval" / "paired" / "pairs.jsonl").write_text(json.dumps(
        {"prompt": "p", "base": "ok", "edited": "the the the the the the"}, ensure_ascii=False) + "\n",
        encoding="utf-8")

    assert main(["heal", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--train", "--device", "auto"]) == 0
    # The model that gets trained is the edited one, so the shard size the record can name is the artifact's. The
    # base is not read here, so nothing from the base is named (issue #154, PR #156 review round 2).
    assert seen == [str(run / "artifacts")]
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "heal"][-1]
    assert event["details"]["read_under"]["read"]["largest_shard_file"]["read_from"] == "the fake the test built"

    seen.clear()
    assert main(["heal", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--device", "auto"]) == 0
    # A heal that trained nothing loaded no model, so the record names no shard for it.
    assert seen == []
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "heal"][-1]
    assert event["details"]["read_under"]["loaded_by_this_call"] is False

def test_the_record_names_the_file_the_loader_resolves_to_first(monkeypatch, tmp_path):
    both = tmp_path / "both"
    both.mkdir()
    (both / "model.safetensors").write_bytes(b"a" * 3000)
    (both / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors"}}), encoding="utf-8")
    (both / "model-00001-of-00002.safetensors").write_bytes(b"b" * 9000)
    # The dir holds a single weight file and an index. The loader takes the single file, so the record cannot name
    # the index's shard as the file the load read (issue #154, PR #156 review round 6).
    read = provenance.largest_shard_file(both)
    assert read["file"] == "model.safetensors" and read["size_bytes"] == 3000
    assert "resolves to first" in read["read_from"]

    # An index the run cannot read is named as a reading that failed. It does not stop the record, and the loader
    # would have taken the single weight file before it (issue #154, PR #156 review round 6).
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "model.safetensors.index.json").write_text("{ not json", encoding="utf-8")
    assert provenance.largest_shard_file(broken) is None

    only = tmp_path / "only"
    only.mkdir()
    (only / "model.safetensors.index.json").write_text("{ not json", encoding="utf-8")
    (only / "model.safetensors").write_bytes(b"c" * 4000)
    assert provenance.largest_shard_file(only)["file"] == "model.safetensors"


def _weights(artifacts):
    """A weights file the artifact check reads as complete; the loader itself is a stub (issue #709)."""
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(artifacts / "model.safetensors"))
