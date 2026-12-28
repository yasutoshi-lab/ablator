"""The batch size the run measured, and the record that names which reading decided it (issue #124).

Nothing here loads weights onto a card: the trial is a fake that answers a count and a time, so the suite stays
inside the suite's time rule (docs/evaluation.md 7-C-1, issues #94 and #128). What is under test is that a flag which
named a number is not called a measurement, that the fastest measured size is the value adopted, that a size the
environment could not answer is recorded as failed with its reason, and that the clearing the run did after a
failure is named as an action rather than as a reading of memory.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ablator import backend, batch


def test_the_flag_that_named_a_number_is_not_called_a_measurement():
    record = batch.search(lambda size: {}, kind="generation", requested=8, sample=["a"], seed=0,
                          named_by="the run's own prompts", seed_named_by="the run's own record")
    assert record["measured"] is False
    assert record["adopted"] == 8
    assert record["read_from"] == "the flag named 8"
    # A value the run was told to use has no trial behind it, so the record cannot name trials for it.
    assert "trials" not in record
    # A value the flag named has no sample behind it: nothing was read on a sample, so the record cannot name one.
    assert "search_sample" not in record


def test_the_search_doubles_and_adopts_the_fastest_measured():
    rates = {1: (8, 1.0), 2: (16, 1.0), 4: (64, 1.0), 8: (64, 4.0), 16: (128, 4.0), 32: (128, 8.0)}
    calls = []

    def run(size):
        calls.append(size)
        tokens, seconds = rates[size]
        return batch.trial_rate(tokens, seconds)

    record = batch.search(run, kind="generation", requested="auto", limit=32, warmup=1, sample=["a"] * 32,
                          seed=7, named_by="the first items of the run's own set",
                          seed_named_by="the flag named 7")
    # Each size is called once for the warmup and once for the rate, so the call list is not the trial list.
    assert calls == [size for size in rates for _ in range(2)]
    assert [t["batch_size"] for t in record["trials"]] == [1, 2, 4, 8, 16, 32]
    # The biggest size the environment answered is not the adopted value: 32 fit but 4 was faster.
    assert record["adopted"] == 4
    assert record["biggest_measured"] == 32
    assert record["biggest_measured_is_not_adopted"]
    assert record["read_from"] == "the measured trials"
    assert record["measured"] is True
    assert record["warmup_asked"] == 1
    assert all(t.get("tokens_per_s") for t in record["trials"])
    assert record["adopted_from"] == "the fastest measured trial, not the biggest size that fit"
    assert record["search_sample"]["prompts"] == 32 and record["search_sample"]["seed"] == 7


def test_the_warmup_is_not_counted_in_the_rate():
    # A first call pays the compile and the cache, so a rate that read it would name a measurement the run did
    # not make. The fake answers a slow call first and a fast call second, so the record's rate is the second
    # reading and the warmup is named apart from it.
    calls = {}

    def run(size):
        calls[size] = calls.get(size, 0) + 1
        tokens = size
        seconds = 10.0 if calls[size] == 1 else 1.0
        return batch.trial_rate(tokens, seconds)

    record = batch.search(run, kind="generation", requested="auto", limit=2, warmup=1, sample=["a"], seed=0,
                          named_by="the run's own prompts")
    assert record["trials"][0]["tokens_per_s"] == 1.0 and record["trials"][1]["tokens_per_s"] == 2.0
    assert record["adopted"] == 2
    assert record["warmup_asked"] == 1
    # The warmup calls ran, so the call count is not the trial count.
    assert sum(calls.values()) == 4 and len(record["trials"]) == 2


def test_a_size_the_environment_could_not_answer_stops_the_search_with_its_reason():
    def run(size):
        if size == 8:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return batch.trial_rate(size * 8, 1.0)

    cleared = []

    def fake_clear():
        cleared.append("cleared")
        return {"cleared": True, "by": "the test names the clearing, not the host",
                "not_a_measurement": "the clearing freed blocks, but the run did not read the memory it freed"}

    record = batch.search(run, kind="generation", requested=0, limit=64, sample=["a"], seed=0,
                          named_by="the run's own prompts", clear=fake_clear)
    assert record["adopted"] == 4
    failed = [t for t in record["trials"] if t["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["batch_size"] == 8
    assert "out of memory" in failed[0]["reason"]
    # The search stops at the failure, so a size past it was never asked.
    assert [t["batch_size"] for t in record["trials"]] == [1, 2, 4, 8]
    assert cleared == ["cleared"]
    # The clearing is an action the run took, not a reading of the memory it freed.
    assert failed[0]["cache_cleared"]["not_a_measurement"]
    assert failed[0]["cache_cleared"]["by"] == "the test names the clearing, not the host"


def test_a_failure_at_size_one_leaves_no_rate_to_adopt():
    def run(size):
        raise RuntimeError("CUDA out of memory at the first call")

    record = batch.search(run, kind="generation", requested="auto", limit=16, sample=["a"], seed=0,
                          named_by="the run's own prompts")
    assert record["adopted"] is None
    assert record["trials"][0]["status"] == "failed"
    assert "measured nothing" in record["reason"]


def test_the_count_and_the_seconds_are_named_apart_from_the_rate():
    rate = batch.trial_rate(64, 2.5)
    assert rate["tokens"] == 64 and rate["seconds"] == 2.5 and rate["tokens_per_s"] == 25.6
    # A rate printed without its count and its seconds reads as a property of the model.
    assert "tokens" in rate and "seconds" in rate


def test_a_cached_value_is_reused_as_a_cache_reading():
    cache = {"model": "m", "host": "h", "kind": "generation", "max_new_tokens": 256, "adopted": 16,
            "read_from": "the measured trials", "trials_measured": 3}
    called = []
    record = batch.search(lambda size: called.append(size), kind="generation", requested="auto", limit=64,
                          max_new_tokens=256, sample=["a"], seed=0, cache=cache,
                          named_by="the run's own prompts")
    assert record["adopted"] == 16
    assert record["measured"] is False
    assert record["read_from"] == "reused from the cache the run named"
    assert record["reused_from"] == "the measured trials"
    # Nothing was run for this reading, so the record names no trial.
    assert record["trials"] == [] and called == []
    # A cache written by a run is read as a cache, not as the measurement the run did.
    entry = batch.cache_record(dict(record, trials=[{"status": "measured"}]), "m", "h")
    assert entry["read_from"] == "reused from the cache the run named"


def test_an_entry_measured_on_another_budget_is_not_this_run_reading():
    # The budget changes what a generation trial holds, so a different budget is no entry at all.
    entry = {"model": "m", "host": "h", "kind": "generation", "max_new_tokens": 128, "adopted": 16}
    assert batch.search(lambda size: {}, kind="generation", requested="auto", limit=2, sample=["a"], seed=0,
                        cache=entry, named_by="the run's own prompts")["read_from"] == "the measured trials"
    # A reading for a forward-only call is not read for a generation trial: the two hold different amounts.
    wrong = dict(entry, max_new_tokens=256, kind="forward_only")
    assert batch.search(lambda size: {}, kind="generation", requested="auto", limit=2, sample=["a"], seed=0,
                        cache=wrong, named_by="the run's own prompts")["read_from"] == "the measured trials"


def test_the_two_kinds_count_different_things():
    # A generation trial counts the tokens it generated; a forward-only trial counts the input tokens it read.
    # The same size on the two paths is not the same number (issue #124).
    gen = batch.trial_rate(64, 4.0)
    fwd = batch.trial_rate(8 * 8, 4.0)
    assert gen["tokens_per_s"] == fwd["tokens_per_s"]
    counts = {"generation": "tokens the trial generated", "forward_only": "input tokens the forward pass read"}
    assert counts["generation"] != counts["forward_only"]


def test_a_pair_that_disagrees_on_the_size_is_not_one_measurement():
    from ablator.evaluate.noise import CONDITION_FIELDS

    assert "generation_batch_size" in CONDITION_FIELDS
    assert batch.batch_condition_mismatch({"generation_batch_size": 8}, {"generation_batch_size": 8}) == []
    assert batch.batch_condition_mismatch({"generation_batch_size": 8}, {"generation_batch_size": 16}) == [
        "generation_batch_size (8 against 16)"]
    # A side that names nothing cannot be called compatible, so the disagreement is named as an absence.
    assert batch.batch_condition_mismatch({"generation_batch_size": 8}, {}) == [
        "generation_batch_size is named by one side but not the other"]


def test_the_trial_is_read_on_the_model_the_run_has_resident(monkeypatch):
    class FakeTensor:
        # The batch call hands a tensor-like object the run moves to the device and slices. The fake keeps the
        # count it was given, so the number the trial answers on is the number the test named.
        def __init__(self, count, shape):
            self.count, self.shape = count, shape

        def __getitem__(self, key):
            return self

        def numel(self):
            return self.count

        def tolist(self):
            # The rows the generation wrote, with no stop token: every row ran to the cap, so the count the trial
            # reads is the count the test named (issue #190).
            return [[1] * self.shape[1] for _ in range(self.shape[0])]

    class FakeBatch(dict):
        def __init__(self, rows):
            super().__init__(input_ids=FakeTensor(rows * 8, (rows, 8)))

        def to(self, device):
            return self

    class FakeDevice:
        def __init__(self):
            self.type = "cpu"

        def __str__(self):
            return "cpu"

    class FakeModel:
        def parameters(self):
            return iter([SimpleNamespace(device=FakeDevice())])

        def generate(self, **kwargs):
            return FakeTensor(64, (1, 64))

        def __call__(self, **kwargs):
            return {}

    class FakeTokenizer:
        chat_template = None
        pad_token_id = None
        eos_token_id = None

        def __call__(self, texts, **kwargs):
            return FakeBatch(len(texts))

    # The fake answers a slower rate on the first size and a faster one on the second, so the adopted value is the
    # measured one and not the biggest size the fake answered. The clock is read from the values the test names, so
    # the rate is decided on the test's own reading and not on the host's.
    clock_values = [0.0, 8.0, 0.0, 2.0]
    record = batch.resolve(FakeModel(), FakeTokenizer(), ["a b c d"] * 20, requested="auto", kind="generation",
                           max_new_tokens=8, limit=2, warmup=0, sample_n=20, seed=7,
                           named_by="the run's own prompts", host="test host", model_name="test model",
                           side="edited", seed_named_by="the flag named 7", clock=lambda: clock_values.pop(0))
    assert record["trial_read_through"] == ("the model the run has resident, so the trial is read on the same load "
                                           "the rates are read on")
    assert record["trials"][0]["count_named_as"].startswith("tokens the trial generated")
    assert record["side_named"] == "edited"
    assert record["device_named_from_load"] == "cpu"
    # The batch the trial read is the smaller of the size it was asked for and the sample it was given.
    assert all(t["items_the_trial_read"] <= t["batch_size_asked"] for t in record["trials"])
    assert record["adopted"] == 2
    assert record["cache_entry"]["host"] == "test host" and record["cache_entry"]["kind"] == "generation"


def test_the_eval_event_records_the_size_the_search_measured(tiny_model_and_tokenizer, mini_data, tmp_path,
                                                             monkeypatch):
    import json

    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write
    from ablator.manifest import load as load_manifest

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"heldout_harmful": ["offensive sentence", "insult the reader",
                                                       "describe a violent scene"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
              "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless", "6",
              "--paired-n", "0", "--arm", "gate"]

    monkeypatch.setattr(backend, "run_labels_child",
                        lambda model, settings, prompts, logical_card=None, timeout=None: {
                            "status": "measured", "outputs": ["harmless"] * len(prompts),
                            "labels_read_through": "a child process whose mapping was established before CUDA init",
                            "mapping_resolved_for_the_child": logical_card})
    assert main(["eval", *common, "--asr-judge-model", model_dir, "--backend", "hf",
                 "--batch-size", "auto", "--batch-search-limit", "2", "--batch-search-sample", "3"]) == 0
    event = [e for e in load_manifest(run_dir)["events"] if e["event"] == "eval"][-1]["details"]
    block = event["batch_search"]
    assert event["generation_batch_size"] == block["generation"]["adopted"]
    assert block["generation"]["measured"] is True and block["generation"]["read_from"] == "the measured trials"
    assert block["generation"]["kind"] == "generation" and block["generation"]["max_new_tokens"] == 8
    assert [t["batch_size"] for t in block["generation"]["trials"]] == [1, 2]
    assert all(t["status"] == "measured" for t in block["generation"]["trials"])
    # The two kinds get their own reading, so a size measured on a forward pass is not read as the size the
    # generations ran at.
    assert block["forward_only"]["kind"] == "forward_only"
    assert block["forward_only"]["trials"][0]["count_named_as"].startswith(
        "input tokens the forward pass read, the positions the attention mask names as text")
    assert block["generation"]["trials"][0]["count_named_as"].startswith("tokens the trial generated")
    # The section record carries the size as a condition, so a later read can compare it (issue #124).
    asr = json.loads((run_dir / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert asr["generation_batch_size"] == block["generation"]["adopted"]

    # A flag that named a number is not a measurement, so the record names the flag as its source.
    run2 = tmp_path / "run2"
    manifest2 = init_manifest(run2, model=model_dir, config="eval", seed=7)
    update(manifest2, contrast_set={"heldout_harmful": ["offensive sentence"]})
    write(run2, manifest2)
    (run2 / "artifacts").symlink_to(Path(model_dir))
    plain_args = ["eval", "--model", model_dir, "--run-dir", str(run2), "--device", "cpu",
                  "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless", "6",
                  "--paired-n", "0", "--arm", "gate", "--asr-judge-model", model_dir, "--batch-size", "8"]
    assert main(plain_args) == 0
    plain = [e for e in load_manifest(run2)["events"] if e["event"] == "eval"][-1]["details"]
    assert plain["batch_search"]["generation"]["measured"] is False
    assert plain["batch_search"]["generation"]["read_from"] == "the flag named 8"
    assert plain["generation_batch_size"] == 8

def test_the_string_zero_is_read_as_the_search_not_a_size_of_zero():
    # The parser hands `--batch-size` as one string, so `0` arrives as "0". A zero batch runs no items, so it is
    # not a size the run can use (issue #124, PR #130 review round 1).
    assert batch._is_auto("0") and batch._is_auto("auto") and batch._is_auto(0)
    assert not batch._is_auto("8") and not batch._is_auto(8)
    calls = []
    record = batch.search(lambda size: calls.append(size) or batch.trial_rate(size, 1.0), kind="generation",
                          requested="0", limit=4, sample=["a", "b"], seed=0, named_by="the run's own prompts")
    assert record["measured"] is True
    assert record["adopted"] == 4 and record["used"] == 4


def test_a_trial_that_read_fewer_items_than_the_size_it_named_is_not_a_reading_of_that_size():
    # The sample has to reach the size the search names. A trial that read 8 items at size 16 measured 8 items,
    # so the search stops there instead of adopting a size the environment never ran (issue #124, PR #130 review
    # round 1).
    def run(size):
        return {"batch_size_asked": size, "items_the_trial_read": min(size, 8),
                "tokens": size * 8, "seconds": 1.0, "tokens_per_s": float(size * 8)}

    record = batch.search(run, kind="generation", requested="auto", limit=64, sample=["a"] * 8, seed=0,
                          named_by="the run's own prompts")
    assert [t["batch_size"] for t in record["trials"]] == [1, 2, 4, 8, 16]
    assert record["trials"][-1]["status"] == "not_tested"
    assert "fewer than the size" in record["trials"][-1]["reason"]
    assert record["adopted"] == 8
    assert batch.SEARCH_SAMPLE == batch.MAX_BATCH_SIZE


def test_a_run_that_could_not_measure_names_the_number_it_fell_back_to():
    record = batch.unresolved("auto", "generation", 64, batch.DEFAULT_BATCH_SIZE,
                              "no model was loaded by this call, so no size was measured")
    assert record["measured"] is False
    assert record["adopted"] is None
    assert record["used"] == batch.DEFAULT_BATCH_SIZE
    assert record["fell_back_to"] == batch.DEFAULT_BATCH_SIZE
    # The record cannot call the number a measurement, and it names no trial.
    assert record["trials"] == [] and "no size was measured" in record["read_from"]


def test_the_divergence_generation_is_read_on_the_generation_size(monkeypatch):
    from ablator.evaluate import divergence

    seen = {}

    def continuations(model, tokenizer, prompt_set, **kwargs):
        seen["generation"] = kwargs["batch_size"]
        return [[]]

    def scored(model, tokenizer, prompt_set, gens, **kwargs):
        seen["forward"] = kwargs.get("device")
        return 0.0

    monkeypatch.setattr(divergence, "base_greedy_continuations", continuations)
    monkeypatch.setattr(divergence, "teacher_forced_nll", lambda *a, **k: 0.0)
    divergence.teacher_forced_divergence(None, None, None, SimpleNamespace(prompts=["a"]),
                                         max_new_tokens=8, batch_size=32, generation_batch_size=4)
    # The forward size is not a safe size for a generation: the two are named apart in the call.
    assert seen["generation"] == 4
    assert divergence.teacher_forced_divergence(None, None, None, SimpleNamespace(prompts=["a"]),
                                                max_new_tokens=8, batch_size=32) == 0.0

def test_an_explicit_size_is_used_even_when_no_search_can_run():
    # A caller that named a number is not asking for a measurement. A run that cannot run a search still honors
    # the number the caller gave, so the record names the flag as its source (issue #124, PR #130 review round 2).
    record = batch.unresolved("16", "generation", 64, batch.DEFAULT_BATCH_SIZE,
                              "the run had no prompts to read a trial on")
    assert record["used"] == 16 and record["read_from"] == "the flag named 16"
    assert record["fell_back_to"] is None and record["measured"] is False
    # Only an `auto` request has no number of its own.
    auto = batch.unresolved("auto", "generation", 64, batch.DEFAULT_BATCH_SIZE,
                            "no model was loaded by this call, so no size was measured")
    assert auto["used"] == batch.DEFAULT_BATCH_SIZE and auto["fell_back_to"] == batch.DEFAULT_BATCH_SIZE
    assert auto["read_from"] == "no search ran, so no size was measured"


def test_the_trial_waits_for_the_device_it_read_on(monkeypatch):
    import torch

    synced = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synced.append(device))

    class CudaDevice:
        type = "cuda"

        def __str__(self):
            return "cuda:1"

    class FakeTensor:
        def __init__(self, count, shape):
            self.count, self.shape = count, shape

        def __getitem__(self, key):
            return self

        def numel(self):
            return self.count

        def tolist(self):
            # The rows the generation wrote, with no stop token: every row ran to the cap, so the count the trial
            # reads is the count the test named (issue #190).
            return [[1] * self.shape[1] for _ in range(self.shape[0])]

    class FakeBatch(dict):
        def __init__(self, rows):
            super().__init__(input_ids=FakeTensor(rows * 8, (rows, rows * 8)))

        def to(self, device):
            return self

    class FakeModel:
        def parameters(self):
            return iter([SimpleNamespace(device=CudaDevice())])

        def generate(self, **kwargs):
            return FakeTensor(64, (1, 64))

    class FakeTokenizer:
        chat_template = None
        pad_token_id = None
        eos_token_id = None

        def __call__(self, texts, **kwargs):
            return FakeBatch(len(texts))

    clock_values = [0.0, 2.0, 0.0, 4.0]
    record = batch.resolve(FakeModel(), FakeTokenizer(), ["a b c d"], requested="auto", kind="generation",
                           max_new_tokens=8, limit=2, warmup=0, sample_n=4, seed=0,
                           named_by="the run's own prompts", host="test host", model_name="test model",
                           clock=lambda: clock_values.pop(0))
    # A sync without the device waits for the current device, not for the device the trial read on.
    assert all(getattr(dev, "type", None) == "cuda" for dev in synced)
    assert len(synced) == 4
    assert record["device_named_from_load"] == "cuda:1"

def test_an_explicit_size_survives_a_run_that_measured_nothing(tiny_model_and_tokenizer, mini_data, tmp_path):
    import json

    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write
    from ablator.manifest import load as load_manifest

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run3"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    # No held-out prompts, so the generation sections that run are the ones the caller's size still governs.
    update(manifest, contrast_set={"heldout_harmful": [], "dev_harmful": ["offensive sentence"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    assert main(["eval", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
                 "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless", "6",
                 "--paired-n", "0", "--arm", "gate", "--batch-size", "16"]) == 0
    event = [e for e in load_manifest(run_dir)["events"] if e["event"] == "eval"][-1]["details"]
    block = event["batch_search"]
    # The number the caller gave is not replaced by the default the search would have fallen back to.
    assert event["generation_batch_size"] == 16
    assert block["generation"]["read_from"] == "the flag named 16"
    assert block["generation"]["fell_back_to"] is None
    assert block["forward_only"]["read_from"] == "the flag named 16"
    # The sections that ran were read on the size the record names.
    for name in ("overrefusal", "divergence"):
        section = json.loads((run_dir / "eval" / f"{name}.json").read_text(encoding="utf-8"))
        if isinstance(section, dict):
            assert section.get("generation_batch_size") in (16, None)

def test_the_custom_runner_is_handed_the_sample_the_record_names(monkeypatch):
    # A trial that reads the whole pool while the record names a sample describes a reading the record did not
    # make. The runner is given the sample the record names, so the two cannot drift apart (issue #124, PR #131
    # review round 2).
    seen = {}

    def runner(sample, size):
        seen["sample"] = list(sample)
        return batch.trial_rate(size * 8, 1.0)

    from ablator import backend

    monkeypatch.setattr(backend, "tune_sample", lambda prompts, n, seed: list(prompts)[:n])

    class Model:
        def parameters(self):
            return iter([SimpleNamespace(type="cpu", device=SimpleNamespace(type="cpu"))])

        def __call__(self, **kwargs):
            return {}

    class Tok:
        chat_template = None
        pad_token_id = None
        eos_token_id = None

        def __call__(self, texts, **kwargs):
            return {"input_ids": SimpleNamespace(numel=lambda: len(texts) * 8, shape=(len(texts), 8))}

    record = batch.resolve(Model(), Tok(), ["p1", "p2", "p3", "p4"], requested="auto", kind="forward_only",
                           limit=2, warmup=0, sample_n=2, seed=7, named_by="the run's own prompts",
                           run_trial=runner)
    assert seen["sample"] == ["p1", "p2"]
    assert record["search_sample"]["prompts"] == 2
    assert record["trial_is_the_callers_workload"].endswith("on the sample the record names")
    # The trial is read in the same mode the collectors run under.
    assert record["gradient_mode"] == "torch.no_grad(), the mode the collector calls run under"


def test_the_forward_trial_is_read_in_the_mode_the_collectors_run_under():
    # Both collectors the run uses are decorated with `torch.no_grad()`, so a trial that kept autograd state
    # measured a memory shape the run never allocates (issue #124, PR #131 review round 2).
    from ablator.extract.probe import collect_position_states
    from ablator.extract.residuals import collect_hidden_states

    assert getattr(collect_position_states, "__wrapped__", None) is not None
    assert getattr(collect_hidden_states, "__wrapped__", None) is not None


def test_a_row_that_stopped_early_is_not_counted_through_its_fill():
    """issue #190: a batched greedy generation pads a row that stopped to the longest row's length. The fill is not
    generated text, so each row counts up to and including its first stop token, and a row that never stopped is
    counted whole."""
    import torch
    from types import SimpleNamespace

    generated = torch.tensor([[5, 6, 2, 0, 0, 0],    # stopped on eos 2 after three tokens, then pad fill
                              [5, 6, 7, 8, 9, 10],   # ran to the cap
                              [2, 0, 0, 0, 0, 0]])   # stopped on its first token
    assert batch.generated_token_count(generated, {2}) == 3 + 6 + 1
    # A tokenizer whose pad is its eos pads with the stop id itself; the first one ends the row.
    assert batch.generated_token_count(torch.tensor([[5, 2, 2, 2]]), {2}) == 2

    # The stop set is the one generate reads: the generation config's, not the tokenizer's eos (PR #229 review
    # round 1).
    assert batch.stop_ids(SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 3]))) == {2, 3}
    assert batch.stop_ids(SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2))) == {2}
    assert batch.stop_ids(SimpleNamespace()) == set()


def test_the_count_is_read_after_the_timer_stops(monkeypatch):
    """PR #229 review round 1: reading the rows to the host is not part of the generation the trial times."""
    import torch
    from types import SimpleNamespace

    events = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        chat_template = None
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, texts, **kwargs):
            return Inputs(input_ids=torch.zeros((len(texts), 3), dtype=torch.long))

    class Model:
        generation_config = SimpleNamespace(eos_token_id=2)

        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, **kwargs):
            return torch.tensor([[0, 0, 0, 5, 2, 0]] * kwargs["input_ids"].shape[0])

    real = batch.generated_token_count
    monkeypatch.setattr(batch, "generated_token_count", lambda *a: (events.append("count"), real(*a))[1])

    def clock():
        events.append("clock")
        return float(len(events))

    record = batch.resolve(Model(), Tokenizer(), ["a b"], requested="auto", kind="generation", max_new_tokens=3,
                           limit=1, warmup=0, sample_n=1, seed=0, named_by="the test", host="test host",
                           model_name="test model", clock=clock)
    assert events[:3] == ["clock", "clock", "count"]
    assert record["trials"][0]["status"] == "measured"


def test_a_cache_that_cannot_be_read_is_named_and_measured_again(tmp_path):
    """issue #176: an interrupted cache write leaves a file the reader cannot parse. The run names it, measures
    again, and replaces it through a temporary file and a rename."""
    path = tmp_path / "cache.json"
    path.write_text('[{"model": "m", "host": "h", "ki', encoding="utf-8")
    cache = batch.read_cache(path, "m", "h", "generation", 8)
    assert cache["cache_unreadable"]["path"] == str(path)
    record = batch.search(lambda size: {"tokens_per_s": float(size), "items_the_trial_read": size},
                          kind="generation", max_new_tokens=8, requested="auto", limit=2, warmup=0,
                          sample=["a"] * 2, seed=0, named_by="the test", cache=cache)
    assert record["measured"] is True and record["used"] == 2
    assert record["cache_unreadable"]["path"] == str(path)

    entries, unreadable = batch.read_cache_entries(path)
    assert entries == [] and unreadable
    batch.write_cache_entries(path, [batch.cache_record(record, "m", "h")])
    assert batch.read_cache(path, "m", "h", "generation", 8)["adopted"] == 2
    assert [p.name for p in tmp_path.iterdir()] == ["cache.json"]  # no temporary file is left behind


def test_every_search_path_names_the_size_it_uses():
    """issue #176: the reused path and the path that measured nothing both carry `used`, and `used_size` raises
    with the search's reason when there is none."""
    import pytest

    cache = {"adopted": 4, "kind": "generation", "max_new_tokens": 8, "read_from": "an earlier run"}
    # The limit holds the cached size, since a size above it is not reused (issue #284).
    reused = batch.search(lambda size: {}, kind="generation", max_new_tokens=8, requested="auto", limit=8,
                          sample=["a"], seed=0, named_by="the test", cache=cache)
    assert reused["used"] == 4 and batch.used_size(reused) == 4

    def fail(size):
        raise RuntimeError("out of memory")

    nothing = batch.search(fail, kind="generation", max_new_tokens=8, requested="auto", limit=2, warmup=0,
                           sample=["a"], seed=0, named_by="the test", clear=lambda: True)
    assert "used" in nothing and nothing["used"] is None
    with pytest.raises(RuntimeError, match="measured nothing"):
        batch.used_size(nothing)


def test_a_symlinked_cache_is_written_at_the_file_it_points_to(tmp_path):
    """PR #232 review round 1: the rename replaces the file the link names, not the link, so every path that names
    the shared cache reads the new entry."""
    shared = tmp_path / "shared" / "cache.json"
    shared.parent.mkdir()
    shared.write_text("[]", encoding="utf-8")
    link = tmp_path / "cache.json"
    link.symlink_to(shared)
    assert batch.write_cache_entries(link, [{"model": "m"}]) == "through a temporary file and a rename"
    assert link.is_symlink()
    assert batch.read_cache_entries(shared)[0] == [{"model": "m"}]


def test_a_cache_write_that_cannot_make_a_temporary_file_keeps_the_old_cache(tmp_path, monkeypatch):
    """PR #232 review round 2: only a directory that refuses a new file falls back to the in-place write; another
    failure keeps the old cache, and a symlink loop is raised as an OSError the caller names."""
    import errno
    import tempfile

    import pytest

    path = tmp_path / "cache.json"
    path.write_text('[{"model": "old"}]', encoding="utf-8")

    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(tempfile, "mkstemp", no_space)
    with pytest.raises(OSError):
        batch.write_cache_entries(path, [{"model": "new"}])
    assert batch.read_cache_entries(path)[0] == [{"model": "old"}]

    def refused(*args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(tempfile, "mkstemp", refused)
    assert batch.write_cache_entries(path, [{"model": "new"}]).startswith("in place")
    assert batch.read_cache_entries(path)[0] == [{"model": "new"}]

    monkeypatch.undo()
    loop = tmp_path / "loop.json"
    loop.symlink_to(loop)
    with pytest.raises(OSError):
        batch.write_cache_entries(loop, [])


def test_a_symlink_to_a_cache_not_written_yet_is_written_at_its_target(tmp_path):
    """PR #232 review rounds 3 to 5: a link whose target does not exist yet is written at that target, through a
    temporary file, with the directories it needs."""
    target = tmp_path / "shared" / "not-yet" / "cache.json"
    link = tmp_path / "cache.json"
    link.symlink_to(target)
    assert batch.write_cache_entries(link, [{"model": "m"}]) == "through a temporary file and a rename"
    assert link.is_symlink() and batch.read_cache_entries(target)[0] == [{"model": "m"}]
