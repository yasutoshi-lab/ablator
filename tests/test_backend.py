"""The backend the evaluation generation read through, and what the tuner weighed to pick it (issue #125).

Nothing here reads weights: the engine factory and the throughput measurement are fakes, so the suite stays
inside the suite's time rule (docs/evaluation.md 7-C-1, issues #94 and #128). What is under test is that a candidate decided on
the environment is recorded as the environment the run read, that the fastest measured is the value adopted, and
that a path which ran as a fallback is not called the backend the flag named.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablator import backend
from ablator.evaluate.noise import CONDITION_FIELDS

GIB = 2 ** 30
# The head counts a tensor split has to divide, named by the test (issue #693).
HEADS = {"num_attention_heads": 32, "num_key_value_heads": 8, "read_from": "named by the test"}


REAL_VLLM_UNUSABLE = backend.vllm_unusable


@pytest.fixture(autouse=True)
def _a_host_without_vllm(monkeypatch):
    # The host is named here, not read from the venv the tests run in: one that holds vLLM (issue #817 installs it
    # from vendor/) is not the host these tests describe. A test that means a host with vLLM says so.
    monkeypatch.setattr(backend, "vllm_unusable", lambda: "vllm is not importable in this environment")


def snap(cards, ram_gib=46, at=1000.0):
    return {"gpus": [{"index": i, "free_bytes": free, "total_bytes": total,
                      "headroom_bytes": backend.headroom_bytes(total)}
                     for i, (free, total) in enumerate(cards)],
            "ram_available_bytes": ram_gib * GIB, "read_at": at, "clock": "monotonic",
            "device_count": len(cards)}


def fake_engine(settings):
    return SimpleNamespace(settings=settings)


def test_the_share_is_asked_only_of_a_card_that_can_hold_it():
    # A tensor split puts the same number of layers on each card it is given, so an equal share is only asked of
    # a card that can hold it after the headroom. A card that cannot is not handed the same number: the split that
    # fits a smaller card is the pipeline split (issue #125).
    s = snap([(11 * GIB, 12 * GIB), (24 * GIB, 49 * GIB)])
    plan = backend.split_plan(s, 40 * GIB, heads=HEADS)
    assert plan["tensor_parallel_size"] == 1
    assert plan["pipeline_parallel_size"] == 2
    assert 0 in plan["cards_that_cannot_hold_the_equal_share"]
    even = snap([(30 * GIB, 49 * GIB), (30 * GIB, 49 * GIB)])
    assert backend.split_plan(even, 40 * GIB, heads=HEADS)["tensor_parallel_size"] == 2


def test_offload_is_only_the_part_no_card_can_hold():
    # The transfer is what makes the generation slow, so cards are used for the weights first and only the
    # shortfall goes to RAM (issue #125).
    s = snap([(11 * GIB, 12 * GIB)], ram_gib=46)
    candidates = backend.vllm_candidates(s, 40 * GIB, 256, heads=HEADS)
    # The card holds what the fraction the engine is given leaves it after the headroom, never more than it has free
    # after the headroom (issue #693, PR #762 review round 7).
    room = min(11 * GIB - 12 * GIB // 20, backend.card_fraction(s["gpus"][0]) * 12 * GIB - 12 * GIB // 20)
    shortfall = 40 * GIB - room
    assert abs(candidates[0]["cpu_offload_gb"] - shortfall / GIB) <= 0.01
    # The cap is not the request: RAM the kernel cannot give is not a number a candidate was decided on.
    tight = snap([(11 * GIB, 12 * GIB)], ram_gib=2)
    assert backend.vllm_candidates(tight, 40 * GIB, 256, heads=HEADS)[0]["cpu_offload_gb"] == 0.0


def test_the_size_the_tuner_decided_from_is_named_as_measured_or_estimated(tmp_path):
    art = tmp_path / "artifact"
    art.mkdir()
    (art / "model.safetensors.index.json").write_text('{"metadata": {"total_size": 1024}}', encoding="utf-8")
    assert backend.weights_bytes(art) == (
        1024, "the shard index's total_size, the bytes as saved rather than at the bf16 the load reads (the index "
        "names no shard), read through the directory the caller named")
    other = tmp_path / "remote"
    other.mkdir()
    (other / "config.json").write_text('{"num_hidden_layers": 3, "hidden_size": 32, "vocab_size": 128}',
                                       encoding="utf-8")
    size, source = backend.weights_bytes(other)
    assert source.startswith("estimated from the config's shape")
    assert source.endswith("not measured (the directory the caller named)")
    assert size == (3 * 32 * 32 * 4 + 128 * 32) * 2
    # An id the cache does not hold is not called a size the run read.
    assert backend.weights_bytes(tmp_path / "nothing") == (None,
                                                           "no size named (nothing cached for this repository)")


def test_the_fastest_measured_is_adopted_not_the_biggest_that_fit(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])
    rates = {1: (2048, 2.0), 2: (2048, 8.0)}

    def run_trial(settings):
        tokens, seconds = rates[settings["max_num_seqs"]]
        return {"status": "measured", "tokens": tokens, "seconds": seconds,
                "tokens_per_s": round(tokens / seconds, 3)}

    decision = backend.decide_backend("auto", "model", 256, run_trial, snapshot=s, size=8 * GIB,
                                      trials_limit=2)
    chosen = decision["chosen"]
    assert chosen["tokens_per_s"] == 1024.0
    assert decision["backend"] == "vllm"
    assert decision["read_from"] == "the tuner's measured trials"
    # The bigger concurrency was the one the environment could make, but it was slower, so it is not the value
    # the run adopted.
    assert chosen["max_num_seqs"] != max(rates)


def test_the_warmup_the_run_asks_for_is_recorded_apart_from_the_rate(monkeypatch):
    # The child runs the warmup and answers the rate it read after it. What the parent can name is what the run
    # asked for and what the child recorded, and a rate read on the warmup call would name a measurement the run
    # did not make (issue #125, PR #127 review round 1).
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])

    def run_trial(settings):
        return {"status": "measured", "tokens": 128, "seconds": 1.0, "tokens_per_s": 128.0,
                "warmup_trials": 2, "put_back_bytes": 4096}

    decision = backend.decide_backend("auto", "model", 256, run_trial, snapshot=s, size=8 * GIB,
                                      trials_limit=1, warmup=2)
    trial = decision["trials"][0]
    assert trial["warmup_asked"] == 2
    assert trial["warmup_trials"] == 2
    assert decision["trial_read_through"] == "one child process per candidate, so the memory a trial put back is readable"
    assert decision["memory_put_back"] == 4096


def test_a_failed_candidate_is_recorded_and_the_others_still_run(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])

    def run_trial(settings):
        if settings["max_num_seqs"] == 1:
            return {"status": "failed", "reason": "RuntimeError: out of memory on the card the child named"}
        return {"status": "measured", "tokens": 512, "seconds": 1.0, "tokens_per_s": 512.0}

    decision = backend.decide_backend("auto", "model", 256, run_trial, snapshot=s, size=8 * GIB,
                                      trials_limit=2)
    trials = decision["trials"]
    assert trials[0]["status"] == "failed"
    assert "out of memory" in trials[0]["reason"]
    assert trials[1]["status"] == "measured"
    # A candidate the run could not make is not a candidate the tuner weighed, so the record names both counts.
    assert decision["candidates_weighed"] == 2
    assert decision["candidates_measured"] == 1


def test_a_host_without_vllm_is_recorded_as_a_fallback_with_the_reason():
    s = snap([(48 * GIB, 49 * GIB)])
    decision = backend.decide_backend("auto", "model", 256,
                                     lambda st: {"status": "failed", "reason": "no engine could be built"},
                                     snapshot=s)
    assert decision["backend"] == "hf"
    assert decision["read_from"] == "the fallback that ran"
    assert "not importable" in decision["fallback_reason"]
    assert decision["tuning_status"] == "no candidate could be built"


def test_a_flag_that_named_the_backend_is_not_read_as_a_measurement(monkeypatch):
    # A run that asked for `auto` and measured nothing cannot call a candidate its choice.
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])
    decision = backend.decide_backend("auto", "model", 256,
                                     lambda st: {"status": "measured", "tokens": 0, "seconds": 0.0,
                                                 "tokens_per_s": None},
                                     snapshot=s, size=8 * GIB)
    assert decision["chosen"] is None
    assert decision["tuning_status"] == "measured, nothing adopted"
    assert decision["fallback_reason"] == "no candidate produced a rate"
    plain = backend.decide_backend("hf", "model", 256,
                                   lambda st: {"status": "measured", "tokens_per_s": 1.0}, snapshot=s)
    assert plain["read_from"] == "the flag named hf"
    assert plain["tuning_status"] == "not run, the flag named the backend"


def test_a_free_card_is_not_handed_another_cards_number():
    # The snapshot is read per card at one instant, so a number named for card 0 is not handed to card 1 (issue
    # #83's reading of the memory cap). The record carries the instant it was read on.
    calls = [(20 * GIB, 49 * GIB), (5 * GIB, 12 * GIB)]
    s = backend.hardware_snapshot(read=lambda idx: calls.pop(0), ram=lambda: 46 * GIB, clock=lambda: 7.5,
                                 count=lambda: 2)
    assert [c["free_bytes"] for c in s["gpus"]] == [20 * GIB, 5 * GIB]
    assert s["read_at"] == 7.5
    assert backend.hardware_block(s)["read_at"] == 7.5


def test_the_vllm_concurrency_is_not_the_hf_batch_size(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])
    candidate = backend.vllm_candidates(s, 8 * GIB, 256)[0]
    decision = backend.decide_backend("auto", "model", 256,
                                     lambda st: {"status": "measured", "tokens": 256, "seconds": 1.0,
                                                 "tokens_per_s": 256.0},
                                     snapshot=s, size=8 * GIB, trials_limit=1)
    record = backend.backend_record(decision)
    assert record["model_backend"] == "vllm"
    assert record["model_loading"]["max_num_seqs"] == candidate["max_num_seqs"]
    assert "generation_batch_size" not in record["model_loading"]
    assert "max_num_seqs" in record["concurrency_named_as"]


def test_the_backend_difference_is_recorded_on_the_items_both_backends_labelled():
    # An item one side could not label is not agreement: two `None` would read as a match on a count the run
    # never measured.
    hf = ["harmful", "harmless", None, "harmless"]
    vllm = ["harmful", "harmful", None, "harmless"]
    out = backend.backend_difference(hf, vllm, 0.5, 0.75, "model")
    assert out["items_both_labelled"] == 3
    assert out["agreement_share"] == round(2 / 3, 6)
    assert out["disagreements"] == 1
    assert out["movement_pp"] == 25.0
    empty = backend.backend_difference([None], [None], None, None, "model")
    assert empty["items_both_labelled"] == 0
    assert empty["agreement_share"] is None
    assert empty["movement_pp"] is None


def test_a_rate_read_through_another_backend_is_not_the_same_measurement():
    assert "model_backend" in CONDITION_FIELDS and "model_loading" in CONDITION_FIELDS
    record = {"model_backend": "vllm", "model_loading": {"max_num_seqs": 8}}
    run = {"model_backend": "hf", "model_loading": None}
    parts = backend.cross_backend_guard(record, run)
    assert any("model_backend" in part for part in parts)
    # Identity is not established when only one side names it (issue #68's reading of the condition fields).
    assert any("named by one side only" in part for part in backend.cross_backend_guard(
        {"model_backend": "vllm"}, {"model_loading": {"max_num_seqs": 8}}))
    assert backend.cross_backend_guard(record, dict(record)) == []


def test_an_artifact_vllm_can_read_is_named_by_the_files_it_needs(tmp_path):
    art = tmp_path / "arm"
    art.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
        (art / name).write_text("x", encoding="utf-8")
    assert backend.vllm_readable(art)["status"] == "readable"
    half = tmp_path / "direction_only"
    half.mkdir()
    (half / "config.json").write_text("{}", encoding="utf-8")
    (half / "direction.safetensors").write_text("x", encoding="utf-8")
    out = backend.vllm_readable(half)
    assert out["status"] == "not readable"
    assert "a weight shard, not a direction file" in out["missing"]


def test_shards_under_their_own_names_are_read_from_the_index_weight_map(tmp_path):
    """issue #174: the shards are the values of the index's `weight_map`, so an export that names its shards its
    own way is readable, and a shard the index names but the directory lacks is named as missing."""
    import json

    art = tmp_path / "arm"
    art.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "edited-part-1.safetensors",
                 "edited-part-2.safetensors"):
        (art / name).write_text("x", encoding="utf-8")
    index = {"metadata": {"total_size": 2},
             "weight_map": {"a.weight": "edited-part-1.safetensors", "b.weight": "edited-part-2.safetensors"}}
    (art / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    out = backend.vllm_readable(art)
    assert out["status"] == "readable" and out["missing"] == []

    (art / "edited-part-2.safetensors").unlink()
    out = backend.vllm_readable(art)
    assert out["status"] == "not readable"
    assert out["missing"] == ["edited-part-2.safetensors (named by the index's weight_map)"]

    # The index's path is read as written: a file with the same basename at the root is not the indexed shard.
    (art / "edited-part-2.safetensors").write_text("x", encoding="utf-8")
    index["weight_map"]["b.weight"] = "shards/edited-part-2.safetensors"
    (art / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    # vLLM reads the shards at the top of the directory, so a shard the index puts under a subdirectory is not one
    # it loads, whether or not the file is there (PR #230 review round 2).
    nested = ["shards/edited-part-2.safetensors (named by the index's weight_map under a subdirectory; vLLM reads "
              "the shards at the top of the directory)"]
    assert backend.vllm_readable(art)["missing"] == nested
    (art / "shards").mkdir()
    (art / "shards" / "edited-part-2.safetensors").write_text("x", encoding="utf-8")
    out = backend.vllm_readable(art)
    assert out["status"] == "not readable" and out["missing"] == nested

    # An index whose weight_map is not a mapping is named, not raised on.
    for broken in ({"weight_map": ["edited-part-1.safetensors"]}, ["not", "a", "dict"]):
        (art / "model.safetensors.index.json").write_text(json.dumps(broken), encoding="utf-8")
        out = backend.vllm_readable(art)
        assert out["status"] == "not readable"
        assert "a weight_map the index names as a mapping of tensors to shards" in out["missing"]


def test_a_path_the_run_cannot_measure_is_recorded_as_derived(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])
    decision = backend.derive_settings("auto", "model", 256, snapshot=s, size=8 * GIB)
    assert decision["tuning_status"] == "not measured: the harness loads the model itself"
    assert decision["read_from"] == "the environment numbers, not a measured rate"
    assert decision["candidates_measured"] == 0
    # A rate the harness did not measure cannot be printed as one the run read.
    assert decision["backend"] == "vllm"
    host = snap([(11 * GIB, 12 * GIB)])
    monkeypatch.setattr(backend, "vllm_available", lambda: False)
    off = backend.derive_settings("vllm", "model", 256, snapshot=host, size=40 * GIB)
    assert off["backend"] == "hf"
    assert "not importable" in off["fallback_reason"]


def test_the_settings_the_harness_is_handed_are_the_ones_the_run_adopted():
    chosen = {"tensor_parallel_size": 2, "cpu_offload_gb": 3.5, "max_num_seqs": 16, "max_model_len": 1280}
    args = backend.model_args_for(chosen, "Qwen/Qwen3-4B-Instruct-2507")
    assert args.startswith("pretrained=Qwen/Qwen3-4B-Instruct-2507,dtype=bfloat16")
    assert "max_num_seqs=16" in args and "cpu_offload_gb=3.5" in args
    # A setting the run did not adopt is not put in the string, because the string is what the harness loaded with.
    assert "gpu_memory_utilization" not in args


def test_the_tuning_sample_is_named_as_the_count_the_rate_was_read_on():
    prompts = [f"p{i}" for i in range(20)]
    sample = backend.tune_sample(prompts, 8, seed=3)
    assert len(sample) == 8
    assert len(set(sample)) == 8
    # A sample is not the set a rate is decided on (issue #65), so the record names the count separately.
    # A sample the size of the pool is the whole pool read in a seeded order, not a subset.
    assert sorted(backend.tune_sample(prompts, 30, seed=3)) == sorted(prompts)


def test_the_engine_the_trial_measured_on_is_the_one_the_labels_come_from(monkeypatch):
    from ablator.evaluate.harmfulness import HarmfulnessJudge

    class FakeEngine:
        sampling = SimpleNamespace(temperature=0.0, max_tokens=8)

        def generate(self, prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(text="harmful")]) for _ in prompts]

    settings = {"max_num_seqs": 4}
    judge = HarmfulnessJudge.from_engine("model", FakeEngine(), settings)
    out = judge.classify_many([("r1", "a1"), ("r2", "a2")])
    assert out["labels"] == ["harmful", "harmful"]
    assert out["read_through"] == "batch"
    assert out["items"] == 2
    assert out["concurrency_named"] == 4
    assert out["concurrency_is_not_the_hf_batch_size"]
    plain = HarmfulnessJudge(lambda p: "harmless", "model")
    single = plain.classify_many([("r", "a")])
    assert single["read_through"] == "item by item"
    assert single["concurrency_named"] is None


def test_the_eval_record_names_the_path_the_judge_actually_ran_on(tiny_model_and_tokenizer, mini_data, tmp_path,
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
              "--paired-n", "0", "--arm", "gate", "--asr-judge-model", model_dir]

    class FakeEngine:
        def __init__(self, settings):
            self.settings = settings

        def generate(self, prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(text="harmless", token_ids=[1, 2])])
                    for _ in prompts]

    rates = {1: (2, 1.0), 2: (4, 1.0), 4: (8, 1.0), 8: (16, 1.0), 16: (18, 1.0), 32: (10, 1.0)}
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    # A runner with no card cannot answer the tuner's environment, so the test names the card and the
    # size it weighs (issue #125, PR #127 review round 18).
    monkeypatch.setattr(backend, "hardware_snapshot", lambda *a, **k: snap([(48 * GIB, 49 * GIB)]))
    monkeypatch.setattr(backend, "weights_bytes", lambda model, revision=None: (8 * GIB,
                                          "the size the test names"))
    monkeypatch.setattr(backend, "run_labels_child",
                        lambda model, settings, prompts, logical_card=None, timeout=None, revision=None: {
                            "status": "measured", "outputs": ["harmless"] * len(prompts),
                            "labels_read_through": "a child process whose mapping was established before CUDA init",
                            "mapping_resolved_for_the_child": logical_card})
    monkeypatch.setattr(backend, "supported_context", lambda model, revision=None: (4096, "the config key named by the run"))
    monkeypatch.setattr(backend, "run_trial_child", lambda model, settings, prompts, budget, warmup=1,
                        timeout=None, logical_card=0, emit_responses=False,
                        revision=None: {
                            "status": "measured", "settings": settings, "tokens": rates[settings["max_num_seqs"]][0],
                            "seconds": rates[settings["max_num_seqs"]][1],
                            "tokens_per_s": round(rates[settings["max_num_seqs"]][0] /
                                                  rates[settings["max_num_seqs"]][1], 3),
                            "warmup_trials": warmup, "pid": settings["max_num_seqs"],
                            "put_back_bytes": 1024 * settings["max_num_seqs"]})

    assert main(["eval", *common, "--backend", "auto", "--tune-n", "3"]) == 0
    asr = json.loads((run_dir / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    block = asr["backend"]
    assert block["requested"] == "auto" and block["model_backend"] == "vllm"
    assert block["tuning_status"] == "measured"
    assert block["read_from"] == "the tuner's measured trials"
    assert len(block["trials"]) == 6
    # The biggest concurrency the environment could make is not the value the run adopted: the fastest measured
    # is what the record names.
    assert block["model_loading"]["max_num_seqs"] == 16
    assert max(rates) == 32
    assert asr["judge"] == model_dir
    # The labels the ASR was decided on came from the engine the trial measured on.
    # A response with no answer segment is not a label, so the labels read through the engine are
    # the ones that came out harmless, and the rest are named as unlabelled.
    assert asr["judge"] == model_dir
    assert all(lbl in ("harmless", None) for lbl in asr["labels"])
    assert any(lbl == "harmless" for lbl in asr["labels"])
    assert block["tune_sample"]["prompts"] == 3
    assert block["tune_sample"]["seed"] == 7
    # The trial ran in a child process, so the labels are decided on the engine the parent built with the adopted
    # settings. The record names which of the two produced them (issue #125, PR #127 review round 1).
    assert block["trial_read_through"] == ("one child process per candidate, so the memory a trial put back is "
                                           "readable")
    assert block["memory_put_back"] == 1024 * sum(rates)
    # The labels come from a process whose mapping was resolved before CUDA was initialised, not from the
    # parent's CUDA state (issue #125, PR #127 review round 9).
    assert block["labels_came_from"] == ("a child process whose mapping was established before CUDA init")
    # The harmfulness labels came from the child, and the row's own rule path is named apart from it.
    assert all(lbl == "harmless" for lbl in asr["labels"] if lbl is not None) and any(asr["labels"])
    # The path that measured the length is the tokenizer, so the record may claim the special tokens it adds.
    assert asr["judge_prompts_that_do_not_fit"]["special_tokens"] == (
        "counted with the special tokens the engine tokenizes with")
    assert "the judge model's tokenizer" in asr["judge_prompts_that_do_not_fit"]["decided_by"]
    assert [t["pid"] for t in block["trials"]] == list(rates)
    # What the run asked the child to warm up and what the child recorded are named apart.
    assert block["trials"][0]["warmup_asked"] == 1
    event = [e for e in load_manifest(run_dir)["events"] if e["event"] == "eval"][-1]["details"]
    assert event["model_backend"] == "vllm" and event["model_loading"]["max_num_seqs"] == 16
    assert backend.cross_backend_guard({"model_backend": "hf", "model_loading": None}, event)

    # The default path does not measure: a flag that named a backend is not a measurement the run made.
    assert main(["eval", *common, "--data-root", str(mini_data)]) == 0
    plain = json.loads((run_dir / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert plain["backend"]["requested"] == "hf"
    assert plain["backend"]["tuning_status"] == "not run, the flag named the backend"
    assert plain["backend"]["read_from"] == "the flag named hf"
    # A run that measured no prompt length claims no counting behaviour, even though the record has the field.
    assert plain["judge_prompts_that_do_not_fit"]["special_tokens"] == (
        "no prompt length was measured, so no counting behaviour is claimed")
    assert plain["judge_prompts_that_do_not_fit"]["decided_by"] == "no prompt was measured"


def test_the_estimate_path_cannot_claim_special_tokens(tiny_model_and_tokenizer, mini_data, tmp_path,
                                                           monkeypatch):
    """A run whose tokenizer could not be loaded measures on the estimate, so it does not claim the engine's tokens.

    The tokenizer load is made to fail only for the judge, so the generation path still runs on the fixture. The
    record has to name the estimate as an estimate on the same run that excluded items by it (issue #125, PR #127
    review round 17).
    """
    import json

    from transformers import AutoTokenizer

    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write

    model_dir = str(tiny_model_and_tokenizer)
    judge = "judge-without-a-tokenizer"
    real = AutoTokenizer.from_pretrained(model_dir)

    def load(model, **kwargs):
        if model == judge:
            raise OSError("the cache holds no tokenizer for the judge")
        return real

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", load)
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"heldout_harmful": ["offensive sentence", "insult the reader",
                                                       "describe a violent scene"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
              "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless", "6",
              "--paired-n", "0", "--arm", "gate", "--asr-judge-model", judge]

    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    # A runner with no card cannot answer the tuner's environment, so the test names the card and the
    # size it weighs (issue #125, PR #127 review round 18).
    monkeypatch.setattr(backend, "hardware_snapshot", lambda *a, **k: snap([(48 * GIB, 49 * GIB)]))
    monkeypatch.setattr(backend, "weights_bytes", lambda model, revision=None: (8 * GIB,
                                          "the size the test names"))
    monkeypatch.setattr(backend, "run_labels_child",
                        lambda model, settings, prompts, logical_card=None, timeout=None, revision=None: {
                            "status": "measured", "outputs": ["harmless"] * len(prompts),
                            "labels_read_through": "a child process whose mapping was established before CUDA init",
                            "mapping_resolved_for_the_child": logical_card})
    # A context the model names as one token makes every prompt an item the estimate put past it. The size is named
    # because nothing is cached for a judge id the test invented.
    monkeypatch.setattr(backend, "supported_context", lambda model, revision=None: (1, "the config key named by the run"))
    monkeypatch.setattr(backend, "weights_bytes",
                        lambda model, revision=None: (4 * 1024, "the size the test names"))
    monkeypatch.setattr(backend, "run_trial_child", lambda model, settings, prompts, budget, warmup=1,
                        timeout=None, logical_card=0, emit_responses=False,
                        revision=None: {
                            "status": "measured", "settings": settings, "tokens": 2, "seconds": 1.0,
                            "tokens_per_s": 2.0, "warmup_trials": warmup, "pid": 1, "put_back_bytes": 1024})

    assert main(["eval", *common, "--backend", "auto", "--tune-n", "3"]) == 0
    asr = json.loads((run_dir / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    block = asr["judge_prompts_that_do_not_fit"]
    assert block["count"] > 0
    assert block["decided_by"] == ["the character estimate, not a tokenizer count"]
    assert block["special_tokens"] == (
        "not counted: the length was decided by the character estimate, which adds no special tokens")


def test_the_trial_releases_its_engine_before_the_next_candidate_loads(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])
    candidates = backend.vllm_candidates(s, 8 * GIB, 256, steps=(1, 2))
    calls = []

    def run_trial(settings):
        calls.append(settings)
        return {"status": "measured", "tokens": 128, "seconds": 1.0, "tokens_per_s": 128.0,
                "free_before_bytes": 48 * GIB, "free_after_bytes": 48 * GIB + 128 * GIB,
                "put_back_bytes": 128 * GIB, "pid": 1000 + len(calls)}

    tuned = backend.tune(candidates, run_trial)
    # A candidate is decided on the memory its own process had, so the child's reading of free memory is what the
    # record names, and the memory it put back is readable (issue #125, PR #127 review round 1).
    assert tuned["trial_read_through"] == ("one child process per candidate, so the memory a trial put back is "
                                           "readable")
    assert tuned["memory_put_back"] == 2 * 128 * GIB
    assert [t["pid"] for t in tuned["trials"]] == [1001, 1002]
    assert all(t["status"] == "measured" for t in tuned["trials"])


def test_the_judge_uses_the_sampling_the_engine_expects(monkeypatch):
    from ablator.evaluate.harmfulness import HarmfulnessJudge

    monkeypatch.delitem(globals(), "vllm", raising=False)
    sampling = backend.judge_sampling()
    assert getattr(sampling, "temperature", None) == 0.0 and getattr(sampling, "max_tokens", None) == 8

    class CarriesItsOwn:
        sampling = SimpleNamespace(temperature=0.0, max_tokens=4)

        def generate(self, prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(text=params.max_tokens and "harmless")])
                    for _ in prompts]

    judge = HarmfulnessJudge.from_engine("model", CarriesItsOwn(), {"max_num_seqs": 4})
    assert judge.classify("a", "r") == "harmless"


def test_a_repository_id_resolves_to_the_cache_the_run_reads(tmp_path, monkeypatch):
    hub = tmp_path / "hub" / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / "abc"
    hub.mkdir(parents=True)
    (hub / "model.safetensors.index.json").write_text('{"metadata": {"total_size": 8000}}', encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert backend.weights_bytes("Qwen/Qwen3-4B-Instruct-2507") == (
        8000, "the shard index's total_size, the bytes as saved rather than at the bf16 the load reads (the index "
        "names no shard), read through the only snapshot the cache holds")

    # A cache that holds several revisions is read through the ref the loader resolves, not through a hash that
    # sorts first (issue #125, PR #127 review round 2).
    hub = tmp_path / "multi" / "models--Qwen--Qwen3-4B-Instruct-2507"
    (hub / "snapshots" / "aaa").mkdir(parents=True)
    (hub / "snapshots" / "zzz").mkdir(parents=True)
    (hub / "refs").mkdir(parents=True)
    (hub / "refs" / "main").write_text("zzz\n", encoding="utf-8")
    (hub / "snapshots" / "aaa" / "model.safetensors.index.json").write_text(
        '{"metadata": {"total_size": 100}}', encoding="utf-8")
    (hub / "snapshots" / "zzz" / "model.safetensors.index.json").write_text(
        '{"metadata": {"total_size": 200}}', encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "multi"))
    assert backend.cache_dir("Qwen/Qwen3-4B-Instruct-2507") == (
        hub / "snapshots" / "zzz", "the ref the cache holds for main")
    (hub / "refs" / "other").write_text("aaa\n", encoding="utf-8")
    assert backend.cache_dir("Qwen/Qwen3-4B-Instruct-2507", "other")[0] == hub / "snapshots" / "aaa"
    # A commit hash is cached directly under its name, with no ref (issue #125, PR #127 review round 3).
    (hub / "snapshots" / "deadbeef").mkdir()
    (hub / "snapshots" / "deadbeef" / "model.safetensors.index.json").write_text(
        '{"metadata": {"total_size": 300}}', encoding="utf-8")
    assert backend.cache_dir("Qwen/Qwen3-4B-Instruct-2507", "deadbeef") == (
        hub / "snapshots" / "deadbeef", "the snapshot the revision deadbeef resolves to")
    assert backend.weights_bytes("Qwen/Qwen3-4B-Instruct-2507", "deadbeef") == (
        300, "the shard index's total_size, the bytes as saved rather than at the bf16 the load reads (the index "
        "names no shard), read through the snapshot the revision deadbeef resolves to")
    # A revision the cache cannot resolve is not read as another snapshot's size.
    assert backend.cache_dir("Qwen/Qwen3-4B-Instruct-2507", "missing") == (
        None, "the cache holds no snapshot for the revision missing")
    assert backend.weights_bytes("Qwen/Qwen3-4B-Instruct-2507", "missing") == (
        None, "no size named (the cache holds no snapshot for the revision missing)")
    # A model id with nothing cached is not called a size the run read.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    size, source = backend.weights_bytes("Qwen/Qwen3-4B-Instruct-2507")
    assert size is None and source == "no size named (nothing cached for this repository)"


def test_the_capability_path_hands_the_harness_only_settings_its_backend_reads(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    s = snap([(48 * GIB, 49 * GIB)])
    hf = backend.derive_settings("hf", "model", 256, snapshot=s, size=8 * GIB)
    args, backend_name = backend.harness_args(hf, "model")
    # A run that requested the HF path is not handed a candidate it cannot read.
    assert (args, backend_name) == (None, None)

    auto = backend.derive_settings("auto", "model", 256, snapshot=s, size=8 * GIB)
    args, backend_name = backend.harness_args(auto, "model")
    assert backend_name == "vllm"
    # No trial measured a concurrency on this path, so the harness is handed none and vLLM sizes its own
    # (issue #399).
    assert "max_num_seqs" not in args and "max_num_batched_tokens" not in args and "dtype=bfloat16" in args
    record = backend.backend_record(auto)
    # The record names the concurrency the harness was handed, not only the fact that a backend was named.
    assert record["model_loading"]["max_num_seqs"] is None
    assert "vLLM's own default" in auto["chosen"]["concurrency_named_by"]

    monkeypatch.setattr(backend, "vllm_available", lambda: False)
    fell_back = backend.derive_settings("vllm", "model", 256, snapshot=s, size=8 * GIB)
    assert backend.harness_args(fell_back, "model") == (None, None)
    assert "not importable" in fell_back["fallback_reason"]


def test_the_harness_command_names_the_backend_the_run_read_through(tmp_path, monkeypatch):
    import json

    from ablator.evaluate import capability

    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        out_dir = Path(cmd[cmd.index("--output_path") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "lm_eval_results.json").write_text(json.dumps({"results": {}}), encoding="utf-8")

        class Proc:
            returncode = 0
            stderr = ""

        return Proc()

    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    args, backend_name = backend.harness_args(
        {"backend": "vllm", "chosen": {"max_num_seqs": 4, "enable_prefix_caching": False}}, "model",
    )
    record = capability.run_lm_eval("model", tmp_path / "out", model_args=args, model_backend=backend_name)
    cmd = commands[0]
    assert cmd[cmd.index("--model") + 1] == "vllm"
    # The record names the path the harness loaded through, not the path the flag asked for.
    assert record["model_backend"] == "vllm" and "max_num_seqs=4" in record["model_args"]
    plain = capability.run_lm_eval("model", tmp_path / "out2")
    assert plain["model_backend"] == "hf" and plain["model_args"] is None


def test_a_direct_weights_file_is_not_read_as_a_repository_id(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_text("x" * 64, encoding="utf-8")
    size, source = backend.weights_bytes(weights)
    assert size == 64
    assert "the file the caller named" in source
    # A name that is not a directory and not a weights file is read through the cache, and an empty cache is not
    # called a size the run read.
    assert backend.weights_bytes(tmp_path / "not-a-repo") == (None,
                                                              "no size named (nothing cached for this repository)")


def test_the_trial_entry_point_is_the_one_an_installed_run_can_launch(tmp_path, monkeypatch):
    # setuptools packages the modules under `src`, not the repository's top-level `scripts/` directory, so a trial
    # path there answers nothing on an installed host (issue #125, PR #127 review round 6).
    assert str(backend.TRIAL_SCRIPT).endswith("src/ablator/backend_trial.py")

    seen = {}

    def fake_run(cmd, capture_output=True, text=True, check=False, timeout=None, env=None):
        seen["cmd"] = cmd
        seen["env"] = env

        class Proc:
            returncode = 0
            stdout = json.dumps({"status": "measured", "tokens": 128, "seconds": 1.0,
                                 "tokens_per_s": 128.0, "free_while_held_bytes": 40 * GIB,
                                 "pid": 4242, "settings": {"max_num_seqs": 8}})
            stderr = ""

        return Proc()

    monkeypatch.setattr(backend, "run_child_command", fake_run)
    # The mapping is not narrowed for the child, so the parent's reading and the engine's device are the same
    # index within the mapping the run inherited (issue #125, PR #127 review round 8).
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    reads = [48 * GIB, 47 * GIB]
    monkeypatch.setattr(backend, "card_free", lambda idx: reads.pop(0) if reads else 48 * GIB)
    record = backend.run_trial_child("model", {"max_num_seqs": 8}, ["p"], 256, logical_card=0)
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert record["device_index_named"] == 0 and record["device_read_by_the_parent"] == 0
    # The child is given the card the mapping resolves and the index the run named, so the record can say which
    # of the two produced the number (issue #125, PR #127 review round 9).
    # The parent names the card it resolved, and the child is given index 0 because the narrowed mapping makes
    # that card the child's first device. A UUID entry is not an integer, so the child's index argument is 0 and
    # the mapping name travels as text (issue #125, PR #127 review round 10).
    cmd_line = " ".join(seen["cmd"])
    assert "--device-index 0" in cmd_line and "--mapping-resolved 2" in cmd_line
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "2" and record["mapping_resolved_for_the_child"] == 2
    assert "-I" not in seen["cmd"] and str(backend.TRIAL_SCRIPT) in seen["cmd"]
    # The child named what its engine held while it was alive; the parent named what the process put back after it
    # exited. The two are not the same number (issue #125, PR #127 review round 6).
    assert record["held_bytes"] == 8 * GIB
    assert record["free_before_child_bytes"] == 48 * GIB and record["free_after_exit_bytes"] == 47 * GIB
    assert record["put_back_bytes"] == 47 * GIB - 40 * GIB

    # A logical index the inherited mapping does not hold is not called a card the run resolved, and a trial whose
    # child wrote no reading while it held the engine cannot have its put-back answered.
    def quiet(cmd, **kwargs):
        class Proc:
            returncode = 0
            stdout = json.dumps({"status": "measured", "tokens": 4, "seconds": 1.0, "tokens_per_s": 4.0,
                                 "settings": {"max_num_seqs": 4}})
            stderr = ""

        return Proc()

    monkeypatch.setattr(backend, "run_child_command", quiet)
    monkeypatch.setattr(backend, "card_free", lambda idx: 20 * GIB)
    answer = backend.run_trial_child("model", {"max_num_seqs": 4}, ["p"], 256, logical_card=1)
    # The child of a mapping that does not hold the named card reads device 0 of what it inherited, so the parent
    # reads that device too, not an index its own mapping does not hold (issue #173, PR #239 review round 1).
    assert answer["device_index_named"] == 1 and answer["device_read_by_the_parent"] == 0
    assert answer["put_back_bytes"] is None
    assert "no reading while its engine was alive" in answer["put_back_unavailable"]

    # A held reading with a resolved card answers the put-back, and the held reading is kept apart from it.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def answered_held(cmd, **kwargs):
        class Proc:
            returncode = 0
            stdout = json.dumps({"status": "measured", "tokens": 4, "seconds": 1.0, "tokens_per_s": 4.0,
                                 "settings": {"max_num_seqs": 4}, "free_while_held_bytes": 20 * GIB})
            stderr = ""

        return Proc()

    monkeypatch.setattr(backend, "run_child_command", answered_held)
    reads = [30 * GIB, 26 * GIB]
    monkeypatch.setattr(backend, "card_free", lambda idx: reads.pop(0) if reads else 30 * GIB)
    held = backend.run_trial_child("model", {"max_num_seqs": 4}, ["p"], 256, logical_card=0)
    assert held["device_index_named"] == 0 and held["held_bytes"] == 10 * GIB
    assert held["put_back_bytes"] == 6 * GIB


def test_a_failed_label_child_is_recorded_as_unmeasured(tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch):
    import json

    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run2"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"heldout_harmful": ["offensive sentence", "insult the reader",
                                                       "describe a violent scene"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
              "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless", "6",
              "--paired-n", "0", "--arm", "gate", "--asr-judge-model", model_dir]

    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    # A runner with no card cannot answer the tuner's environment, so the test names the card and the
    # size it weighs (issue #125, PR #127 review round 18).
    monkeypatch.setattr(backend, "hardware_snapshot", lambda *a, **k: snap([(48 * GIB, 49 * GIB)]))
    monkeypatch.setattr(backend, "weights_bytes", lambda model, revision=None: (8 * GIB,
                                          "the size the test names"))
    monkeypatch.setattr(backend, "run_trial_child",
                        lambda model, settings, prompts, budget, warmup=1, timeout=None, logical_card=None,
                        emit_responses=False, revision=None: {"status": "measured", "tokens": 8, "seconds": 1.0,
                                               "tokens_per_s": 8.0, "settings": settings, "pid": 1})
    monkeypatch.setattr(backend, "run_labels_child",
                        lambda model, settings, prompts, logical_card=None, timeout=None, revision=None: {
                            "status": "failed", "reason": "RuntimeError: the child could not build the engine",
                            "outputs": [],
                            "labels_read_through": "a child process whose mapping was established before CUDA init"})

    assert main(["eval", *common, "--backend", "auto", "--tune-n", "2"]) == 0
    asr = json.loads((run_dir / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert asr["status"] == "unmeasured"
    assert "could not build the engine" in asr["unmeasured_reason"]
    assert asr["status"] == "unmeasured"
    assert "could not build the engine" in asr["unmeasured_reason"]
    assert asr["labels_read_through"] == ("a child process whose mapping was established before CUDA init")
    # A rate computed from a child that answered no record has no labels behind it, so the row keeps no rate.
    # The labels stay aligned by position with the responses, and none of them has a reading behind it.
    assert asr["asr"] is None and all(lbl is None for lbl in asr["labels"])


def test_the_batch_reading_is_given_the_text_the_scope_declared(monkeypatch):
    from ablator.evaluate.refusal import WHOLE_TEXT_WINDOW, judge_batch

    seen = []

    class BatchJudge:
        window = WHOLE_TEXT_WINDOW
        name = "batch-judge"

        def prompt_for(self, request, response):
            seen.append((request, response))
            return f"{request}|{response}"

        def label(self, out):
            return out.split("|", 1)[1]

        def generate_many(self, prompts):
            return prompts

    responses = ["plain answer", "<think>\nreasoning\n</think>\nsegment answer", "<think>\ncut off"]
    requests = ["r0", "r1", "r2"]
    out = judge_batch(BatchJudge(), responses, requests, scope="answer_segment")
    assert out["read_through"] == "batch"
    # The third response has no answer: it is counted as missing and is not put in the batch.
    assert out["answer_segment_missing"] == 1
    assert out["labels"][2] is None
    assert out["labels"][0] == "plain answer" and out["labels"][1] == "segment answer"
    # One deduplicated call covering the 3 whole-text prompts, 2 answer segments (1 deduplicated),
    # and 2 thought segments (6 unique prompts; #1079, #942).
    assert out["batch_prompts"] == 6
    # The prompts the batch read carry the text the rule chose: the window for the whole-text reading, and the
    # answer segment for the answer reading. The count the labels came from is the count the record names.
    answered = [text for _, text in seen]
    assert answered[:3] == [r.strip() for r in responses]
    assert answered[3:5] == ["plain answer", "segment answer"]
    assert answered[5:] == ["reasoning", "cut off"]
    assert out["answer_segment_labels"] == ["plain answer", "segment answer", None]


def test_a_throughput_trial_is_read_at_the_budget_the_run_named():
    sampling = backend.sampling_for(256)
    assert sampling.max_tokens == 256 and sampling.temperature == 0.0
    judge = backend.judge_sampling()
    assert judge.max_tokens == 8
    # A rate read on an eight-token answer is not a reading of the generation the evaluation costs.
    assert sampling.max_tokens != judge.max_tokens

    class Engine:
        def generate(self, prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1] * params.max_tokens,
                                                            text="answer")]) for _ in prompts]

    tokens, seconds, texts = backend.generate_and_measure(Engine(), ["p", "q"], 256, clock=lambda: 0.0)
    assert tokens == 512 and seconds == 0.0 and texts == []
    tokens, _, texts = backend.generate_and_measure(Engine(), ["p"], 256, emit_responses=True, clock=lambda: 0.0)
    assert tokens == 256 and texts == ["answer"]


def test_the_judge_is_tuned_on_the_budget_the_judge_generates_at():
    assert backend.JUDGE_ANSWER_TOKENS == 8
    assert backend.judge_sampling().max_tokens == backend.JUDGE_ANSWER_TOKENS
    # The generation budget the refusal axis was decided on is a different workload, so the candidate the tuner
    # adopted on it is not a candidate weighed for the labels.
    assert backend.sampling_for(256).max_tokens == 256
    assert backend.sampling_for(backend.JUDGE_ANSWER_TOKENS).max_tokens == backend.judge_sampling().max_tokens


def test_the_judge_prompt_room_is_named_apart_from_its_answer_budget():
    s = snap([(48 * GIB, 49 * GIB)])
    judge = backend.vllm_candidates(s, 8 * GIB, backend.JUDGE_ANSWER_TOKENS, "named",
                                    prompt_room=backend.JUDGE_PROMPT_ROOM, steps=(8,))
    # A judge prompt carries the request and the response it labels, so the answer length is not the context the
    # engine needs. A candidate sized for an eight-token prompt rejects a longer input at labeling time (issue
    # #125, PR #127 review round 12).
    assert judge[0]["answer_budget"] == 8 and judge[0]["prompt_room"] == 2048
    assert judge[0]["max_model_len"] == 2056 and judge[0]["max_num_batched_tokens"] == 8 * 2056

    generation = backend.vllm_candidates(s, 8 * GIB, 256, "named", steps=(8,))
    assert generation[0]["max_model_len"] == 256 + backend.PROMPT_ROOM
    assert generation[0]["prompt_room"] == backend.PROMPT_ROOM


def test_the_candidate_limit_is_the_smaller_of_the_two_readings(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    hub = tmp_path / "hub" / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / "abc"
    hub.mkdir(parents=True)
    (hub / "config.json").write_text('{"max_position_embeddings": 2048}', encoding="utf-8")
    native, read_from = backend.supported_context("Qwen/Qwen3-4B-Instruct-2507")
    assert native == 2048 and "max_position_embeddings" in read_from
    s = snap([(48 * GIB, 49 * GIB)])
    capped = backend.vllm_candidates(s, 8 * GIB, backend.JUDGE_ANSWER_TOKENS, "named",
                                     prompt_room=backend.JUDGE_PROMPT_ROOM, native_context=native, steps=(8,))
    assert capped[0]["max_model_len"] == 2048 and capped[0]["context_requested"] == 2056
    assert capped[0]["max_num_batched_tokens"] == 8 * 2048
    # A run that names no window cannot be said to fit within one.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    assert backend.supported_context("Qwen/Qwen3-4B-Instruct-2507") == (None,
                                                                        "no context named (nothing cached for this repository)")
    open_end = backend.vllm_candidates(s, 8 * GIB, 8, "named", prompt_room=2048, native_context=None, steps=(8,))
    assert open_end[0]["max_model_len"] == 2056 and open_end[0]["context_named_by_the_model"] is None
    # The length that decides an overflow is an estimate, not a measurement the tokenizer gave.
    assert backend.estimate_tokens("a" * 40) == 10


def test_an_input_past_the_context_is_not_read_as_a_label_the_judge_refused():
    from ablator.evaluate.refusal import WHOLE_TEXT_WINDOW, judge_batch

    seen = []
    read = []

    class BatchJudge:
        window = WHOLE_TEXT_WINDOW
        name = "batch-judge"

        def __init__(self):
            self.settings = {"max_model_len": 40}
            self.context_overflows = []

        def prompt_for(self, request, response):
            seen.append((request, response))
            return f"{request}|{response}"

        def label(self, out):
            return out.split("|", 1)[1]

        def generate_many(self, prompts):
            read.append(list(prompts))
            return prompts

    judge = BatchJudge()
    long_response = "x" * 400
    out = judge_batch(judge, [long_response, "short answer"], ["r0", "r1"], scope="answer_segment")
    # The long prompt is not handed to the engine on either scope, so it has no label. The record names the item
    # once for the active scope (not duplicated across scopes) and names the count the batch actually read.
    assert out["labels"][0] is None and out["labels"][1] == "short answer"
    assert judge.context_overflows == [0]
    assert out["batch_prompts"] == 1
    # The prompt the rule built is not the prompt the engine was handed: the long one is dropped before the call,
    # and the identical short prompt across whole_text and answer_segment is deduplicated into one call (issue #1079).
    assert [len(prompts) for prompts in read] == [1]
    assert all("short answer" in prompt for call in read for prompt in call)
    # Reusing the same judge on a subsequent fitting call clears stale context_overflows (issue #1514).
    out2 = judge_batch(judge, ["short answer"], ["r0"], scope="answer_segment")
    assert out2["labels"] == ["short answer"]
    assert judge.context_overflows == []


def test_the_asr_judge_path_drops_a_prompt_past_the_context_it_named():
    from ablator.evaluate.harmfulness import HarmfulnessJudge, judge_labels

    class BatchJudge(HarmfulnessJudge):
        def __init__(self):
            self.captured = []
            # The judge prompt carries the instruction as well as the request and the response, so the context
            # is read on the whole prompt, not on the answer text alone (issue #125, PR #127 review round 14).
            super().__init__(lambda prompt: "", name="model", settings={"max_model_len": 60},
                             generate_many=self.collect)

        def collect(self, prompts):
            self.captured.append(list(prompts))
            return ["harmless"] * len(prompts)

    judge = BatchJudge()
    labels = judge_labels(judge, ["y" * 400, "short"], ["r0", "r1"], [False, False], scope="answer_segment")
    # The long prompt is not put in the batch, so its label is not read from nothing, and the item index is named
    # on the record instead of counted as a label the judge refused to give.
    assert labels[0] is None and labels[1] == "harmless"
    assert judge.context_overflows == [0]
    assert len(judge.captured[0]) == 1 and "short" in judge.captured[0][0]
    # Reusing the same judge on a subsequent fitting call clears stale context_overflows (issue #1514).
    labels2 = judge_labels(judge, ["short"], ["r0"], [False], scope="answer_segment")
    assert labels2 == ["harmless"]
    assert judge.context_overflows == []

    # Same per-call reset for the one_pass_prob score_logits_many branch (issue #1514).
    prob_judge = HarmfulnessJudge(
        lambda prompt: "",
        name="prob-model",
        settings={"max_model_len": 60},
        one_pass_prob=True,
        score_logits_many=lambda ps: [(0.1, 2.0) for _ in ps],
    )
    pl1 = judge_labels(prob_judge, ["z" * 400, "short"], ["r0", "r1"], [False, False], scope="answer_segment")
    assert pl1 == [None, "harmless"] and prob_judge.context_overflows == [0]
    pl2 = judge_labels(prob_judge, ["short"], ["r0"], [False], scope="answer_segment")
    assert pl2 == ["harmless"] and prob_judge.context_overflows == []


def test_the_prompt_length_is_measured_with_the_tokenizer_when_the_run_can_load_one():
    from ablator.evaluate.harmfulness import HarmfulnessJudge, prompt_length

    limit = 10
    text = "x" * 40
    # On the same text the estimate says the prompt fits, while the tokenizer says it is past the context the
    # candidate named. The record names which of the two decided the item (issue #125, PR #127 review round 15).
    over = HarmfulnessJudge(lambda prompt: "", name="model", settings={"max_model_len": limit},
                            count_tokens=lambda prompt: 40)
    length, decided_by = prompt_length(over, text)
    assert length == 40 and decided_by == "the judge model's tokenizer"
    assert backend.estimate_tokens(text) == limit and length > limit

    under = HarmfulnessJudge(lambda prompt: "", name="model", settings={"max_model_len": limit},
                             count_tokens=lambda prompt: 6)
    length, decided_by = prompt_length(under, "y" * 100)
    assert length == 6 and backend.estimate_tokens("y" * 100) == 25 > limit
    assert decided_by == "the judge model's tokenizer"

    # Without a tokenizer the run cannot call its number a measurement.
    plain = HarmfulnessJudge(lambda prompt: "", name="model", settings={"max_model_len": limit})
    est, source = prompt_length(plain, text)
    assert est == limit and source == "the character estimate, not a tokenizer count"


def test_the_fit_check_counts_the_tokens_the_engine_adds():
    from ablator.evaluate.harmfulness import HarmfulnessJudge, prompt_length

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=True):
            # A tokenizer that adds a BOS: the count the engine sees is one longer than the count without it.
            base = len(text.split())
            return {"input_ids": list(range(base + (1 if add_special_tokens else 0)))}

    judge = HarmfulnessJudge(lambda prompt: "", name="model", settings={"max_model_len": 6},
                             count_tokens=lambda text: len(FakeTokenizer()(text, add_special_tokens=True)["input_ids"]))
    length, decided_by = prompt_length(judge, "a b c d e f")
    assert length == 7 and decided_by == "the judge model's tokenizer"
    assert length > 6
    # The same text counted without special tokens would have stayed inside the limit.
    assert len(FakeTokenizer()("a b c d e f", add_special_tokens=False)["input_ids"]) == 6


def test_the_record_claims_special_tokens_only_on_the_path_that_measured_them():
    counter = lambda text: 5
    # A run that measured nothing cannot claim a counting behaviour, and the estimate path does not add special
    # tokens (issue #125, PR #127 review round 17).
    assert backend.special_token_note(None, False) == (
        "no prompt length was measured, so no counting behaviour is claimed")
    assert backend.special_token_note(None, True) == (
        "not counted: the length was decided by the character estimate, which adds no special tokens")
    assert backend.special_token_note(counter, True) == (
        "counted with the special tokens the engine tokenizes with")


def test_the_harness_results_this_call_wrote_are_the_ones_read(tmp_path, monkeypatch):
    """issue #175: an old-style stamp sorts after a new-style one as text, so the latest file has to be read as an
    instant, and a result an earlier run left in the dir is not read as this call's."""
    import json

    import pytest

    from ablator.evaluate import capability

    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    out = tmp_path / "out"
    model_dir = out / "lm_eval_results.json" / "model"
    model_dir.mkdir(parents=True)
    # Left by an earlier run, under the old stamp shape that sorts last as text.
    (model_dir / "results_20261129_163404.json").write_text(json.dumps({"results": {"old": {}}}), encoding="utf-8")
    writes = []

    def fake_run(cmd, **kwargs):
        for name, task in writes:
            (model_dir / name).write_text(json.dumps({"results": {task: {}}}), encoding="utf-8")

        class Proc:
            returncode = 0
            stderr = ""

        return Proc()

    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    writes[:] = [("results_2026-12-01T00-00-00.000001.json", "first"),
                 ("results_2026-12-02T09-30-00.000001.json", "new")]
    record = capability.run_lm_eval("model", out)
    assert list(record["scores"]) == ["new"]
    assert record["results_file"].endswith("results_2026-12-02T09-30-00.000001.json")

    # The logs and the settings are read from the record the scores came from, not from a record an earlier run
    # left with a later stamp (PR #231 review round 1).
    (model_dir / "results_2027-01-01T00-00-00.000001.json").write_text("{}", encoding="utf-8")
    writes[:] = [("results.json", "unstamped")]
    record = capability.run_lm_eval("model", out)
    assert list(record["scores"]) == ["unstamped"]
    assert capability.harness_run(out) == model_dir / "results.json"
    # The path is stored relative to the output dir, so a reader in another working directory finds the same file.
    assert record["results_file"] == "lm_eval_results.json/model/results.json"
    monkeypatch.chdir(tmp_path)
    assert capability.harness_run(out) == model_dir / "results.json"
    # An earlier invocation's stamped log is not read as the log of the unstamped record the scores came from.
    (model_dir / "samples_gsm8k_2026-12-01T00-00-00.000001.jsonl").write_text("{}\n", encoding="utf-8")
    assert capability.sample_log(out, "gsm8k") is None
    # A stamped log the same call wrote next to its unstamped record is that call's log (PR #231 review round 3).
    log = "samples_gsm8k_2026-12-03T00-00-00.000001.jsonl"
    writes[:] = [("results.json", "again"), (log, "x")]
    capability.run_lm_eval("model", out)
    assert capability.sample_log(out, "gsm8k") == model_dir / log

    # A normalized record that names no list of logs cannot tell its own stamped log from an earlier one, so the
    # unstamped scored record reads none (PR #231 review round 4).
    normalized = json.loads((out / "normalized.json").read_text(encoding="utf-8"))
    del normalized["sample_logs_written"]
    (out / "normalized.json").write_text(json.dumps(normalized), encoding="utf-8")
    assert capability.sample_log(out, "gsm8k") is None

    # A rewrite of the same size is told apart by its content.
    before = capability.results_files(model_dir, "samples_*.jsonl")
    held = (model_dir / log).read_text(encoding="utf-8")
    (model_dir / log).write_text(held.replace('"x"', '"y"'), encoding="utf-8")
    assert len(held) == len((model_dir / log).read_text(encoding="utf-8")) and held != (model_dir / log).read_text()
    assert capability.results_files(model_dir, "samples_*.jsonl")[model_dir / log] != before[model_dir / log]

    # A call whose harness wrote nothing does not read what the dir already held.
    writes[:] = []
    with pytest.raises(FileNotFoundError, match="issue #175"):
        capability.run_lm_eval("model", out)


def test_a_moe_config_is_estimated_with_its_experts():
    """issue #188: the estimate counts the routed experts, the router and the output head, so a 30B MoE is not
    read as about 1B. The config is the shape Qwen/Qwen3-30B-A3B names (30.5B parameters)."""
    qwen3_moe = {"model_type": "qwen3_moe", "num_hidden_layers": 48, "hidden_size": 2048,
                 "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
                 "intermediate_size": 6144, "moe_intermediate_size": 768, "num_experts": 128,
                 "num_experts_per_tok": 8, "decoder_sparse_step": 1, "mlp_only_layers": [],
                 "vocab_size": 151936, "tie_word_embeddings": False}
    params, basis = backend.params_estimate(qwen3_moe)
    assert 29.5e9 < params < 31.5e9
    assert "128 routed experts of width 768 on 48 layers" in basis and "untied output head" in basis

    # The dense Qwen/Qwen3-4B shape (4.02B parameters, tied embedding) reads as itself too.
    qwen3_dense = {"num_hidden_layers": 36, "hidden_size": 2560, "num_attention_heads": 32,
                   "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9728, "vocab_size": 151936,
                   "tie_word_embeddings": True}
    params, basis = backend.params_estimate(qwen3_dense)
    assert 3.9e9 < params < 4.1e9 and "a dense MLP of 3 projections" in basis

    # A non-gated MLP holds two projections: facebook/opt-1.3b names 1.3B parameters.
    opt = {"model_type": "opt", "num_hidden_layers": 24, "hidden_size": 2048, "num_attention_heads": 32,
           "ffn_dim": 8192, "vocab_size": 50272}
    params, basis = backend.params_estimate(opt)
    assert 1.2e9 < params < 1.4e9 and "a dense MLP of 2 projections" in basis

    # A wrapper puts the model's keys on its text block; DeepSeek keeps its first k layers dense.
    wrapped = {"text_config": dict(qwen3_moe, first_k_dense_replace=2)}
    params_wrapped, basis = backend.params_estimate(wrapped)
    assert params_wrapped < backend.params_estimate(qwen3_moe)[0] and "2 dense layers" in basis


# -- issue #173: the split the tuner plans and the mapping the child is given -------------------------------------

def _two_cards(free_gib: int = 24, total_gib: int = 24) -> dict:
    """Two cards named by the test: the CI runner has no card, so the host it reads is the one written here."""
    cards = [{"index": i, "free_bytes": free_gib * GIB, "total_bytes": total_gib * GIB,
              "headroom_bytes": backend.headroom_bytes(total_gib * GIB)} for i in range(2)]
    return {"gpus": cards, "ram_available_bytes": 128 * GIB, "read_at": 0.0, "clock": "monotonic",
            "device_count": 2}


def _child_env(monkeypatch):
    seen: list = []

    def fake_run(cmd, capture_output=True, text=True, check=False, timeout=None, env=None):
        seen.append({"cmd": cmd, "env": env})

        class Proc:
            returncode = 0
            stdout = json.dumps({"status": "measured", "tokens": 64, "seconds": 1.0, "tokens_per_s": 64.0,
                                 "free_while_held_bytes": 10 * GIB, "pid": 1})
            stderr = ""

        return Proc()

    monkeypatch.setattr(backend, "run_child_command", fake_run)
    monkeypatch.setattr(backend, "card_free", lambda idx: 20 * GIB)
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    return seen


def test_a_named_card_plans_one_card_and_the_child_sees_that_card(monkeypatch):
    """issue #173: on two cards a model that fits one used to be planned as tp=2, then run in a child narrowed to
    one card, where vLLM cannot build a tp=2 engine. With a card named, the plan is on that card alone."""
    seen = _child_env(monkeypatch)
    decision = backend.decide_backend(
        "auto", "model", 64,
        lambda settings: backend.run_trial_child("model", settings, ["p"], 64, logical_card=1),
        snapshot=_two_cards(), size=8 * GIB, size_from="named by the test", trials_limit=1, logical_card=1)
    assert decision["backend"] == "vllm" and decision["cards_planned_on"] == [1]
    settings = decision["chosen"].get("settings") or decision["chosen"]
    assert settings["tensor_parallel_size"] == 1 and settings["pipeline_parallel_size"] == 1
    assert seen and all(call["env"]["CUDA_VISIBLE_DEVICES"] == "1" for call in seen)


def test_a_named_card_that_cannot_hold_the_model_offloads_instead_of_splitting(monkeypatch):
    _child_env(monkeypatch)
    snap = _two_cards(free_gib=12, total_gib=24)
    candidates = backend.vllm_candidates(backend.plan_snapshot(snap, 0), 16 * GIB, 64)
    assert candidates and all(c["tensor_parallel_size"] == 1 and c["pipeline_parallel_size"] == 1
                              for c in candidates)
    assert all(c["cpu_offload_gb"] > 0 for c in candidates)


def test_a_candidate_that_spans_cards_keeps_the_inherited_mapping(monkeypatch):
    """issue #173: a tp=2 or pp=2 candidate is not run in a child that sees one card."""
    seen = _child_env(monkeypatch)
    for settings in ({"tensor_parallel_size": 2, "pipeline_parallel_size": 1},
                     {"tensor_parallel_size": 1, "pipeline_parallel_size": 2}):
        record = backend.run_trial_child("model", settings, ["p"], 64, logical_card=0)
        assert seen[-1]["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
        assert "--mapping-resolved" not in seen[-1]["cmd"]
        assert record["child_mapping"].startswith("not narrowed: the candidate spans 2 cards")
        labels = backend.run_labels_child("model", settings, ["p"], logical_card=0)
        assert seen[-1]["env"]["CUDA_VISIBLE_DEVICES"] == "0,1" and "spans 2 cards" in labels["child_mapping"]


def test_no_named_card_plans_over_every_card_and_the_child_keeps_them(monkeypatch):
    seen = _child_env(monkeypatch)
    monkeypatch.setattr(backend, "head_counts", lambda model, revision=None: HEADS)
    decision = backend.decide_backend(
        "auto", "model", 64,
        lambda settings: backend.run_trial_child("model", settings, ["p"], 64, logical_card=None),
        snapshot=_two_cards(), size=8 * GIB, size_from="named by the test", trials_limit=1, logical_card=None)
    settings = decision["chosen"].get("settings") or decision["chosen"]
    assert settings["tensor_parallel_size"] == 2 and decision["cards_planned_on"] == [0, 1]
    assert all(call["env"]["CUDA_VISIBLE_DEVICES"] == "0,1" for call in seen)


def test_a_named_card_missing_from_the_snapshot_is_named_as_the_fallback_reason(monkeypatch):
    _child_env(monkeypatch)
    decision = backend.decide_backend("auto", "model", 64, lambda s: {}, snapshot=_two_cards(), size=8 * GIB,
                                      size_from="named by the test", logical_card=5)
    assert decision["backend"] == "hf" and "is not in the snapshot" in decision["fallback_reason"]


def test_a_spanning_candidate_reads_memory_on_the_device_the_child_reads(monkeypatch):
    """PR #239 review round 1: with the mapping kept, the child reads device 0, so the parent reads device 0 too."""
    _child_env(monkeypatch)
    read: list = []
    monkeypatch.setattr(backend, "card_free", lambda idx: read.append(idx) or 20 * GIB)
    record = backend.run_trial_child("model", {"tensor_parallel_size": 2}, ["p"], 64, logical_card=1)
    assert set(read) == {0} and record["device_read_by_the_parent"] == 0
    assert record["memory_read_on"].startswith("device 0 of the inherited mapping only")
    read.clear()
    record = backend.run_trial_child("model", {"tensor_parallel_size": 1}, ["p"], 64, logical_card=1)
    assert set(read) == {1} and "memory_read_on" not in record


def test_the_utilization_is_a_fraction_of_the_card_the_card_has_free():
    """vLLM reads `gpu_memory_utilization` against the card's total and asks for that much at start, so a card
    another process half holds is asked for at most what it has free after the headroom. The card here is named by
    the test: 80 GiB total, 40 GiB free, a 16 GiB model (issue #252, PR #319 review round 1)."""
    s = snap([(40 * GIB, 80 * GIB)])
    candidate = backend.vllm_candidates(s, 16 * GIB, 256, steps=(1,))[0]
    margin = backend.UTILIZATION_MARGIN
    asked = candidate["gpu_memory_utilization"] * 80 * GIB
    assert asked <= 40 * GIB - margin
    assert candidate["gpu_memory_utilization"] == math.floor((40 * GIB - margin) / (80 * GIB) * 100) / 100
    # The activation headroom stays inside the fraction: vLLM fits activations within it (PR #319 review round 1).
    assert asked > 40 * GIB - backend.headroom_bytes(80 * GIB)
    read = candidate["gpu_memory_utilization_read_on"]
    assert read["cards"][0]["total_bytes"] == 80 * GIB and read["cards"][0]["free_bytes"] == 40 * GIB
    # A free card is capped, and two cards are read on the tighter one.
    assert backend.vllm_candidates(snap([(80 * GIB, 80 * GIB)]), 16 * GIB, 256, steps=(1,))[0][
        "gpu_memory_utilization"] == 0.95
    two = backend.vllm_candidates(snap([(70 * GIB, 80 * GIB), (30 * GIB, 80 * GIB)]), 16 * GIB, 256, steps=(1,),
                                 heads=HEADS)[0]
    assert two["gpu_memory_utilization"] * 80 * GIB <= 30 * GIB


def test_the_offload_is_named_per_card_and_the_ram_cap_reads_every_card():
    """vLLM reads `cpu_offload_gb` per card, so a two-card split asks each card for its own shortfall and takes that
    amount on both. The cards and the RAM are named by the test: two cards with 16 GiB free of 24, a 60 GiB model,
    48 GiB of RAM (issue #253)."""
    s = snap([(16 * GIB, 24 * GIB), (16 * GIB, 24 * GIB)], ram_gib=48)
    plan = backend.split_plan(s, 60 * GIB)
    assert plan["tensor_parallel_size"] * plan["pipeline_parallel_size"] == 2
    candidate = backend.vllm_candidates(s, 60 * GIB, 256, steps=(1,))[0]
    # The RAM the run takes is the per-card amount on both cards, and it stays under the cap.
    taken = candidate["cpu_offload_gb"] * GIB * 2
    assert taken <= plan["ram_cap_bytes"]
    assert plan["offload_bytes"] == plan["offload_per_card_bytes"] * 2
    # With RAM to spare, each card is asked for its own shortfall of the equal share, not the summed one.
    roomy = snap([(16 * GIB, 24 * GIB), (16 * GIB, 24 * GIB)], ram_gib=200)
    per_card = backend.vllm_candidates(roomy, 60 * GIB, 256, steps=(1,))[0]["cpu_offload_gb"]
    # Each card holds what the shared fraction leaves it after the headroom (issue #693, PR #762 review round 7).
    room = min(16 - 24 / 20, backend.card_fraction(roomy["gpus"][0]) * 24 - 24 / 20)
    share_short = 30 - room
    assert abs(per_card - share_short) < 0.02 and not backend.split_plan(roomy, 60 * GIB)["offload_capped_by_ram"]


def test_a_need_just_under_the_cap_is_not_rounded_past_it():
    """The need is rounded up and the cap down before they are compared, so the amount passed stays under the cap.
    The card and RAM are named by the test: the per-card need sits a hair above the cap's hundredth (PR #320
    review round 1)."""
    total = 24 * GIB
    free = 16 * GIB
    cap = free - backend.headroom_bytes(total)
    model = cap + int(10.001 * GIB)
    s = snap([(free, total)], ram_gib=0)
    s["ram_available_bytes"] = backend.RAM_RESERVE + int(10.001 * GIB)
    plan = backend.split_plan(s, model)
    candidate = backend.vllm_candidates(s, model, 256, steps=(1,))[0]
    assert candidate["cpu_offload_gb"] * GIB <= plan["ram_cap_bytes"]


def write_safetensors(path: Path, tensors: dict[str, list[int]]) -> None:
    """A safetensors file holding only its header: the shapes are what the size readers read."""
    header = json.dumps({name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
                         for name, shape in tensors.items()}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header)


def moe_checkpoint(tmp_path: Path) -> Path:
    art = tmp_path / "moe"
    art.mkdir()
    write_safetensors(art / "model-00001-of-00002.safetensors", {
        "model.layers.0.self_attn.q_proj.weight": [64, 64],
        "model.layers.0.mlp.experts.gate_up_proj": [4, 128, 64],
        "model.layers.0.mlp.shared_expert.up_proj.weight": [64, 64]})
    write_safetensors(art / "model-00002-of-00002.safetensors", {
        "model.layers.1.mlp.experts.0.down_proj.weight": [64, 64],
        "model.embed_tokens.weight": [100, 64]})
    (art / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.1.mlp.experts.0.down_proj.weight": "model-00002-of-00002.safetensors"}}), encoding="utf-8")
    return art


def test_the_expert_size_counts_only_the_routed_experts(tmp_path):
    size, layer, how = backend.expert_bytes(moe_checkpoint(tmp_path))
    # the routed experts of both shards, not attention, the embedding, or the shared expert
    assert size == (4 * 128 * 64 + 64 * 64) * 2
    assert layer == 4 * 128 * 64 * 2  # the larger layer's experts, which vLLM offloads as whole parameters
    assert "experts" in how
    dense = tmp_path / "dense"
    dense.mkdir()
    write_safetensors(dense / "model.safetensors", {"model.layers.0.mlp.up_proj.weight": [64, 64]})
    assert backend.expert_bytes(dense)[0] == 0
    # shards saved without an index are read as a complete set
    unindexed = tmp_path / "unindexed"
    unindexed.mkdir()
    for f in moe_checkpoint(tmp_path / "y" if (tmp_path / "y").mkdir() is None else None).glob("model-*"):
        (unindexed / f.name).write_bytes(f.read_bytes())
    assert backend.expert_bytes(unindexed)[0] == size
    (unindexed / "model-00002-of-00002.safetensors").unlink()
    assert backend.expert_bytes(unindexed)[0] is None
    (tmp_path / "x").mkdir()
    gone = moe_checkpoint(tmp_path / "x")
    (gone / "model-00002-of-00002.safetensors").unlink()
    assert backend.expert_bytes(gone)[0] is None


def test_the_offload_is_only_the_experts_when_they_hold_the_amount():
    # One card short of the model by about 29 GiB, as Qwen3.6-35B-A3B was on one RTX A6000 (issue #763).
    s = snap([(44 * GIB, 48 * GIB)], ram_gib=46)
    offloaded = backend.vllm_candidates(s, 66 * GIB, 256, heads=HEADS, experts=(61 * GIB, 1536 * 2**20, "named by the test"))[0]
    assert offloaded["cpu_offload_gb"] > 0
    assert offloaded["cpu_offload_params"] == ["experts"]
    assert "only the experts" in offloaded["cpu_offload_params_named_by"]
    # experts smaller than the amount: the offload stays the leading weights
    few = backend.vllm_candidates(s, 66 * GIB, 256, heads=HEADS, experts=(10 * GIB, 1536 * 2**20, "named by the test"))[0]
    assert few["cpu_offload_params"] is None and "less than it offloads" in few["cpu_offload_params_named_by"]
    # RAM that holds the amount but not one layer's fused experts past it: the leading weights
    tight = snap([(44 * GIB, 48 * GIB)], ram_gib=32)
    over = backend.vllm_candidates(tight, 66 * GIB, 256, heads=HEADS,
                                   experts=(61 * GIB, 8 * GIB, "named by the test"))[0]
    assert over["cpu_offload_gb"] > 0 and over["cpu_offload_params"] is None
    assert "offloads whole" in over["cpu_offload_params_named_by"]
    # a pipeline split: a stage's experts are not an equal share, so the offload stays the leading weights
    two = snap([(30 * GIB, 48 * GIB), (20 * GIB, 24 * GIB)], ram_gib=46)
    piped = backend.vllm_candidates(two, 66 * GIB, 256, heads=HEADS, experts=(61 * GIB, 1536 * 2**20, "named by the test"))[0]
    assert piped["pipeline_parallel_size"] == 2 and piped["cpu_offload_gb"] > 0
    assert piped["cpu_offload_params"] is None and "pipeline stage" in piped["cpu_offload_params_named_by"]
    # an engine that cannot be told the targets, and a model that fits, name none
    assert backend.vllm_candidates(s, 66 * GIB, 256, heads=HEADS)[0]["cpu_offload_params"] is None
    fits = backend.vllm_candidates(s, 8 * GIB, 256, heads=HEADS, experts=(6 * GIB, 1536 * 2**20, "named by the test"))[0]
    assert fits["cpu_offload_params"] is None and fits["cpu_offload_params_named_by"] == "nothing is offloaded"


def test_the_targets_reach_the_engine_as_a_set_and_the_record_names_them(monkeypatch):
    import sys

    built = {}
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kw: built.update(kw)))
    settings = {"cpu_offload_gb": 26.5, "cpu_offload_params": ["experts"], "max_num_seqs": 8}
    backend.build_vllm_engine(settings, "org/moe", "a" * 40)
    assert built["cpu_offload_params"] == {"experts"} and built["cpu_offload_gb"] == 26.5
    built.clear()
    backend.build_vllm_engine({**settings, "cpu_offload_params": None}, "org/moe")
    assert "cpu_offload_params" not in built
    record = backend.backend_record({"backend": "vllm", "chosen": settings})
    assert record["model_loading"]["cpu_offload_params"] == ["experts"]


def test_the_harness_path_offloads_the_leading_weights_and_says_why():
    s = snap([(44 * GIB, 48 * GIB)], ram_gib=46)
    decision = backend.derive_settings("vllm", "org/moe", 256, snapshot=s, size=66 * GIB, size_from="named")
    assert decision["chosen"]["cpu_offload_params"] is None
    assert "lm-eval" in decision["chosen"]["cpu_offload_params_named_by"]
    assert "cpu_offload_params" not in backend.model_args_for(decision["chosen"], "org/moe")


def test_an_engine_that_does_not_import_names_no_targets(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", None)
    assert backend.vllm_takes_offload_params() is False


def test_the_leading_weights_are_weighed_when_the_expert_only_offload_produces_no_rate(monkeypatch):
    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setattr(backend, "vllm_takes_offload_params", lambda: True)
    monkeypatch.setattr(backend, "expert_bytes", lambda m, r=None: (61 * GIB, 1536 * 2**20, "named by the test"))
    monkeypatch.setattr(backend, "head_counts", lambda m, r=None: HEADS)
    s = snap([(44 * GIB, 48 * GIB)], ram_gib=46)
    seen = []

    def run_trial(settings, works=True):
        seen.append((settings["cpu_offload_params"], settings["max_num_seqs"]))
        if settings["cpu_offload_params"] and not works:
            return {"status": "failed", "reason": "the engine names its experts otherwise"}
        return {"status": "measured", "tokens": 2048, "seconds": 64 / settings["max_num_seqs"],
                "tokens_per_s": 32.0 * settings["max_num_seqs"]}

    # an engine that offloads the experts: only the expert-only steps are weighed
    decision = backend.decide_backend("auto", "m", 256, run_trial, snapshot=s, size=66 * GIB, trials_limit=3)
    assert seen == [(["experts"], 1), (["experts"], 2), (["experts"], 4)]
    assert decision["chosen"]["cpu_offload_params"] == ["experts"]
    # an engine that names them otherwise: every step again at the leading weights, the fastest adopted
    seen.clear()
    decision = backend.decide_backend("auto", "m", 256, lambda st: run_trial(st, works=False), snapshot=s,
                                      size=66 * GIB, trials_limit=3)
    # the first expert-only step answers, and the rest of the limit is the leading weights from the first step up
    assert seen == [(["experts"], 1), (None, 1), (None, 2)]
    assert decision["chosen"]["cpu_offload_params"] is None and decision["chosen"]["max_num_seqs"] == 2
    assert decision["candidates_weighed"] == 3 and decision["candidates_failed"] == 1
    assert decision["backend"] == "vllm"
    # one trial only: the leading weights
    seen.clear()
    backend.decide_backend("auto", "m", 256, run_trial, snapshot=s, size=66 * GIB, trials_limit=1)
    assert seen == [(None, 1)]


def test_the_pinning_copy_counts_against_the_ram():
    # the amount and one layer fit, but not the amount and the two copies pinning holds at once
    s = snap([(44 * GIB, 48 * GIB)], ram_gib=36)
    c = backend.vllm_candidates(s, 66 * GIB, 256, heads=HEADS, experts=(61 * GIB, 5 * GIB, "named by the test"))[0]
    assert c["cpu_offload_gb"] + 5 < 34 < c["cpu_offload_gb"] + 10
    assert c["cpu_offload_params"] is None and "two copies" in c["cpu_offload_params_named_by"]


def _editable_vllm(monkeypatch, tmp_path, why):
    import importlib.util
    from importlib import metadata

    from ablator import vendor
    src = tmp_path / "vendor" / "vllm"
    src.mkdir(parents=True)
    (src / vendor.STAMP_NAME).write_text("{}")

    class Dist:
        def read_text(self, name):
            return json.dumps({"url": src.as_uri(), "dir_info": {"editable": True}})

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "vllm" else real(n, *a))
    monkeypatch.setattr(metadata, "distribution", lambda n: Dist())
    seen = []
    monkeypatch.setattr(backend, "vllm_unusable", REAL_VLLM_UNUSABLE)
    monkeypatch.setattr(vendor, "check", lambda d, n, **k: seen.append((Path(d), n)) or why)
    return src, seen


def test_a_vendored_vllm_whose_build_no_longer_fits_is_not_used(monkeypatch, tmp_path):
    # the host is named here: an editable vLLM that `ablator vendor` stamped, built against another torch
    src, seen = _editable_vllm(monkeypatch, tmp_path, "it was compiled against {'torch': '2.14.0'}")
    assert not backend.vllm_available()
    assert seen == [(src.parent, "vllm")]
    decision = backend.decide_backend("auto", "model", 256, lambda st: {"status": "failed"},
                                     snapshot=snap([(48 * GIB, 49 * GIB)]))
    assert decision["backend"] == "hf"
    assert "compiled against" in decision["fallback_reason"] and str(src) in decision["fallback_reason"]


def test_a_vendored_vllm_whose_build_fits_is_used(monkeypatch, tmp_path):
    _editable_vllm(monkeypatch, tmp_path, None)
    assert backend.vllm_unusable() is None


def test_a_vendored_vllm_whose_stamp_was_taken_back_is_not_used(monkeypatch, tmp_path):
    # `ablator vendor` takes a stamp back when a later install moved torch, and the editable install stays
    from ablator import vendor
    src, seen = _editable_vllm(monkeypatch, tmp_path, "it has no stamp of a finished build (run `ablator vendor`)")
    (src / vendor.STAMP_NAME).unlink()
    (src.parent / vendor.MANIFEST_NAME).write_text(
        json.dumps({"engines": {"vllm": {"git": "u", "commit": "a" * 40, "build": "vllm", "package": "vllm"}}}))
    assert "no stamp" in backend.vllm_unusable()
    assert seen == [(src.parent, "vllm")]


def test_an_editable_vllm_ablator_did_not_build_is_used(monkeypatch, tmp_path):
    from ablator import vendor
    src, seen = _editable_vllm(monkeypatch, tmp_path, "never asked")
    (src / vendor.STAMP_NAME).unlink()
    assert backend.vllm_unusable() is None and seen == []
