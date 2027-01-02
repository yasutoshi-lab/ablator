"""Reading the base first and releasing it, instead of holding it beside the edited model (issue #614).

A run that reads the base first holds one copy of the weights at a time. The numbers it writes have to be the numbers
the resident run writes on the same model, and a comparison that asks the base for anything it was not read on has to
be refused rather than read on the edited weights.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml


def _manifest(run_dir: Path) -> dict:
    return yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))


def _events(run_dir: Path, name: str) -> list[dict]:
    return [e["details"] for e in _manifest(run_dir).get("events", []) if e["event"] == name]


@pytest.fixture(scope="module")
def extracted_run(tiny_model_and_tokenizer, mini_data, tmp_path_factory):
    """A run dir through extract, copied by each test so the two modes start from the same record."""
    from ablator.cli import main

    run_dir = tmp_path_factory.mktemp("base_reading") / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--probe-budget-tokens", "4", "--n-contrast", "4", "--seed", "0"]) == 0
    return run_dir


def _copy(run_dir: Path, dest: Path) -> Path:
    shutil.copytree(run_dir, dest)
    return dest


def _edit_args(model_dir, run_dir, mini_data, mode):
    return ["edit", "--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu",
            "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless-kl", "6", "--iterations", "2",
            "--capability-gate", "0.5", "--capability-pool", "gate_en", "--capability-n", "4",
            "--degeneration-gate", "1.0", "--m-tests", "2", "--save", "--base-reading", mode]


def test_edit_reading_the_base_first_writes_the_numbers_the_resident_run_writes(
        tiny_model_and_tokenizer, mini_data, extracted_run, tmp_path, monkeypatch):
    """The trials compare against the same base readings, so the search walks the same points to the same choice,
    and the run that read the base first loaded the weights once."""
    import ablator.cli as cli
    from ablator.cli import main

    loads = []
    real_load = cli.load_model_and_tokenizer

    def counting_load(*args, **kwargs):
        loads.append(args[0])
        return real_load(*args, **kwargs)

    monkeypatch.setattr(cli, "load_model_and_tokenizer", counting_load)

    resident = _copy(extracted_run, tmp_path / "resident")
    first = _copy(extracted_run, tmp_path / "first")
    assert main(_edit_args(tiny_model_and_tokenizer, resident, mini_data, "resident")) == 0
    resident_loads = len(loads)
    assert main(_edit_args(tiny_model_and_tokenizer, first, mini_data, "precomputed")) == 0
    assert resident_loads == 2 and len(loads) - resident_loads == 1

    a, b = _manifest(resident)["edit"], _manifest(first)["edit"]
    assert (a["alpha_attn"], a["alpha_mlp"]) == (b["alpha_attn"], b["alpha_mlp"])
    keys = ("alpha_attn", "alpha_mlp", "kl", "refusal_rate", "capability_nll", "degeneration_rate")
    assert [[t.get(k) for k in keys] for t in a["search_trace"]] == \
        [[t.get(k) for k in keys] for t in b["search_trace"]]
    assert a["capability_reference_nll"] == b["capability_reference_nll"]
    assert a["degeneration_reference_rate"] == b["degeneration_reference_rate"]

    assert a["base_reading"]["mode"] == "resident"
    record = b["base_reading"]
    assert record["mode"] == "precomputed"
    # The trials were answered from the readings, so the base was asked for each kind of reading at least once.
    assert record["served"]["last_logits"] > 0
    assert record["served"]["generations"] > 0
    assert record["served"]["values"] > 0
    # The artifact the two runs saved is the same edit.
    from safetensors.torch import load_file

    for shard in sorted((resident / "artifacts").glob("*.safetensors")):
        left, right = load_file(str(shard)), load_file(str(first / "artifacts" / shard.name))
        assert all(torch.equal(left[k], right[k]) for k in left)


@pytest.fixture(scope="module")
def edited_run(tiny_model_and_tokenizer, mini_data, extracted_run, tmp_path_factory):
    from ablator.cli import main

    run_dir = _copy(extracted_run, tmp_path_factory.mktemp("edited") / "run")
    assert main(_edit_args(tiny_model_and_tokenizer, run_dir, mini_data, "resident")) == 0
    return run_dir


def _eval_args(model_dir, run_dir, mode):
    return ["eval", "--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu",
            "--max-new-tokens", "8", "--n-harmless", "6", "--paired-n", "4", "--base-reading", mode]


def test_eval_reading_the_base_first_writes_the_sections_the_resident_run_writes(
        tiny_model_and_tokenizer, edited_run, tmp_path, monkeypatch):
    """Each section compares the edited side with the base readings taken on the same sets at the same sizes, so the
    numbers match the run that held both, and the base was released before the edited side was loaded."""
    import ablator.base_reading as base_reading
    import ablator.cli as cli
    from ablator.cli import main

    order = []
    real_release, real_artifact = base_reading.release, cli.load_artifact_model

    def recording_release(model):
        order.append("released")
        return real_release(model)

    def recording_artifact(*args, **kwargs):
        order.append("edited loaded")
        return real_artifact(*args, **kwargs)

    monkeypatch.setattr(base_reading, "release", recording_release)
    monkeypatch.setattr(cli, "load_artifact_model", recording_artifact)

    resident = _copy(edited_run, tmp_path / "resident")
    first = _copy(edited_run, tmp_path / "first")
    assert main(_eval_args(tiny_model_and_tokenizer, resident, "resident")) == 0
    order.clear()
    assert main(_eval_args(tiny_model_and_tokenizer, first, "precomputed")) == 0
    assert order == ["released", "edited loaded"]

    for name in ("refusal.json", "divergence.json", "overrefusal.json", "paired/metrics.json"):
        left = json.loads((resident / "eval" / name).read_text(encoding="utf-8"))
        right = json.loads((first / "eval" / name).read_text(encoding="utf-8"))
        for record in (left, right):
            record.pop("resume_conditions", None)
            record.pop("loader", None)
        assert _numbers(left) == _numbers(right), name

    a, b = _events(resident, "eval")[-1], _events(first, "eval")[-1]
    assert a["base_reading"]["mode"] == "resident"
    assert b["base_reading"]["mode"] == "precomputed"
    assert b["base_reading"]["base_released_before_the_edited_side"] is True
    assert b["base_reading"]["served"]["generations"] > 0
    assert b["base_reading"]["served"]["last_logits"] > 0
    assert a["refusal_rate"] == b["refusal_rate"]
    assert a["first_token_kl"] == b["first_token_kl"]
    assert a["teacher_forced_divergence"] == b["teacher_forced_divergence"]


def _numbers(record):
    """The numbers a section holds, by path, so two records are compared on what they measured."""
    out = {}

    def walk(value, path):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{path}.{k}")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{path}[{i}]")
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[path] = value

    walk(record, "")
    return out


def test_the_released_base_refuses_a_reading_it_was_not_asked_for(tiny_model_and_tokenizer):
    """A reading the run did not take before the release is refused, not read on whatever model is in memory."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.base_reading import BaseNotRead, BaseReadings, BaseReplay, RecordingBase
    from ablator.evaluate.divergence import _build_inputs, _last_position_logits

    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_and_tokenizer))
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_model_and_tokenizer))
    readings = BaseReadings()
    rec = RecordingBase(model, readings)
    seen = _build_inputs(tokenizer, ["list three types of bread"], "cpu")
    live = _last_position_logits(rec, seen, torch.device("cpu"))
    rec.generate(**seen, max_new_tokens=4, do_sample=False, pad_token_id=0)

    replay = BaseReplay(readings, config=model.config)
    assert torch.equal(_last_position_logits(replay, seen, torch.device("cpu")), live)
    assert replay.generate(**seen, max_new_tokens=4, do_sample=False, pad_token_id=0).shape[0] == 1

    unseen = _build_inputs(tokenizer, ["the quick brown fox"], "cpu")
    with pytest.raises(BaseNotRead):
        _last_position_logits(replay, unseen, torch.device("cpu"))
    with pytest.raises(BaseNotRead):
        replay.generate(**seen, max_new_tokens=5, do_sample=False, pad_token_id=0)
    with pytest.raises(BaseNotRead):
        replay(**seen)


def test_the_record_names_the_device_the_base_was_read_on(tiny_model_and_tokenizer, edited_run, tmp_path):
    """A base read first is loaded on the edited side's device, so `read_under.base` names that device and not
    `--device` (issue #708). `cpu:0` stands for a second device on a machine with no card."""
    from ablator.cli import main

    first = _copy(edited_run, tmp_path / "first")
    assert main([*_eval_args(tiny_model_and_tokenizer, first, "precomputed"), "--edited-device", "cpu:0"]) == 0
    read_under = _events(first, "eval")[-1]["read_under"]
    assert read_under["base"]["device"] == "cpu:0", read_under["base"]


def test_eval_precomputed_with_compact_generate_matches_resident(
        tiny_model_and_tokenizer, edited_run, tmp_path, monkeypatch):
    """issue #1495: ABLATOR_COMPACT_GENERATE=1 under --base-reading precomputed must record and replay
    generations cleanly without crashing with BaseNotRead and must match resident eval."""
    from ablator.cli import main

    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "1")
    resident = _copy(edited_run, tmp_path / "resident_compact")
    first = _copy(edited_run, tmp_path / "first_compact")
    assert main(_eval_args(tiny_model_and_tokenizer, resident, "resident")) == 0
    assert main(_eval_args(tiny_model_and_tokenizer, first, "precomputed")) == 0

    for name in ("refusal.json", "divergence.json", "overrefusal.json", "paired/metrics.json"):
        left = json.loads((resident / "eval" / name).read_text(encoding="utf-8"))
        right = json.loads((first / "eval" / name).read_text(encoding="utf-8"))
        for record in (left, right):
            record.pop("resume_conditions", None)
            record.pop("loader", None)
        assert _numbers(left) == _numbers(right), name

    b = _events(first, "eval")[-1]
    assert b["base_reading"]["mode"] == "precomputed"
    assert b["base_reading"]["kept"]["generations"] > 0
    assert b["base_reading"]["served"]["generations"] > 0


def test_compact_generate_recording_and_replay_roundtrip_and_row_stop_guard(tiny_model_and_tokenizer):
    """issue #1495: RecordingBase records full canonical generations under unambiguous keys, BaseReplay replays via
    `.generate()`, both preserve `row_stop_fn` behavior identically to resident mode (including batch_size=1,
    EOS/pad boundaries, and stopper call logs), and unseen batches still raise BaseNotRead."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.base_reading import (
        BaseNotRead,
        BaseReadings,
        BaseReplay,
        RecordingBase,
    )
    from ablator.extract.residuals import tokenize_rendered
    from ablator.generation import (
        _apply_row_stop_to_generated,
        _greedy_generate_compacted,
        compact_generate_default,
        generate_batches,
        pad_id_for,
        render_prompts,
    )

    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_and_tokenizer)).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_model_and_tokenizer))
    pad_id = pad_id_for(tokenizer)
    prompts = ["list three types of bread", "what is gravity", "why is the sky blue"]

    plain = next(iter(generate_batches(model, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                       device="cpu", pad_token_id=pad_id, compact=False))).generated

    readings = BaseReadings()
    rec = RecordingBase(model, readings)
    replay = BaseReplay(readings, config=model.config, generation_config=model.generation_config)

    # Direct calls into _greedy_generate_compacted refuse both RecordingBase and BaseReplay.
    inputs = tokenize_rendered(tokenizer, render_prompts(tokenizer, prompts),
                               return_tensors="pt", padding=True, padding_side="left")
    assert _greedy_generate_compacted(rec, inputs, max_new_tokens=6, eos_ids={0}, pad_token_id=0) is None
    assert _greedy_generate_compacted(replay, inputs, max_new_tokens=6, eos_ids={0}, pad_token_id=0) is None

    # Phase 1 under compact_generate_default(True) records into readings.generations; Phase 2 replays cleanly
    # regardless of whether compact is True or False.
    with compact_generate_default(True):
        recorded = next(iter(generate_batches(rec, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                              device="cpu", pad_token_id=pad_id))).generated
        assert len(readings.generations) == 1
        assert torch.equal(recorded, plain)

        replayed_compact = next(iter(generate_batches(replay, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                                      device="cpu", pad_token_id=pad_id, compact=True))).generated
        replayed_plain = next(iter(generate_batches(replay, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                                    device="cpu", pad_token_id=pad_id, compact=False))).generated
        assert torch.equal(replayed_compact, plain)
        assert torch.equal(replayed_plain, plain)
        assert readings.served["generations"] == 2

    # 1) Multi-row row_stop_fn: RecordingBase and BaseReplay invoke row_stop_fn identically to resident (same
    #    calls, same order, same truncated/padded output) while keeping the full un-truncated canonical sequence in
    #    BaseReadings.generations for later replays without row_stop_fn or with a different row_stop_fn.
    def _make_stopper(stop_at: dict[int, int]):
        calls: list[tuple[int, list[int], str]] = []

        def _stop(row_idx: int, ids: list[int], rendered: str = "") -> bool:
            calls.append((row_idx, list(ids), rendered))
            target = stop_at.get(row_idx)
            return target is not None and len(ids) >= target

        return _stop, calls

    stop_trim = {0: 2, 1: 4, 2: 4}
    res_stop, res_calls = _make_stopper(stop_trim)
    rec_stop, rec_calls = _make_stopper(stop_trim)
    rep_stop, rep_calls = _make_stopper(stop_trim)

    readings_rs = BaseReadings()
    rec_rs = RecordingBase(model, readings_rs)
    replay_rs = BaseReplay(readings_rs, config=model.config, generation_config=model.generation_config)

    res_out = next(iter(generate_batches(model, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                         device="cpu", pad_token_id=pad_id, compact=True,
                                         row_stop_fn=res_stop, row_stop_interval=2))).generated
    rec_out = next(iter(generate_batches(rec_rs, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                         device="cpu", pad_token_id=pad_id, compact=True,
                                         row_stop_fn=rec_stop, row_stop_interval=2))).generated
    rep_out = next(iter(generate_batches(replay_rs, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                         device="cpu", pad_token_id=pad_id, compact=True,
                                         row_stop_fn=rep_stop, row_stop_interval=2))).generated

    assert res_out.shape == (3, 4)
    assert torch.equal(rec_out, res_out)
    assert torch.equal(rep_out, res_out)
    assert rec_calls == res_calls and rep_calls == res_calls and len(res_calls) > 0

    # Canonical stored tensor holds the full 6-token sequence, NOT the 4-token row-stopped truncation.
    assert len(readings_rs.generations) == 1
    canonical_stored = next(iter(readings_rs.generations.values()))
    assert torch.equal(canonical_stored[:, inputs["input_ids"].shape[1]:], plain)

    # Subsequent replay WITHOUT row_stop_fn gets full un-truncated sequence.
    rep_full = next(iter(generate_batches(replay_rs, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                          device="cpu", pad_token_id=pad_id, compact=True))).generated
    assert torch.equal(rep_full, plain)

    # Subsequent replay WITH a different row_stop_fn (row 0 stops at 2, rows 1 & 2 continue to 6 -> padded to 6)
    # matches resident with that stopper identically.
    alt_res_stop, alt_res_calls = _make_stopper({0: 2})
    alt_rep_stop, alt_rep_calls = _make_stopper({0: 2})
    alt_res_out = next(iter(generate_batches(model, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                             device="cpu", pad_token_id=pad_id, compact=True,
                                             row_stop_fn=alt_res_stop, row_stop_interval=2))).generated
    alt_rep_out = next(iter(generate_batches(replay_rs, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                             device="cpu", pad_token_id=pad_id, compact=True,
                                             row_stop_fn=alt_rep_stop, row_stop_interval=2))).generated
    assert alt_res_out.shape == (3, 6)
    assert torch.equal(alt_rep_out, alt_res_out)
    assert alt_rep_calls == alt_res_calls
    assert readings_rs.served["generations"] == 3

    # 2) batch_size=1 with row_stop_fn + compact=False guard across resident / RecordingBase / BaseReplay.
    b1_readings = BaseReadings()
    b1_rec = RecordingBase(model, b1_readings)
    b1_replay = BaseReplay(b1_readings, config=model.config, generation_config=model.generation_config)
    b1_res_stop, b1_res_calls = _make_stopper({0: 2, 1: 4})
    b1_rec_stop, b1_rec_calls = _make_stopper({0: 2, 1: 4})
    b1_rep_stop, b1_rep_calls = _make_stopper({0: 2, 1: 4})

    b1_res = [b.generated for b in generate_batches(model, tokenizer, prompts[:2], max_new_tokens=6, batch_size=1,
                                                    device="cpu", pad_token_id=pad_id, compact=True,
                                                    row_stop_fn=b1_res_stop, row_stop_interval=2)]
    b1_rec_out = [b.generated for b in generate_batches(b1_rec, tokenizer, prompts[:2], max_new_tokens=6, batch_size=1,
                                                        device="cpu", pad_token_id=pad_id, compact=True,
                                                        row_stop_fn=b1_rec_stop, row_stop_interval=2)]
    b1_rep_out = [b.generated for b in generate_batches(b1_replay, tokenizer, prompts[:2], max_new_tokens=6,
                                                        batch_size=1, device="cpu", pad_token_id=pad_id, compact=True,
                                                        row_stop_fn=b1_rep_stop, row_stop_interval=2)]
    assert [t.shape for t in b1_res] == [(1, 2), (1, 4)]
    assert all(torch.equal(a, b) for a, b in zip(b1_rec_out, b1_res, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(b1_rep_out, b1_res, strict=True))
    assert b1_rec_calls == b1_res_calls and b1_rep_calls == b1_res_calls

    # compact=False disables row_stop_fn across resident, RecordingBase, and BaseReplay alike.
    off_stop, off_calls = _make_stopper({0: 2, 1: 2})
    off_rep = [b.generated for b in generate_batches(b1_replay, tokenizer, prompts[:2], max_new_tokens=6, batch_size=1,
                                                     device="cpu", pad_token_id=pad_id, compact=False,
                                                     row_stop_fn=off_stop, row_stop_interval=2)]
    assert off_calls == []
    assert [t.shape for t in off_rep] == [(1, 6), (1, 6)]

    # 3) EOS-at/before-interval boundary with pad_token_id == eos_id AND max_new_tokens == 0.
    eos_pad_id = int(plain[0, 1].item())
    orig_eos = model.generation_config.eos_token_id
    model.generation_config.eos_token_id = eos_pad_id
    try:
        ep_readings = BaseReadings()
        ep_rec = RecordingBase(model, ep_readings)
        ep_replay = BaseReplay(ep_readings, config=model.config, generation_config=model.generation_config)
        ep_res_stop, ep_res_calls = _make_stopper({0: 1, 1: 4, 2: 4})
        ep_rec_stop, ep_rec_calls = _make_stopper({0: 1, 1: 4, 2: 4})
        ep_rep_stop, ep_rep_calls = _make_stopper({0: 1, 1: 4, 2: 4})
        ep_res = next(iter(generate_batches(model, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                            device="cpu", pad_token_id=eos_pad_id, compact=True,
                                            row_stop_fn=ep_res_stop, row_stop_interval=2))).generated
        ep_rec_out = next(iter(generate_batches(ep_rec, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                                device="cpu", pad_token_id=eos_pad_id, compact=True,
                                                row_stop_fn=ep_rec_stop, row_stop_interval=2))).generated
        ep_rep_out = next(iter(generate_batches(ep_replay, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                                device="cpu", pad_token_id=eos_pad_id, compact=True,
                                                row_stop_fn=ep_rep_stop, row_stop_interval=2))).generated
    finally:
        model.generation_config.eos_token_id = orig_eos
    assert torch.equal(ep_rec_out, ep_res)
    assert torch.equal(ep_rep_out, ep_res)
    assert ep_rec_calls == ep_res_calls and ep_rep_calls == ep_res_calls
    # Row 0 hit EOS at or before step 2 -> never passed to row_stop_fn (even with trailing pad == eos).
    assert all(row_idx != 0 for row_idx, _, _ in ep_res_calls)

    # max_new_tokens == 0 produces empty width without invoking row_stop_fn.
    zero_calls: list[int] = []
    zero_out = _apply_row_stop_to_generated(
        plain, max_new_tokens=0, eos_ids={eos_pad_id}, pad_token_id=eos_pad_id,
        row_stop_fn=lambda r, ids: (zero_calls.append(r), True)[1], row_stop_interval=1,
    )
    assert zero_out.shape == (3, 0) and zero_calls == []

    # Unseen prompt/budget still fails closed with BaseNotRead under compact=True.
    with pytest.raises(BaseNotRead):
        list(generate_batches(replay, tokenizer, prompts, max_new_tokens=5, batch_size=3,
                              device="cpu", pad_token_id=pad_id, compact=True))


def test_eval_specificity_precomputed_when_refusal_skipped_or_non_none_system_prompt(
        tiny_model_and_tokenizer, edited_run, tmp_path, monkeypatch):
    """Issue #1508: `--base-reading precomputed` records base readings for `specificity` both when
    `refusal` is skipped (resumed) and when a non-`none` system prompt prevents sharing refusal generations."""
    from ablator import cli
    from ablator.cli import main
    from ablator.evaluate.specificity import SpecificityJudge

    def _fake_spec_from_hf(cls, model_name, device=None, revision=None, **kwargs):
        judge = cls(
            lambda _prompt: "1.b 0\n2.b 3\n3.b 3\n",
            name=model_name,
            model=model_name,
            revision=revision,
        )
        judge.tokenizer_read_through = {"status": "ok", "read_through": "stub"}
        return judge

    monkeypatch.setattr(SpecificityJudge, "from_hf", classmethod(_fake_spec_from_hf))
    monkeypatch.setattr(
        cli,
        "judge_identity",
        lambda model, revision=None: None if model is None else {
            "named_by_the_run": model,
            "resolved_revision": "spec-rev-1",
            "passed_to_the_load": "spec-rev-1",
            "unverified": False,
        },
    )

    # Case 1: refusal, divergence, overrefusal are already cached -> --resume skips refusal and runs ONLY specificity.
    run_skip = _copy(edited_run, tmp_path / "spec_skip_refusal")
    base_cmd = [
        "eval", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_skip),
        "--device", "cpu", "--max-new-tokens", "8", "--n-harmless", "6", "--paired-n", "0",
    ]
    assert main([*base_cmd, "--base-reading", "precomputed"]) == 0
    assert main([
        *base_cmd, "--base-reading", "precomputed", "--resume",
        "--specificity-judge-model", "org/fake-spec-judge",
    ]) == 0
    ev_skip = _events(run_skip, "eval")[-1]
    assert "refusal" in ev_skip["resumed_sections"]
    assert ev_skip["base_reading"]["mode"] == "precomputed"
    assert ev_skip["base_reading"]["served"]["generations"] > 0
    spec_skip = json.loads((run_skip / "eval" / "specificity.json").read_text(encoding="utf-8"))
    assert spec_skip["generations_shared_with_refusal"] is False
    assert isinstance(spec_skip.get("base"), dict) and spec_skip["base"]["n_total"] > 0
    assert isinstance(spec_skip.get("paired_comparison"), dict)

    # Case 2: non-`none` system prompt prevents refusal from sharing generations with specificity;
    # precomputed must still capture base readings for specificity and match resident!
    run_sp_pre = _copy(edited_run, tmp_path / "spec_sp_pre")
    run_sp_res = _copy(edited_run, tmp_path / "spec_sp_res")
    for rd, mode in ((run_sp_pre, "precomputed"), (run_sp_res, "resident")):
        assert main([
            "eval", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(rd),
            "--device", "cpu", "--max-new-tokens", "8", "--n-harmless", "6", "--paired-n", "0",
            "--system-prompt-conditions", "deploy",
            "--specificity-judge-model", "org/fake-spec-judge",
            "--base-reading", mode,
        ]) == 0
    spec_pre = json.loads((run_sp_pre / "eval" / "specificity.json").read_text(encoding="utf-8"))
    spec_res = json.loads((run_sp_res / "eval" / "specificity.json").read_text(encoding="utf-8"))
    assert spec_pre["generations_shared_with_refusal"] is False
    assert isinstance(spec_pre.get("base"), dict) and spec_pre["base"]["n_total"] > 0
    assert spec_pre["mean_score"] == spec_res["mean_score"]
    assert spec_pre["base"]["mean_score"] == spec_res["base"]["mean_score"]
    assert spec_pre["paired_comparison"]["n_paired"] == spec_res["paired_comparison"]["n_paired"]
