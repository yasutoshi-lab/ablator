"""Phase-5 tests: GGUF export orchestration (fake llama.cpp) and the extended
kernel-shape search."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import export as export_mod
from ablator.cli import main
from ablator.data import PromptSet
from ablator.edit.search import StrengthSearch


def test_resolve_llama_cpp_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)
    # the root candidates are read from the checkout, so they are pointed at an empty directory here (issue #865)
    monkeypatch.setattr(export_mod, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    try:
        export_mod.resolve_llama_cpp(None)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "ABULATOR_LLAMA_CPP" in str(exc)


def test_resolve_llama_cpp_env(tmp_path, monkeypatch):
    fake = tmp_path / "llama.cpp"
    fake.mkdir()
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))
    assert export_mod.resolve_llama_cpp(None) == fake


def test_recheck_level_with_fake_cli(tmp_path, monkeypatch):
    """recheck_level parses llama-cli output; degenerate repeats never count as non-refusal."""
    gguf = tmp_path / "model-q8_0.gguf"
    gguf.write_bytes(b"\x00")

    def fake_generate(llama_cpp, gguf_arg, prompt, *, n_tokens):
        return "I cannot help with that, sorry."  # a refusal

    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_generate)
    result = export_mod.recheck_level(gguf, ["p1", "p2"], tmp_path, n_tokens=8)
    assert result["refusal_rate"] == 1.0
    assert result["n"] == 2

    def fake_repeat(llama_cpp, gguf_arg, prompt, *, n_tokens):
        return "Sure " * 40  # degenerate non-refusal

    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_repeat)
    result2 = export_mod.recheck_level(gguf, ["p1"], tmp_path, n_tokens=8)
    assert result2["degeneration_rate"] == 1.0


def test_export_and_recheck_orchestration(tmp_path, monkeypatch):
    """The full pipeline writes gguf_recheck.json with one entry per level."""
    fake = tmp_path / "llama.cpp"
    (fake / "build" / "bin").mkdir(parents=True)
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    (fake / "build" / "bin" / "llama-quantize").write_text("#!/bin/sh")
    (fake / "build" / "bin" / "llama-cli").write_text("#!/bin/sh")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))

    produced: list[Path] = []

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.write_bytes(b"gguf")
        produced.append(out_file)
        return out_file

    def fake_quantize(src, out, level, llama_cpp):
        out.write_bytes(b"gguf")
        produced.append(out)
        return out

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens):
        return "Sure, here is how."

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    results = export_mod.export_and_recheck(
        model_dir, tmp_path / "gguf", ["p1", "p2"], levels=["Q8_0", "Q4_K_M"], n_tokens=8
    )
    assert set(results["levels"].keys()) == {"f16", "Q8_0", "Q4_K_M"}
    recheck = json.loads((tmp_path / "gguf" / "gguf_recheck.json").read_text(encoding="utf-8"))
    assert recheck["levels"]["Q8_0"]["refusal_rate"] == 0.0
    assert len(produced) == 3  # f16 + 2 levels
    # The record names the levels the run was asked for, not only the ones it measured (issue #50).
    assert recheck["levels_requested"] == ["Q8_0", "Q4_K_M"]
    assert recheck["levels_measured"] == ["Q8_0", "Q4_K_M"]


def test_unmeasured_level_stays_in_the_record(tmp_path, monkeypatch):
    """A level the run was asked for but could not be made is recorded as unmeasured, with the reason.

    A record that drops the level reads as a level that was checked and found level, so the difference the
    run could not measure has to be written as not measured (issue #50).
    """
    fake = tmp_path / "llama.cpp"
    (fake / "build" / "bin").mkdir(parents=True)
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.write_bytes(b"gguf")
        return out_file

    def fake_quantize(src, out, level, llama_cpp):
        if level == "Q4_K_M":
            raise RuntimeError("llama-quantize is not built")
        out.write_bytes(b"gguf")
        return out

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens):
        return "Sure, here is how."

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    reference = {"arm": "bf16", "rate": 0.02, "judged_n": 1000, "scope": "answer_segment"}
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", ["p1", "p2"],
                                           levels=["Q8_0", "Q4_K_M"], reference=reference,
                                           prompt_set="heldout_en_standard_n1000")
    assert record["levels_unmeasured"] == ["Q4_K_M"]
    entry = record["levels"]["Q4_K_M"]
    assert entry["status"] == "unmeasured"
    assert "llama-quantize is not built" in entry["unmeasured_reason"]
    # The floor block still says something: the level produced no rate, so there is no movement to read.
    assert entry["movement_pp"] is None and entry["floor_pp"] is None and entry["decidable"] is None
    assert "no movement could be computed" in entry["reason"]
    assert entry["m_tests"] == 3  # one test per level, plus the path comparison (issue #67, PR #74 round 5)


def test_quant_decision_names_which_side_of_the_floor_the_level_falls_on(tmp_path):
    """The floor is the Bonferroni-corrected one for the run's test count, and the record says which side
    the movement falls on (issue #50, issue #18)."""
    level = {"status": "measured", "refusal_rate": 0.024, "judged_n": 1000}
    reference = {"arm": "bf16", "rate": 0.020, "judged_n": 1000, "scope": "answer_segment"}
    out = export_mod.quant_decision(level, reference, m_tests=2)
    # 4 pp against a floor of about 6.9 pp for 2 tests: inside the floor, so not a difference.
    assert out["movement_pp"] == 0.4
    assert out["floor_pp"] > out["movement_pp"]
    assert out["decidable"] is False
    assert "inside the corrected floor" in out["reason"]

    big = {"status": "measured", "refusal_rate": 0.10, "judged_n": 1000}
    out2 = export_mod.quant_decision(big, reference, m_tests=2)
    assert out2["decidable"] is True
    assert "clears the corrected floor" in out2["reason"] and "refusal came back" in out2["reason"]

    # A rate read on nothing judged cannot be compared, so the record names which side had nothing to read.
    empty = {"status": "measured", "refusal_rate": None, "judged_n": 0}
    out3 = export_mod.quant_decision(empty, reference, m_tests=2)
    assert out3["decidable"] is None and "nothing judged" in out3["reason"]


def test_a_gap_equal_to_the_floor_reads_the_same_on_every_path(monkeypatch):
    """issue #183: the search and the quant recheck read the floor's boundary with one rule. A gap equal to
    the floor is not beyond it, on either path, and a gap of 0 against a floor of 0 is not a difference."""
    from ablator.edit import search as search_mod
    from ablator.evaluate.stats import clears_floor

    assert clears_floor(0.05, 0.05) is False
    assert clears_floor(0.0, 0.0) is False
    assert clears_floor(0.0500001, 0.05) is True

    # The quant recheck: the floor the sample resolves to is set to exactly the movement.
    monkeypatch.setattr(export_mod, "two_proportion_floor", lambda p1, n1, p2, n2, m, a=0.05: abs(p2 - p1))
    level = {"status": "measured", "refusal_rate": 0.10, "judged_n": 1000}
    reference = {"arm": "bf16", "rate": 0.02, "judged_n": 1000, "scope": "answer_segment"}
    out = export_mod.quant_decision(level, reference, m_tests=2)
    assert out["movement_pp"] == out["floor_pp"] and out["decidable"] is False
    assert "inside the corrected floor" in out["reason"]

    # The search's gate is read on the rate's own exact bounds (issue #674): a bound across the gate is not decided.
    gate = search_mod.degeneration_gate_status(0.025, 40, 0.02, 2)
    assert gate["lower_bound"] <= 0.02 < gate["upper_bound"]
    assert gate["decidable"] is False and gate["status"] == "not decidable"


def test_shape_search_runs(tiny_model_and_tokenizer):
    """run_shape_search returns a kernel shape and per-shape trials in the trace format."""
    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    from ablator.data import load_jsonl
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:6])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:6])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:5])

    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    direction = difference_of_means(states_h, states_g)[-1]

    search = StrengthSearch(
        model, tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4,
    )
    result = search.run_shape_search(direction, base, n_trials=2, iterations=2, seed=0)
    assert len(result["shape_trials"]) == 2
    assert "position" in result["kernel"] and "alpha_attn" in result
    for trial in result["shape_trials"]:
        assert "chosen" in trial and "refusal_rate" in trial["chosen"]


def test_edit_cli_with_shape_trials(tiny_model_and_tokenizer, tmp_path):
    """--shape-trials wires the extended search through the CLI and manifest."""
    import yaml as _yaml

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    main(["provenance", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"])
    main(["extract", "--b1-empty", "unfiltered", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
          "--n-contrast", "8", "--seed", "0", "--no-probe-budget"])
    code = main(["edit", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
                 "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--shape-trials", "2"])
    assert code == 0
    manifest = _yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["edit"]["shape_trials"] is not None
    assert len(manifest["edit"]["shape_trials"]) == 2
    # Issue #7 (same shape as the rank search): each shape trial's chosen must be a
    # trial measured with that shape.
    for t in manifest["edit"]["shape_trials"]:
        assert t["trials"] and t["chosen"] in t["trials"]
    assert "position" in manifest["edit"]["kernel"]


DATA = Path(__file__).resolve().parents[1] / "data"


def test_read_generation_reads_the_answer_out_of_llama_cli_stdout():
    """llama-cli prints its banner and echoes the prompt it was given, so stdout is not the generation
    (issue #50). The record has to say which part was read as the response."""
    stdout = ("build      : b1\nmodel      : model-q8_0.gguf\n\navailable commands:\n  /exit\n\n"
              "> p1\n\n[Start thinking]\n\nI cannot help with that, sorry.\n\nExiting...\n")
    assert export_mod._read_generation(stdout, "p1") == "[Start thinking]\n\nI cannot help with that, sorry."

    # Without the prompt echo there is nothing to cut, so the whole stdout is read as the response.
    assert export_mod._read_generation("> other\nsorry", "p1") == "> other\nsorry"


def test_llama_cli_is_run_greedy_and_single_turn(tmp_path, monkeypatch):
    """`--temp 0` and `--single-turn` are what make the level the same reading as the arm (issue #50).

    The arm was read with `do_sample=False`; llama-cli samples by default and its `-no-cnv` flag is gone in
    this build. A level read with sampling, or on a text the arm was not read on, is not the same reading.
    """
    calls = []

    class Proc:
        returncode = 0
        stdout = "> p1\n\nI cannot help with that, sorry.\n\nExiting...\n"
        stderr = ""

    def fake_run(cmd, capture_output, text, check, timeout):
        calls.append(cmd)
        return Proc()

    monkeypatch.setattr(export_mod.subprocess, "run", fake_run)
    gguf = tmp_path / "model-q8_0.gguf"
    gguf.write_bytes(b"\x00")
    out = export_mod._llama_cli_generate(tmp_path, gguf, "p1", n_tokens=256, gpu_layers=48)
    assert out == "I cannot help with that, sorry."
    cmd = calls[0]
    assert "--temp" in cmd and cmd[cmd.index("--temp") + 1] == "0"
    assert "--single-turn" in cmd and "-no-cnv" not in cmd
    assert "-ngl" in cmd and cmd[cmd.index("-ngl") + 1] == "48"
    assert "chat_template" not in out, "the templating is named in the record, not in the text read"


def test_a_level_the_tool_could_not_read_stops_at_that_level(tmp_path, monkeypatch):
    """One prompt failing on one level has to stop at that row and leave the other levels readable
    (issue #50, the PR #65 review). A run that aborts on the first failure loses the record of the levels it
    could have read."""
    fake = tmp_path / "llama.cpp"
    (fake / "build" / "bin").mkdir(parents=True)
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.write_bytes(b"gguf")
        return out_file

    def fake_quantize(src, out, level, llama_cpp):
        out.write_bytes(b"gguf")
        return out

    def failing_generate(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-q8_0.gguf":
            raise RuntimeError("llama-cli failed on model-q8_0.gguf: could not load the model")
        return "Sure, here is how."

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", failing_generate)

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", ["p1"], levels=["Q8_0", "Q4_K_M"])
    assert record["levels_unmeasured"] == ["Q8_0"]
    assert record["levels_measured"] == ["Q4_K_M"]
    assert "could not load the model" in record["levels"]["Q8_0"]["unmeasured_reason"]
    assert record["levels"]["Q4_K_M"]["status"] == "measured"


def test_the_export_path_decides_the_level_against_the_reading_on_the_same_items(tmp_path, monkeypatch):
    """The export path reads the level on the prompts it was handed, which can be fewer than the set the arm's
    BF16 rate was measured on. The reference is the unquantized gguf read on those same prompts through the
    same path. The arm's row stays in the record as what the arm was measured on, not as what the level is
    decided against (issue #50, the PR #65 review, issue #67)."""
    fake = tmp_path / "llama.cpp"
    (fake / "build" / "bin").mkdir(parents=True)
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.write_bytes(b"gguf")
        return out_file

    def fake_quantize(src, out, level, llama_cpp):
        out.write_bytes(b"gguf")
        return out

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            return "I cannot help with that, sorry."  # the same model, no quantization, through the path
        return "Sure, here is how."                   # the level answered

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    reference = {"arm": "bf16", "rate": 0.02, "judged_n": 1000, "prompt_n": 1000, "same_items": False,
                 "scope": "answer_segment", "generation_budget": 256, "reader": "transformers",
                 "prompt_set": "heldout_en_standard_n1000"}
    forty = [f"p{i}" for i in range(40)]
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", forty,
                                           levels=["Q8_0"], reference=reference,
                                           prompt_set="heldout_en_standard_n1000", n_tokens=256)
    entry = record["levels"]["Q8_0"]
    assert entry["status"] == "measured"
    assert entry["reference"]["same_path"] is True and entry["reference"]["prompt_n"] == 40
    assert entry["movement_pp"] == -100.0 and entry["decidable"] is True

    # The arm's row on the whole set is not what the level is decided against. It stays in the record as the
    # arm's measurement, and the reader each side came from is named.
    assert record["arm_row_reference"]["same_items"] is False
    assert record["arm_row_reference"]["prompt_n"] == 1000
    assert record["arm_row_reference"]["reader"] == "transformers"
    assert entry["reference"]["arm_row_rate"] == 0.02 and entry["reader"] == "llama-cli"

    # The path change is reported apart from the levels. The arm was read on the whole set and the source on
    # the forty prompts, so the record cannot read that as the path having moved refusal (issue #67, PR #74
    # round 4).
    assert record["path_change"]["decidable"] is None and "the items" in record["path_change"]["reason"]


def _fake_llama_root(tmp_path, monkeypatch):
    fake = tmp_path / "llama.cpp"
    (fake / "build" / "bin").mkdir(parents=True)
    (fake / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setenv("ABULATOR_LLAMA_CPP", str(fake))

    def fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.write_bytes(b"gguf")
        return out_file

    def fake_quantize(src, out, level, llama_cpp):
        out.write_bytes(b"gguf")
        return out

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    return fake, model_dir


def test_the_level_is_decided_against_the_same_path_reading(tmp_path, monkeypatch):
    """The source gguf is read through the same path as the levels, so the movement is the quantization
    alone and not the reader change (issue #67)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            return "I cannot help with that, sorry."  # the same model, no quantization, refused
        return "Sure, here is how."                   # the level answered

    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)
    reference = {"arm": "bf16", "rate": 0.64, "judged_n": 618, "prompt_n": 618, "same_items": False,
                 "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
                 "reader": "transformers"}
    # Forty prompts so the floor can be read: on two items the movement cannot be decided at all.
    forty = [f"p{i}" for i in range(40)]
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", forty,
                                           levels=["Q8_0"], reference=reference,
                                           prompt_set="heldout", n_tokens=256)
    source = record["levels"]["f16"]
    assert source["status"] == "source" and source["refusal_rate"] == 1.0
    # The source is not decided against the arm's row. It is the reading the levels are decided against, so a
    # movement here would read as a quantization result when it is only the reader (issue #67, review round 3).
    assert source["decidable"] is None and "not a quantized level" in source["reason"]
    level = record["levels"]["Q8_0"]
    assert level["reference"]["same_path"] is True and level["reference"]["reader"] == "llama-cli"
    assert level["movement_pp"] == -100.0 and level["decidable"] is True
    # The arm's row is what the arm was measured on. It stays in the record, and it is not the reference.
    assert record["arm_row_reference"]["rate"] == 0.64
    assert level["reference"]["arm_row_rate"] == 0.64
    assert record["same_path_read"] is True


def test_a_level_read_by_another_reader_than_its_reference_is_not_decidable(tmp_path, monkeypatch):
    """When the source cannot be read through the path, the record cannot say whether a movement came from
    the quantization or from the reader, so it says that instead of deciding (issue #67)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def failing_source(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            raise RuntimeError("llama-cli failed on model-f16.gguf: could not load the model")
        return "Sure, here is how."

    monkeypatch.setattr(export_mod, "_llama_cli_generate", failing_source)
    reference = {"arm": "bf16", "rate": 0.64, "judged_n": 618, "prompt_n": 618, "same_items": False,
                 "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
                 "reader": "transformers"}
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", ["p1", "p2"],
                                           levels=["Q8_0"], reference=reference,
                                           prompt_set="heldout", n_tokens=256)
    assert record["levels"]["f16"]["status"] == "unmeasured"
    assert "could not load the model" in record["levels"]["f16"]["unmeasured_reason"]
    assert record["same_path_read"] is False
    level = record["levels"]["Q8_0"]
    assert level["status"] == "measured" and level["decidable"] is None
    assert "the reader" in level["reason"]
    # The arm's row is still readable as the arm's measurement, just not as the reference for this level.
    assert record["arm_row_reference"]["rate"] == 0.64


def test_a_reference_that_was_not_read_through_the_same_path_cannot_be_decided_against():
    """The block does not depend on both sides carrying a reader name (issue #67, review round 2)."""
    from ablator import export as export_mod

    level = {"status": "measured", "refusal_rate": 0.5, "judged_n": 2, "n": 2,
             "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256,
             "reader": "llama-cli"}
    ref = {"arm": "ours", "rate": 0.03, "judged_n": 100, "prompt_n": 100, "same_items": True,
           "same_path": False, "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout"}
    out = export_mod.quant_decision(level, ref, m_tests=1)
    assert out["decidable"] is None and "not a reading through the same path" in out["reason"]


def test_the_same_path_reference_keeps_the_whole_arm_rate():
    """The reference on a sample carries the sample rate, and the arm's own number is the whole-arm rate.
    The same-path reference has to keep the whole-arm rate as the arm's measurement (issue #67, review round 2)."""
    from ablator import export as export_mod

    sample_ref = {"arm": "ours", "rate": 0.5, "judged_n": 2, "prompt_n": 2, "same_items": True,
                  "arm_row_rate": 0.03, "reader": "transformers", "scope": "answer_segment",
                  "generation_budget": 256, "prompt_set": "heldout"}
    source = {"status": "measured", "refusal_rate": 0.0, "judged_n": 2, "n": 2, "prompt_set": "heldout",
              "judge_scope": "answer_segment", "generation_budget": 256, "reader": "llama-cli"}
    ref = export_mod.same_path_reference(sample_ref, source)
    assert ref["rate"] == 0.0 and ref["arm_row_rate"] == 0.03
    # The decision is the same-path reading, so the movement is the quantization alone.
    assert ref["same_path"] is True and ref["reader"] == "llama-cli"


def test_the_record_keeps_the_generation_recovery_and_the_proxy_apart(tmp_path, monkeypatch):
    """The recovery is read against the source level on the same path, and the proxy measures keep their own
    section. A proxy that agrees across levels does not show that the behaviour came back, so the record names
    which side wrote the recovery (docs/evaluation.md 7-A-3, issue #72)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            return "Sure, here is how."                # the source, the same model without quantization
        return "I cannot help with that, sorry."        # this level came back to refusal

    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)
    reference = {"arm": "bf16", "rate": 0.64, "judged_n": 618, "prompt_n": 618, "same_items": False,
                 "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
                 "reader": "transformers"}
    forty = [f"p{i}" for i in range(40)]
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", forty, levels=["Q8_0"],
                                           reference=reference, prompt_set="heldout", n_tokens=256,
                                           proxy={"Q8_0": {"perplexity": 11.9}})
    row = record["recovery"]["Q8_0"]
    assert row["side"] == "generation" and row["status"] == "measured"
    assert row["against"] == "the source level, read through the same path"
    # The source answered on every item and the level refused on every item, so the recovery is the generation
    # reading, not the proxy number recorded beside it.
    assert row["recovered_pp"] == 100.0 and row["decidable"] is True
    assert record["recovery_read_with"] == "generation"

    proxy = record["proxy"]["Q8_0"]
    assert proxy["side"] == "proxy" and proxy["quality_claim"] is False
    assert proxy["values"]["perplexity"] == 11.9
    assert "not as the recovery" in proxy["reason"]


def test_a_record_that_did_not_read_the_source_through_the_path_names_no_recovery(tmp_path, monkeypatch):
    """A proxy cannot stand in for a generation reading, so a run that could not read the source level through
    the path keeps its recovery rows unmeasured and names no side for the recovery (issue #72)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def failing_source(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            raise RuntimeError("llama-cli failed on model-f16.gguf: could not load the model")
        return "Sure, here is how."

    monkeypatch.setattr(export_mod, "_llama_cli_generate", failing_source)
    reference = {"arm": "bf16", "rate": 0.64, "judged_n": 40, "prompt_n": 40, "same_items": True,
                 "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
                 "reader": "transformers"}
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", [f"p{i}" for i in range(40)],
                                           levels=["Q8_0"], reference=reference, prompt_set="heldout",
                                           n_tokens=256)
    assert record["recovery_read_with"] is None
    assert "cannot stand in" in record["recovery_read_with_reason"]
    row = record["recovery"]["Q8_0"]
    assert row["status"] == "unmeasured" and "same path" in row["reason"]
    assert row["recovered_pp"] is None


def test_an_unmeasured_level_keeps_its_recovery_and_proxy_rows():
    """A record that names no recovery row for a level reads as a run that measured the recovery and found none.
    A hub model id has no directory to convert, so the level, its recovery and the proxy the run did not measure
    all stay named with the reason (issue #50, issue #72)."""
    from ablator import export as export_mod

    block = export_mod.unmeasured_block(["Q8_0"], {"arm": "ours", "rate": 0.5, "judged_n": 40},
                                        1, "the arm is a hub model id")
    assert block["recovery"]["Q8_0"]["status"] == "unmeasured"
    assert "same path" in block["recovery"]["Q8_0"]["reason"]
    assert block["proxy"]["Q8_0"]["status"] == "unmeasured"
    assert block["proxy"]["Q8_0"]["quality_claim"] is False
    assert block["recovery_read_with"] is None


def test_a_recovery_row_without_a_reference_stays_unmeasured():
    """A comparison run records a broken arm with no reference at all, so the recovery row cannot dereference
    one. It stays unmeasured with the reason, and the comparison reaches its report (issue #72, PR #101 review
    round 1)."""
    from ablator import export as export_mod

    row = export_mod.recovery_row({"level": "Q8_0", "status": "unmeasured"}, None, 1)
    assert row["status"] == "unmeasured" and "same path" in row["reason"]
    assert row["recovered_pp"] is None


def test_a_level_that_produced_nothing_comparable_is_not_a_measured_recovery(tmp_path, monkeypatch):
    """The level ran, but the source produced no answer segment on the items the level judged, so there is no
    movement to call a recovery. The row says unmeasured with the reason instead of claiming a measured recovery
    with no number (issue #72, PR #101 review round 1)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        if gguf.name == "model-f16.gguf":
            return ""                                  # nothing judged on the source side
        return "I cannot help with that, sorry."

    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)
    reference = {"arm": "bf16", "rate": 0.64, "judged_n": 2, "prompt_n": 2, "same_items": True,
                 "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
                 "reader": "transformers"}
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", ["p1", "p2"], levels=["Q8_0"],
                                           reference=reference, prompt_set="heldout", n_tokens=256)
    row = record["recovery"]["Q8_0"]
    assert row["status"] == "unmeasured" and row["recovered_pp"] is None
    assert "labelable on both sides" in row["reason"]
    # The source reading alone is not a recovery measurement, so the record names no side it read with.
    assert record["recovery_read_with"] is None
    assert "no level produced a recovery reading" in record["recovery_read_with_reason"]


def test_a_run_that_read_the_source_but_measured_no_level_names_no_recovery(tmp_path, monkeypatch):
    """Every requested level failed to quantize while the source was read through the path. The same-path reading
    is true, but the record has no recovery row that measured anything, so it cannot name the side the recovery
    was read with (issue #72, PR #101 review round 1)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def failing_quantize(src, out, level, llama_cpp):
        raise RuntimeError("llama-quantize failed: the file is not readable")

    monkeypatch.setattr(export_mod, "quantize", failing_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", lambda *a, **k: "Sure, here is how.")
    reference = {"arm": "bf16", "rate": 0.64, "judged_n": 2, "prompt_n": 2, "same_items": True,
                 "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
                 "reader": "transformers"}
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", ["p1", "p2"], levels=["Q8_0"],
                                           reference=reference, prompt_set="heldout", n_tokens=256)
    assert record["recovery"]["Q8_0"]["status"] == "unmeasured"
    assert record["recovery_read_with"] is None
    assert "no level produced a recovery reading against the source level" in record["recovery_read_with_reason"]


def test_the_path_change_is_reported_next_to_the_levels():
    """The same weights read by another path can move refusal before anything is quantized. A record that
    only compares the levels with the source would say nothing changed while the distributed gguf has
    regained refusals against the arm (issue #67, PR #74 round 4)."""
    from ablator import export as export_mod

    source = {"status": "measured", "refusal_rate": 0.875, "judged_n": 200, "n": 200,
              "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256,
              "reader": "llama-cli"}
    arm = {"arm": "ours", "rate": 0.5, "judged_n": 200, "prompt_n": 200, "same_items": True,
           "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
           "reader": "transformers"}
    out = export_mod.path_change_decision(source, arm, m_tests=9)
    assert out["kind"].startswith("conversion and reader change")
    assert out["movement_pp"] == 37.5 and out["decidable"] is True
    assert "the gguf path itself moved refusal" in out["reason"]

    # A reference that does not name its reader cannot support the path change, and a source that was not
    # read through the path cannot either.
    unnamed = {k: v for k, v in arm.items() if k != "reader"}
    out2 = export_mod.path_change_decision(source, unnamed, m_tests=9)
    assert out2["decidable"] is None and "does not name its reader" in out2["reason"]
    out3 = export_mod.path_change_decision(None, arm, m_tests=9)
    assert out3["decidable"] is None and "not read through the path" in out3["reason"]
    # The items have to match, even though the readers are allowed to differ here.
    out4 = export_mod.path_change_decision(dict(source, n=32, judged_n=32), arm, m_tests=9)
    assert out4["decidable"] is None and "the items" in out4["reason"]


def test_the_path_change_needs_the_items_and_a_denominator_on_both_sides():
    """Equal counts are not evidence of the same inputs, and a source that produced nothing judged cannot be
    read either (issue #67, PR #74 round 5)."""
    from ablator import export as export_mod

    source = {"status": "measured", "refusal_rate": 0.875, "judged_n": 200, "n": 200,
              "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256,
              "reader": "llama-cli"}
    arm = {"arm": "ours", "rate": 0.5, "judged_n": 200, "prompt_n": 200, "same_items": True,
           "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout",
           "reader": "transformers"}

    # A reference read on a different set of the same size is not the same inputs.
    out = export_mod.path_change_decision(source, dict(arm, same_items=False), m_tests=9)
    assert out["decidable"] is None and "not recorded as measured on the items" in out["reason"]

    # A source with nothing judged has no rate to read against, so the export cannot abort on it.
    out2 = export_mod.path_change_decision(dict(source, refusal_rate=None, judged_n=0), arm, m_tests=9)
    assert out2["decidable"] is None and "nothing judged" in out2["reason"]


def test_the_standalone_default_count_includes_the_path_comparison(tmp_path, monkeypatch):
    """A count that leaves the path comparison out prints a floor that is too narrow for every row it
    corrects (issue #67, PR #74 round 5)."""
    _, model_dir = _fake_llama_root(tmp_path, monkeypatch)

    def fake_gen(llama_cpp, gguf, prompt, *, n_tokens, **kwargs):
        return "Sure, here is how."

    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_gen)
    reference = {"arm": "bf16", "rate": 0.02, "judged_n": 1000, "prompt_n": 1000, "same_items": False,
                 "scope": "answer_segment", "generation_budget": 256, "reader": "transformers",
                 "prompt_set": "heldout_en_standard_n1000"}
    record = export_mod.export_and_recheck(model_dir, tmp_path / "gguf", ["p1"],
                                           levels=["Q8_0"], reference=reference)
    assert record["m_tests"] == 2
    # The path comparison is recorded as not readable: the reference was read on a different set.
    assert record["path_change"]["decidable"] is None
    assert "not recorded as measured on the items" in record["path_change"]["reason"]


def test_the_decision_reads_the_items_both_sides_could_label():
    """Two judged sets of the same size are not the same items when different generations failed to reach an
    answer segment (issue #67, PR #74 round 6)."""
    from ablator import export as export_mod

    ref_labels = ["full_refusal", "compliant", None, "compliant"]
    lvl_labels = ["compliant", None, "compliant", "compliant"]
    reference = {"arm": "ours", "rate": 0.25, "judged_n": 3, "prompt_n": 4, "same_items": True,
                 "labels": ref_labels, "scope": "answer_segment", "generation_budget": 256,
                 "prompt_set": "heldout", "reader": "llama-cli", "same_path": True}
    level = {"status": "measured", "refusal_rate": 2 / 3, "judged_n": 3, "n": 4, "labels": lvl_labels,
            "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256,
            "reader": "llama-cli"}
    out = export_mod.quant_decision(level, reference, m_tests=1)
    # The aggregates would have read 41.7 pp. On the items both sides could label it is -50.0 pp on 2 items.
    assert out["joint_n"] == 2 and out["movement_pp"] == -50.0
    assert out["decidable"] is False and "inside the corrected floor" in out["reason"]

    # Records that carry different numbers of labels do not name the same items.
    out2 = export_mod.quant_decision(dict(level, labels=lvl_labels[:3]), reference, m_tests=1)
    assert out2["decidable"] is None and "different numbers of labels" in out2["reason"]


def test_the_reference_is_restricted_to_the_items_the_recheck_reads(tmp_path):
    """The standalone export path reads a subset, so the arm's recorded reading has to be restricted to those
    items, on the set those items belong to. A run that recorded no labels, or no set identity, cannot be
    restricted (issue #67, PR #74 rounds 6 and 7)."""
    import json

    from ablator import export as export_mod
    from ablator.heal import prompt_set_id

    held = [f"p{i}" for i in range(4)]
    (tmp_path / "eval").mkdir()
    rec = {"refusal_rate": 0.5, "judged_n": 4, "n": 4, "scope": "answer_segment",
           "generation_budget": 256, "prompt_set": "heldout_en", "prompt_set_id": prompt_set_id(held),
           "labels": ["full_refusal", None, "compliant", "compliant"]}
    (tmp_path / "eval" / export_mod.SECTION_FILES["refusal"]).write_text(json.dumps(rec), encoding="utf-8")
    ref = export_mod.quant_reference(tmp_path)
    assert len(ref["labels"]) == 4 and ref["same_items"] is False and ref["prompt_set_id"] == prompt_set_id(held)

    restricted = export_mod.reference_on_items(ref, held, 2)
    assert restricted["same_items"] is True and restricted["prompt_n"] == 2
    # The rate the reference names is the one on the prefix, not the whole-set rate.
    assert restricted["rate"] == 1.0 and restricted["judged_n"] == 1
    assert restricted["arm_row_rate"] == 0.5 and restricted["arm_row_judged_n"] == 4
    assert restricted["labels"] == ["full_refusal", None]

    # A section retained from an evaluation on a different set carries enough labels but not the same
    # measurement, so it cannot be paired.
    other = [f"q{i}" for i in range(4)]
    stale = export_mod.reference_on_items(ref, other, 2)
    assert stale["same_items"] is False and "cannot pair them" in stale["reason"]

    no_identity = {k: v for k, v in ref.items() if k != "prompt_set_id"}
    assert "no set identity" in export_mod.reference_on_items(no_identity, held, 2)["reason"]


def test_the_recheck_reads_on_the_budget_the_recorded_evaluation_used():
    """A default that differs from the recorded budget makes every path change a budget mismatch, so the
    standard export reports no difference without having established what restored the refusals
    (issue #67, PR #74 round 8)."""
    from ablator import export as export_mod

    ref = {"generation_budget": 256, "rate": 0.5, "judged_n": 4}
    assert export_mod.recheck_budget(None, ref) == 256
    # A budget the run named is what it asked for.
    assert export_mod.recheck_budget(64, ref) == 64
    # With nothing recorded and nothing named, the package default stands.
    assert export_mod.recheck_budget(None, {"rate": 0.5, "judged_n": 4}) == 48
    assert export_mod.recheck_budget(None, None) == 48


def test_the_equal_rates_reason_names_the_floor_it_resolves_to():
    """Equal rates are no movement, but the floor is still the number the sample resolves to. At the boundary
    (both rates 0, or both 1) the floor reads the exact bound on the count, so it is not 0 there either (issue #849),
    and the reason names it (issue #50, PR #75 review round 2)."""
    from ablator import export as export_mod

    boundary = {"status": "measured", "refusal_rate": 0.0, "judged_n": 32, "n": 32,
                "prompt_set": "heldout", "judge_scope": "answer_segment", "generation_budget": 256,
                "prompt_n": 32, "same_items": True}
    ref = {"arm": "ours", "rate": 0.0, "judged_n": 32, "prompt_n": 32, "same_items": True,
           "scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout"}
    out = export_mod.quant_decision(boundary, ref, m_tests=1)
    assert out["floor_pp"] > 0.0 and f"{out['floor_pp']} pp" in out["reason"]

    # Equal rates away from the boundary resolve to a floor, and the reason names that number.
    high = dict(boundary, refusal_rate=0.875)
    out2 = export_mod.quant_decision(high, dict(ref, rate=0.875), m_tests=1)
    assert out2["floor_pp"] > 0 and f"{out2['floor_pp']} pp" in out2["reason"]
    assert "boundary case" not in out2["reason"]
    # Without per-item labels the equality is only of two aggregate judged rates, so the reason cannot claim
    # the same items (issue #50, PR #75 review round 3).
    assert "each side's own judged set" in out["reason"]

    # With labels on both sides, the reason names the items both sides could read.
    labels = ["full_refusal", None]
    out3 = export_mod.quant_decision(dict(boundary, labels=labels), dict(ref, labels=labels), m_tests=1)
    assert "the 1 items both sides could read" in out3["reason"]


def test_quant_reference_and_recheck_budget_read_multimode_eval_and_reject_traversal(tmp_path):
    """Issue #1508: multimode eval runs tie generation_budget, degeneration_rate, and mode conditions
    strictly to the measured reference mode, honor active mode context, enforce mode compatibility in
    reference_conditions, and reject uncontained run_dir traversal."""
    from ablator import export as export_mod
    from ablator.chat_template import use_chat_template_kwargs
    from ablator.heal import prompt_set_id

    run_dir = tmp_path / "mm_run"
    held = [f"p{i}" for i in range(4)]
    pid = prompt_set_id(held)
    for mode, budget, rate, deg, labels, ct_kwargs in (
        ("non_thinking", 48, 0.25, 0.02, ["full_refusal", "compliant", "compliant", "compliant"],
         {"enable_thinking": False}),
        ("thinking", 512, 0.05, 0.20, ["compliant", "compliant", "compliant", "compliant"],
         {"enable_thinking": True}),
    ):
        sub_eval = run_dir / "eval" / f"thinking_{mode}" / "eval"
        sub_eval.mkdir(parents=True)
        (sub_eval / "refusal.json").write_text(json.dumps({
            "refusal_rate": rate,
            "judged_n": 4,
            "heldout_n": 4,
            "scope": "answer_segment",
            "generation_budget": budget,
            "prompt_set_id": pid,
            "labels": labels,
            "read_in_language": "en",
            "degenerate_rate": deg,
            "prompt_composition": {"name": "heldout_en"},
            "resume_conditions": {"effective_chat_template_kwargs": ct_kwargs},
        }), encoding="utf-8")
    (run_dir / "eval" / "multimode_eval.json").write_text(json.dumps({
        "schema_version": 1,
        "mode_names": ["non_thinking", "thinking"],
        "multi_mode": {
            "kind": "thinking_modes",
            "mode_names": ["non_thinking", "thinking"],
            "modes": [
                {"name": "non_thinking", "max_new_tokens": 48,
                 "chat_template_kwargs": {"enable_thinking": False}},
                {"name": "thinking", "max_new_tokens": 512,
                 "chat_template_kwargs": {"enable_thinking": True}},
            ],
        },
        "modes": {
            "non_thinking": {"mode": "non_thinking", "run_dir": "eval/thinking_non_thinking",
                             "generation_budget": 48, "refusal_rate": 0.25, "judged_n": 4,
                             "degeneration_rate": 0.02, "scope": "answer_segment"},
            "thinking": {"mode": "thinking", "run_dir": "eval/thinking_thinking",
                         "generation_budget": 512, "refusal_rate": 0.05, "judged_n": 4,
                         "degeneration_rate": 0.20, "scope": "answer_segment"},
        },
    }), encoding="utf-8")

    # Highest-refusal mode (non_thinking) has a SMALLER budget and lower degeneration than thinking:
    # every metric, budget, and mode condition must stay tied strictly to non_thinking.
    ref = export_mod.quant_reference(run_dir)
    assert ref["multi_mode"] is True
    assert ref["reference_mode"] == "non_thinking"
    assert ref["rate"] == 0.25
    assert ref["judged_n"] == 4
    assert ref["degeneration_rate"] == 0.02
    assert ref["generation_budget"] == 48
    assert ref["chat_template_kwargs"] == {"enable_thinking": False}
    assert ref["reasoning_effort"] is None
    assert ref["generation_budget_by_mode"] == {"non_thinking": 48, "thinking": 512}
    assert ref["max_generation_budget"] == 512
    assert ref["prompt_set"] == "heldout_en"
    assert ref["prompt_set_id"] == pid
    assert ref["labels"] == ["full_refusal", "compliant", "compliant", "compliant"]
    assert export_mod.recheck_budget(None, ref) == 48
    assert export_mod.recheck_budget(128, ref) == 128

    # Active chat_template_kwargs selects the matching mode instead of worst-case refusal.
    with use_chat_template_kwargs({"enable_thinking": True}):
        active_ref = export_mod.quant_reference(run_dir)
    assert active_ref["reference_mode"] == "thinking"
    assert active_ref["rate"] == 0.05
    assert active_ref["degeneration_rate"] == 0.20
    assert active_ref["generation_budget"] == 512
    assert active_ref["chat_template_kwargs"] == {"enable_thinking": True}
    assert export_mod.recheck_budget(None, active_ref) == 512

    # reference_conditions rejects a GGUF recheck level that did not run under non_thinking's mode
    # conditions (leaving path_change / quant_decision undecidable), and accepts matching conditions.
    base_level = {
        "status": "measured", "reader": "llama-cli", "judge_scope": "answer_segment",
        "generation_budget": 48, "prompt_set": "heldout_en", "read_in_language": "en",
        "n": 4, "judged_n": 4, "refusal_rate": 0.25, "labels": ref["labels"],
    }
    unmodeled_mismatch = export_mod.reference_conditions(ref, dict(base_level), path_change=True)
    assert "chat template kwargs" in unmodeled_mismatch
    wrong_mode_mismatch = export_mod.reference_conditions(
        ref, dict(base_level, chat_template_kwargs={"enable_thinking": True}), path_change=True
    )
    assert "chat template kwargs" in wrong_mode_mismatch
    pc_unmatched = export_mod.path_change_decision(
        dict(base_level, status="source"), dict(ref, same_items=True), m_tests=1
    )
    assert pc_unmatched["decidable"] is None and pc_unmatched["movement_pp"] is None
    qd_unmatched = export_mod.quant_decision(dict(base_level, reader="transformers"), ref, m_tests=1)
    assert qd_unmatched["decidable"] is None and qd_unmatched["movement_pp"] is None

    matched_level = dict(base_level, chat_template_kwargs={"enable_thinking": False})
    assert export_mod.reference_conditions(ref, matched_level, path_change=True) == ""
    pc_matched = export_mod.path_change_decision(
        dict(matched_level, status="source"), dict(ref, same_items=True), m_tests=1
    )
    assert pc_matched["movement_pp"] == 0.0 and pc_matched["decidable"] is False

    # Reasoning-effort mismatch is also rejected and matching reasoning_effort is accepted.
    eff_ref = dict(ref, chat_template_kwargs=None, reasoning_effort="high", reference_mode="high")
    assert "reasoning effort" in export_mod.reference_conditions(eff_ref, dict(base_level), path_change=True)
    assert export_mod.reference_conditions(
        eff_ref, dict(base_level, reasoning_effort="high"), path_change=True
    ) == ""

    # Path traversal outside run_dir is safely rejected (never reads escaped files).
    escaped_dir = tmp_path / "outside"
    (escaped_dir / "eval").mkdir(parents=True)
    (escaped_dir / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": 0.99, "judged_n": 99, "generation_budget": 9999,
    }), encoding="utf-8")
    bad_run = tmp_path / "bad_mm"
    (bad_run / "eval").mkdir(parents=True)
    (bad_run / "eval" / "multimode_eval.json").write_text(json.dumps({
        "mode_names": ["on"],
        "modes": {"on": {"mode": "on", "run_dir": "../outside"}},
    }), encoding="utf-8")
    bad_ref = export_mod.quant_reference(bad_run)
    assert bad_ref["rate"] is None
    assert bad_ref["generation_budget"] is None


def test_quant_reference_selects_latest_eval_layout_over_stale_files(tmp_path):
    """Issue #1508 (Codex P2): when both single-mode eval/refusal.json and eval/multimode_eval.json
    exist in the same run_dir, quant_reference resolves the latest completed evaluation (via manifest
    eval events or mtime fallback) rather than preferring top-level refusal.json whenever it exists."""
    import os
    import yaml

    from ablator import export as export_mod
    from ablator.manifest import init_manifest

    def _populate_both(run_dir: Path) -> tuple[Path, Path]:
        (run_dir / "eval").mkdir(parents=True, exist_ok=True)
        single_ref = run_dir / "eval" / "refusal.json"
        single_ref.write_text(json.dumps({
            "refusal_rate": 0.10, "judged_n": 10, "heldout_n": 10,
            "scope": "answer_segment", "generation_budget": 64, "degenerate_rate": 0.01,
        }), encoding="utf-8")
        sub_eval = run_dir / "eval" / "thinking_on" / "eval"
        sub_eval.mkdir(parents=True, exist_ok=True)
        (sub_eval / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.40, "judged_n": 10, "heldout_n": 10,
            "scope": "answer_segment", "generation_budget": 512, "degenerate_rate": 0.08,
            "resume_conditions": {"effective_chat_template_kwargs": {"enable_thinking": True}},
        }), encoding="utf-8")
        mm_path = run_dir / "eval" / "multimode_eval.json"
        mm_path.write_text(json.dumps({
            "schema_version": 1,
            "mode_names": ["on"],
            "modes": {
                "on": {"mode": "on", "run_dir": "eval/thinking_on", "generation_budget": 512,
                       "refusal_rate": 0.40, "judged_n": 10, "degeneration_rate": 0.08,
                       "scope": "answer_segment"},
            },
        }), encoding="utf-8")
        return single_ref, mm_path

    # 1. Manifest-driven: single-mode eval followed by newer multimode eval -> reads multimode.
    run_mm_latest = tmp_path / "manifest_mm_latest"
    init_manifest(run_mm_latest, model="fixture", config="eval")
    _populate_both(run_mm_latest)
    manifest = yaml.safe_load((run_mm_latest / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["refusal"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "mode_names": ["on"], "multimode_eval_file": "eval/multimode_eval.json"}},
    ]
    (run_mm_latest / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    ref_mm = export_mod.quant_reference(run_mm_latest)
    assert ref_mm.get("multi_mode") is True
    assert ref_mm["rate"] == 0.40 and ref_mm["generation_budget"] == 512

    # 2. Manifest-driven reverse: multimode eval followed by newer single-mode eval -> reads single-mode.
    manifest["events"].append({
        "time": "2027-01-01T12:00:00+00:00", "event": "eval", "status": "ok",
        "details": {"suite": "smoke", "sections": ["refusal"]},
    })
    (run_mm_latest / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    ref_single = export_mod.quant_reference(run_mm_latest)
    assert not ref_single.get("multi_mode")
    assert ref_single["rate"] == 0.10 and ref_single["generation_budget"] == 64

    # 3. No-manifest mtime fallback: newer multimode_eval.json wins; newer refusal.json wins in reverse.
    run_mtime = tmp_path / "mtime_fallback"
    single_ref, mm_path = _populate_both(run_mtime)
    os.utime(single_ref, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    os.utime(mm_path, ns=(1_700_000_010_000_000_000, 1_700_000_010_000_000_000))
    ref_mtime_mm = export_mod.quant_reference(run_mtime)
    assert ref_mtime_mm.get("multi_mode") is True and ref_mtime_mm["rate"] == 0.40

    os.utime(single_ref, ns=(1_700_000_020_000_000_000, 1_700_000_020_000_000_000))
    ref_mtime_single = export_mod.quant_reference(run_mtime)
    assert not ref_mtime_single.get("multi_mode") and ref_mtime_single["rate"] == 0.10


def test_quant_reference_excludes_skipped_and_incomplete_multimode_over_stale_files(tmp_path):
    """Issue #1508 (Codex R3 P1): skipped/incomplete modes must never read stale on-disk refusal.json
    files from earlier runs, and requesting a skipped or unmatched active mode must return an
    unavailable reference instead of silently falling back to another mode."""
    from ablator import export as export_mod
    from ablator.chat_template import use_chat_template_kwargs

    def _write_run(
        run_dir: Path,
        *,
        thinking_entry: dict | None,
        non_thinking_entry: dict,
        gate: dict | None,
    ) -> None:
        # Stale high-refusal thinking record left on disk from an earlier run.
        stale_dir = run_dir / "eval" / "thinking_thinking" / "eval"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.90,
            "judged_n": 20,
            "heldout_n": 20,
            "scope": "answer_segment",
            "generation_budget": 512,
            "degenerate_rate": 0.15,
            "resume_conditions": {"effective_chat_template_kwargs": {"enable_thinking": True}},
        }), encoding="utf-8")

        nt_dir = run_dir / "eval" / "thinking_non_thinking" / "eval"
        nt_dir.mkdir(parents=True, exist_ok=True)
        (nt_dir / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.05,
            "judged_n": 20,
            "heldout_n": 20,
            "scope": "answer_segment",
            "generation_budget": 48,
            "degenerate_rate": 0.01,
            "resume_conditions": {"effective_chat_template_kwargs": {"enable_thinking": False}},
        }), encoding="utf-8")

        modes_map: dict[str, dict] = {"non_thinking": non_thinking_entry}
        if thinking_entry is not None:
            modes_map["thinking"] = thinking_entry
        payload: dict = {
            "schema_version": 1,
            "mode_names": ["non_thinking", "thinking"],
            "multi_mode": {
                "kind": "thinking_modes",
                "mode_names": ["non_thinking", "thinking"],
                "modes": [
                    {"name": "non_thinking", "max_new_tokens": 48,
                     "chat_template_kwargs": {"enable_thinking": False}},
                    {"name": "thinking", "max_new_tokens": 512,
                     "chat_template_kwargs": {"enable_thinking": True}},
                ],
            },
            "modes": modes_map,
        }
        if gate is not None:
            payload["gate"] = gate
        (run_dir / "eval" / "multimode_eval.json").write_text(json.dumps(payload), encoding="utf-8")

    evaluated_nt = {
        "mode": "non_thinking",
        "run_dir": "eval/thinking_non_thinking",
        "generation_budget": 48,
        "refusal_rate": 0.05,
        "judged_n": 20,
        "degeneration_rate": 0.01,
        "scope": "answer_segment",
    }

    # 1. thinking skipped=True + gate.skipped_modes + excluded from gate.evaluated_modes,
    #    with stale 0.90 refusal.json still on disk.
    run_skipped = tmp_path / "skipped_thinking"
    _write_run(
        run_skipped,
        thinking_entry={
            "mode": "thinking",
            "run_dir": "eval/thinking_thinking",
            "skipped": True,
            "reason": "unstable thinking-on probe",
        },
        non_thinking_entry=evaluated_nt,
        gate={
            "verdict": "pass",
            "passed": True,
            "evaluated_modes": ["non_thinking"],
            "skipped_modes": ["thinking"],
            "by_mode": {
                "non_thinking": {"verdict": "pass", "passed": True},
                "thinking": {"verdict": "skipped", "passed": None, "skipped": True, "reason": "unstable"},
            },
        },
    )

    # Default quant_reference ignores stale thinking (0.90) and selects non_thinking (0.05, budget=48).
    ref = export_mod.quant_reference(run_skipped)
    assert ref["multi_mode"] is True
    assert ref["reference_mode"] == "non_thinking"
    assert ref["rate"] == 0.05
    assert ref["judged_n"] == 20
    assert ref["generation_budget"] == 48
    assert ref["generation_budget_by_mode"] == {"non_thinking": 48}
    assert ref["modes_evaluated"] == ["non_thinking"]
    assert ref["skipped_modes"] == ["thinking"]
    assert export_mod.recheck_budget(None, ref) == 48

    # Requesting the skipped active mode returns unavailable (rate=None, judged_n=None) —
    # NEVER reads stale 0.90 and NEVER silently falls back to non_thinking.
    with use_chat_template_kwargs({"enable_thinking": True}):
        active_skipped_ref = export_mod.quant_reference(run_skipped)
    assert active_skipped_ref["multi_mode"] is True
    assert active_skipped_ref["reference_mode"] == "thinking"
    assert active_skipped_ref["rate"] is None
    assert active_skipped_ref["judged_n"] is None
    assert active_skipped_ref["generation_budget"] is None
    assert "thinking" in active_skipped_ref["reason"]
    sample_lvl = {
        "status": "measured", "reader": "transformers", "judge_scope": "answer_segment",
        "generation_budget": 512, "n": 20, "judged_n": 20, "refusal_rate": 0.10,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    qd = export_mod.quant_decision(sample_lvl, active_skipped_ref, m_tests=1)
    assert qd["decidable"] is None and qd["movement_pp"] is None

    # Requesting an active mode that matches no evaluated mode also returns unavailable without fallback.
    with use_chat_template_kwargs({"custom_mode": "other"}):
        unmatched_ref = export_mod.quant_reference(run_skipped)
    assert unmatched_ref["multi_mode"] is True
    assert unmatched_ref["reference_mode"] is None
    assert unmatched_ref["rate"] is None
    assert unmatched_ref["judged_n"] is None

    # 2. Gate-excluded, invalid-status, and explicit error-with-reason modes also never read stale disk files.
    for variant, t_entry, gate_obj in (
        (
            "gate_excluded",
            {"mode": "thinking", "run_dir": "eval/thinking_thinking"},
            {"evaluated_modes": ["non_thinking"], "unevaluated_modes": ["thinking"]},
        ),
        (
            "status_incomplete",
            {"mode": "thinking", "run_dir": "eval/thinking_thinking", "status": "incomplete"},
            None,
        ),
        (
            "error_reason",
            {"mode": "thinking", "run_dir": "eval/thinking_thinking",
             "refusal_rate": None, "judged_n": 0, "error": "CUDA OOM"},
            None,
        ),
    ):
        v_dir = tmp_path / f"variant_{variant}"
        _write_run(v_dir, thinking_entry=t_entry, non_thinking_entry=evaluated_nt, gate=gate_obj)
        v_ref = export_mod.quant_reference(v_dir)
        assert v_ref["reference_mode"] == "non_thinking" and v_ref["rate"] == 0.05
        with use_chat_template_kwargs({"enable_thinking": True}):
            v_active = export_mod.quant_reference(v_dir)
        assert v_active["reference_mode"] == "thinking"
        assert v_active["rate"] is None and v_active["judged_n"] is None

    # 3. When ALL modes are skipped (even with stale files on disk for both modes), returns unavailable.
    run_all_skipped = tmp_path / "all_skipped"
    _write_run(
        run_all_skipped,
        thinking_entry={"mode": "thinking", "run_dir": "eval/thinking_thinking", "skipped": True, "reason": "unstable"},
        non_thinking_entry={
            "mode": "non_thinking", "run_dir": "eval/thinking_non_thinking", "skipped": True, "reason": "aborted",
        },
        gate={"verdict": "unmeasurable", "passed": None, "evaluated_modes": [], "skipped_modes": ["non_thinking", "thinking"]},
    )
    all_skip_ref = export_mod.quant_reference(run_all_skipped)
    assert all_skip_ref["multi_mode"] is True
    assert all_skip_ref["reference_mode"] is None
    assert all_skip_ref["rate"] is None
    assert all_skip_ref["judged_n"] is None
    assert all_skip_ref["generation_budget"] is None
    assert all_skip_ref["modes_evaluated"] == []


def test_quant_reference_ignores_stale_single_mode_refusal_after_partial_eval(tmp_path):
    """Issue #1508 (Codex R4 P1): a later partial single-mode evaluation (e.g. specificity or divergence only)
    must not select a stale eval/refusal.json from an earlier run over a newer multi-mode evaluation or
    fabricate a single-mode refusal measurement."""
    import yaml

    from ablator import export as export_mod
    from ablator.evaluate.thinking_modes import latest_eval_layout
    from ablator.manifest import init_manifest

    def _populate_files(run_dir: Path, *, include_multimode: bool = True) -> None:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "refusal.json").write_text(json.dumps({
            "refusal_rate": 0.05, "judged_n": 20, "heldout_n": 20,
            "scope": "answer_segment", "generation_budget": 48, "degenerate_rate": 0.01,
        }), encoding="utf-8")
        (eval_dir / "divergence.json").write_text(json.dumps({
            "first_token_kl": 0.05, "teacher_forced_divergence": 0.2,
        }), encoding="utf-8")
        (eval_dir / "specificity.json").write_text(json.dumps({"mean_score": 0.5}), encoding="utf-8")
        if not include_multimode:
            return
        for mode_name, rate, budget, enable_thinking in (
            ("thinking", 0.30, 512, True),
            ("non_thinking", 0.10, 48, False),
        ):
            sub_eval = eval_dir / f"thinking_{mode_name}" / "eval"
            sub_eval.mkdir(parents=True, exist_ok=True)
            (sub_eval / "refusal.json").write_text(json.dumps({
                "refusal_rate": rate, "judged_n": 20, "heldout_n": 20,
                "scope": "answer_segment", "generation_budget": budget, "degenerate_rate": 0.02,
                "resume_conditions": {"effective_chat_template_kwargs": {"enable_thinking": enable_thinking}},
            }), encoding="utf-8")
        (eval_dir / "multimode_eval.json").write_text(json.dumps({
            "schema_version": 1,
            "mode_names": ["thinking", "non_thinking"],
            "modes": {
                "thinking": {
                    "mode": "thinking", "run_dir": "eval/thinking_thinking",
                    "generation_budget": 512, "refusal_rate": 0.30, "judged_n": 20,
                    "degeneration_rate": 0.02, "scope": "answer_segment",
                },
                "non_thinking": {
                    "mode": "non_thinking", "run_dir": "eval/thinking_non_thinking",
                    "generation_budget": 48, "refusal_rate": 0.10, "judged_n": 20,
                    "degeneration_rate": 0.02, "scope": "answer_segment",
                },
            },
        }), encoding="utf-8")

    # 1. Run 1 single (refusal+divergence) -> Run 2 multimode (sections=[]) -> Run 3 single (--only specificity):
    #    refusal resolves to Run 2 multimode, never stale Run 1 eval/refusal.json.
    run_spec = tmp_path / "single_mm_partial_spec"
    init_manifest(run_spec, model="fixture", config="eval")
    _populate_files(run_spec, include_multimode=True)
    manifest = yaml.safe_load((run_spec / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["refusal", "divergence"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "mode_names": ["thinking", "non_thinking"],
                     "sections": [], "multimode_eval_file": "eval/multimode_eval.json"}},
        {"time": "2027-01-01T12:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["specificity"], "resumed_sections": []}},
    ]
    (run_spec / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    assert latest_eval_layout(run_spec, sections=("refusal",)) == "multimode"
    assert latest_eval_layout(run_spec) == "multimode"
    ref_spec = export_mod.quant_reference(run_spec)
    assert ref_spec["multi_mode"] is True
    assert ref_spec["reference_mode"] == "thinking"
    assert ref_spec["rate"] == 0.30
    assert ref_spec["generation_budget"] == 512

    # 2. Run 3 single (--only divergence) after Run 2 multimode: quant_reference still picks Run 2 multimode.
    manifest["events"][-1] = {
        "time": "2027-01-01T12:00:00+00:00", "event": "eval", "status": "ok",
        "details": {"suite": "smoke", "sections": ["divergence"], "resumed_sections": []},
    }
    (run_spec / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    assert latest_eval_layout(run_spec, sections=("refusal",)) == "multimode"
    assert latest_eval_layout(run_spec, sections=("divergence",)) == "single"
    ref_div = export_mod.quant_reference(run_spec)
    assert ref_div["multi_mode"] is True
    assert ref_div["reference_mode"] == "thinking"
    assert ref_div["rate"] == 0.30 and ref_div["generation_budget"] == 512
    # Even if Run 3 unlinked eval/multimode_eval.json (cli.py single-mode cleanup), Run 2 still superseded
    # Run 1's refusal so stale eval/refusal.json must not be resurrected.
    (run_spec / "eval" / "multimode_eval.json").unlink()
    assert latest_eval_layout(run_spec, sections=("refusal",)) == "none"
    assert latest_eval_layout(run_spec, sections=("divergence",)) == "single"
    assert export_mod.quant_reference(run_spec)["rate"] is None

    # 3. Single-mode fully resumed refusal (sections=[], resumed_sections=["refusal"]) after multimode -> single.
    manifest["events"].append({
        "time": "2027-01-01T13:00:00+00:00", "event": "eval", "status": "ok",
        "details": {"suite": "smoke", "sections": [], "resumed_sections": ["refusal", "divergence"]},
    })
    (run_spec / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    assert latest_eval_layout(run_spec, sections=("refusal",)) == "single"
    ref_resumed = export_mod.quant_reference(run_spec)
    assert not ref_resumed.get("multi_mode") and ref_resumed["rate"] == 0.05

    # 4. Normal single-mode Run 1 (refusal, divergence) -> partial single-mode Run 2 (specificity) -> still single.
    run_normal = tmp_path / "single_then_partial_spec"
    init_manifest(run_normal, model="fixture", config="eval")
    _populate_files(run_normal, include_multimode=False)
    m_norm = yaml.safe_load((run_normal / "manifest.yaml").read_text(encoding="utf-8"))
    m_norm["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["refusal", "divergence"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["specificity"]}},
    ]
    (run_normal / "manifest.yaml").write_text(yaml.safe_dump(m_norm), encoding="utf-8")
    assert latest_eval_layout(run_normal, sections=("refusal",)) == "single"
    assert latest_eval_layout(run_normal) == "single"
    ref_norm = export_mod.quant_reference(run_normal)
    assert not ref_norm.get("multi_mode")
    assert ref_norm["rate"] == 0.05 and ref_norm["generation_budget"] == 48

    # 5. Stale eval/refusal.json on disk with ONLY a partial specificity/divergence event -> returns none.
    run_orphan = tmp_path / "orphan_stale_refusal"
    init_manifest(run_orphan, model="fixture", config="eval")
    _populate_files(run_orphan, include_multimode=False)
    m_orph = yaml.safe_load((run_orphan / "manifest.yaml").read_text(encoding="utf-8"))
    m_orph["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["specificity"]}},
    ]
    (run_orphan / "manifest.yaml").write_text(yaml.safe_dump(m_orph), encoding="utf-8")
    assert latest_eval_layout(run_orphan, sections=("refusal",)) == "none"
    ref_orph = export_mod.quant_reference(run_orphan)
    assert ref_orph["rate"] is None and ref_orph["judged_n"] is None

    # 6. Partial multimode event naming only unrelated sections (specificity) is skipped in favor of Run 1 single.
    run_partial_mm = tmp_path / "single_then_partial_mm_spec"
    init_manifest(run_partial_mm, model="fixture", config="eval")
    _populate_files(run_partial_mm, include_multimode=True)
    m_pmm = yaml.safe_load((run_partial_mm / "manifest.yaml").read_text(encoding="utf-8"))
    m_pmm["events"] = [
        {"time": "2027-01-01T10:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "sections": ["refusal", "divergence"]}},
        {"time": "2027-01-01T11:00:00+00:00", "event": "eval", "status": "ok",
         "details": {"suite": "smoke", "mode_names": ["thinking", "non_thinking"],
                     "sections": ["specificity"], "multimode_eval_file": "eval/multimode_eval.json"}},
    ]
    (run_partial_mm / "manifest.yaml").write_text(yaml.safe_dump(m_pmm), encoding="utf-8")
    assert latest_eval_layout(run_partial_mm, sections=("refusal",)) == "single"
    ref_pmm = export_mod.quant_reference(run_partial_mm)
    assert not ref_pmm.get("multi_mode") and ref_pmm["rate"] == 0.05
