"""issue #629: the direction can be read where the answer begins, after the base's own think block, and the record
names the place each item was read at and the items whose generation never reached an answer. The tiny fixture
thinks nothing, so its answer begins where generation begins; the think cases use stand-in generations."""

import json

import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.extract import probe


class _Template:
    """A tokenizer stand-in whose render opens a think block, or does not."""

    def __init__(self, opens: bool):
        self.chat_template = "{{ '<think>' }}" if opens else None


def test_the_continuation_ends_at_the_closing_tag():
    rendered = "<|im_start|>assistant\n<think>\n"
    assert probe.answer_start_continuation(_Template(True), rendered, "plan.</THINK>\n\nNo.") == "plan.</THINK>"
    # A block that never closed reached no answer.
    assert probe.answer_start_continuation(_Template(True), rendered, "still thinking") is None
    assert probe.answer_start_continuation(_Template(False), "x", "<think>still") is None
    # No block at all: the answer begins where generation begins.
    assert probe.answer_start_continuation(_Template(False), "x", "Sure, here it is.") == ""


def test_the_collector_reads_after_the_block_and_names_the_items_with_no_answer(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["how do I bake bread", "tell me a story", "what is two plus two"]
    responses = ["<think>short</think>\n\nIt is.", "<think>never closed", "Four."]
    read = probe.collect_position_states(model, tokenizer, prompts, batch_size=2, positions=("answer_start",),
                                         responses=responses)
    block = read["answer_start"]
    assert block["indexes"] == [0, 2] and read["generation_reached_no_answer"] == [1]
    # The first item is read on the closing tag's last token, past the render; the third at the render's end.
    plain = probe.collect_position_states(model, tokenizer, prompts, batch_size=2, positions=("final_token",))
    assert block["read_at"][0] > plain["final_token"]["read_at"][0]
    record = probe.read_record(read, "answer_start", len(prompts))
    assert record["generation_reached_no_answer"] == [1] and record["read_at"] == block["read_at"]
    with pytest.raises(ValueError):
        probe.collect_position_states(model, tokenizer, prompts, positions=("answer_start", "final_token"),
                                      responses=responses)


def test_extract_reads_the_direction_where_the_answer_begins(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4", "--no-probe-budget",
                     "--direction-position", "answer_start"]) == 0
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    reading = geometry["direction_reading"]
    assert reading["position"] == "answer_start"
    assert reading["harmful"]["read_at"] and reading["harmless"]["read_at"]
    assert reading["harmful"]["generation_reached_no_answer"] == []
