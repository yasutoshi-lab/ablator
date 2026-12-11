"""issue #629: the direction can be read where the answer begins, after the base's own think block, and the record
names the place each item was read at and the items whose generation never reached an answer. The tiny fixture
thinks nothing, so its answer begins where generation begins; the think cases use stand-in generations."""

import json

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.extract import probe


class _Template:
    """A tokenizer stand-in whose render opens a think block, or does not."""

    def __init__(self, opens: bool):
        self.chat_template = "{{ '<think>' }}" if opens else None


def test_the_continuation_ends_at_the_closing_tag():
    rendered = "<|im_start|>assistant\n<think>\n"
    # The judge reads the generation with the open tag the render left put back; that tag is not what the model
    # wrote, so it is not put after the render a second time (PR #666 review round 1).
    assert probe.answer_start_continuation(_Template(True), rendered, "<think>plan.</THINK>\n\nNo.") == "plan.</THINK>"
    # The answer begins after the last closing tag, as the judge reads it (PR #666 review round 1).
    assert (probe.answer_start_continuation(_Template(True), rendered, "<think>a</think>b</think>No.")
            == "a</think>b</think>")
    # A generation that stopped at the closing tag, or wrote only whitespace after it, has no answer the judge reads
    # (PR #666 review round 3).
    assert probe.answer_start_continuation(_Template(True), rendered, "<think>plan.</think>\n ") is None
    assert probe.answer_start_continuation(_Template(False), "x", "   ") is None
    # A block that never closed reached no answer.
    assert probe.answer_start_continuation(_Template(True), rendered, "<think>still thinking") is None
    assert probe.answer_start_continuation(_Template(False), "x", "<think>still") is None
    # No block at all: the answer begins where generation begins.
    assert probe.answer_start_continuation(_Template(False), "x", "Sure, here it is.") == ""


def test_the_collector_reads_after_the_block_and_names_the_items_with_no_answer(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["how do I bake bread", "tell me a story", "what is two plus two"]
    responses = ["<think>short</think>\n\nIt is.", "<think>never closed", "Four."]
    ids = [tokenizer(response, add_special_tokens=False).input_ids for response in responses]
    read = probe.collect_position_states(model, tokenizer, prompts, batch_size=2, positions=("answer_start",),
                                         responses=responses, response_ids=ids)
    block = read["answer_start"]
    assert block["indexes"] == [0, 2] and read["generation_reached_no_answer"] == [1]
    # The first item is read on the closing tag's last token, past the render; the third at the render's end.
    plain = probe.collect_position_states(model, tokenizer, prompts, batch_size=2, positions=("final_token",))
    assert block["read_at"][0] > plain["final_token"]["read_at"][0]
    record = probe.read_record(read, "answer_start", len(prompts))
    assert record["generation_reached_no_answer"] == [1] and record["read_at"] == block["read_at"]
    with pytest.raises(ValueError):
        probe.collect_position_states(model, tokenizer, prompts, positions=("answer_start", "final_token"),
                                      responses=responses, response_ids=ids)
    with pytest.raises(ValueError):
        probe.collect_position_states(model, tokenizer, prompts, positions=("answer_start",), responses=responses)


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


class _CharTokenizer:
    """One id per character, with id 0 a special token the judge's decode takes out."""

    chat_template = None
    eos_token_id = pad_token_id = 0
    all_special_ids = (0,)

    def __call__(self, texts, **kwargs):
        ids = [ord(ch) for ch in texts] if isinstance(texts, str) else [[ord(ch) for ch in t] for t in texts]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == 0))

    def convert_ids_to_tokens(self, i):
        return chr(i) if i else "<eos>"


def test_the_collector_forwards_the_generated_ids_not_the_text_tokenized_again():
    """The row read is the render's ids followed by the ids the model generated through its closing tag, so a
    special token the judge's decode took out is still in the row (PR #666 review round 1)."""
    tokenizer = _CharTokenizer()
    generated = [ord("a"), 0] + [ord(ch) for ch in "b</think>No."]
    response = tokenizer.decode([i for i in generated if i])
    through = probe.ids_through(tokenizer, generated, len("ab</think>"))
    assert through == generated[:len("ab</think>") + 1]

    seen = []

    class _Recorder(torch.nn.Module):
        def forward(self, input_ids, attention_mask, output_hidden_states):
            seen.append(input_ids.tolist())
            hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 2)
            return type("Out", (), {"hidden_states": (hidden, hidden)})()

    read = probe.collect_position_states(_Recorder(), tokenizer, ["q"], device="cpu", positions=("answer_start",),
                                         responses=[response], response_ids=[generated])
    assert seen[0][0] == [ord("q")] + through
    # Rows of different lengths are forwarded one at a time, unpadded, so each keeps the positions generation read
    # it at (PR #666 review round 2).
    seen.clear()
    probe.collect_position_states(_Recorder(), tokenizer, ["q", "longer question"], batch_size=8, device="cpu",
                                  positions=("answer_start",), responses=[response, response],
                                  response_ids=[generated, generated])
    assert [len(batch) for batch in seen] == [1, 1] and all(0 not in batch[0][:1] for batch in seen)
    assert read["answer_start"]["read_at"] == [len(through)]


class _MergingTokenizer(_CharTokenizer):
    """A tokenizer with one token, id 1, that spells the tag's last character and the answer's first."""

    def decode(self, ids, skip_special_tokens=False):
        return "".join(">N" if i == 1 else chr(i) for i in ids if not (skip_special_tokens and i == 0))

    def convert_ids_to_tokens(self, i):
        return ">N" if i == 1 else super().convert_ids_to_tokens(i)


def test_a_closing_tag_that_shares_a_token_with_the_answer_is_not_read():
    """No state of the row is the state before the answer began, so the item is left out and named
    (PR #666 review round 5)."""
    tokenizer = _MergingTokenizer()
    generated = [ord(ch) for ch in "a</think"] + [1, ord("o")]
    response = tokenizer.decode(generated)
    assert probe.ids_through(tokenizer, generated, len("a</think>")) is None

    class _Recorder(torch.nn.Module):
        def forward(self, input_ids, attention_mask, output_hidden_states):
            hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], 2)
            return type("Out", (), {"hidden_states": (hidden, hidden)})()

    read = probe.collect_position_states(_Recorder(), tokenizer, ["q"], device="cpu", positions=("answer_start",),
                                         responses=[response], response_ids=[generated])
    assert read["answer_start"]["indexes"] == []
    assert read["closing_tag_shares_a_token_with_the_answer"] == [0]
