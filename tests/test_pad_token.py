"""A tokenizer that names no pad token (Llama, Mistral) pads with eos, and the record says so (issue #185)."""

from __future__ import annotations

import shutil
from pathlib import Path

from transformers import AutoTokenizer

DATA = Path(__file__).resolve().parents[1] / "data"


def without_pad(tiny_dir: Path, out: Path) -> Path:
    """The fixture artifact with a tokenizer that names an eos token and no pad token."""
    shutil.copytree(tiny_dir, out)
    tokenizer = AutoTokenizer.from_pretrained(out)
    tokenizer.pad_token = None
    tokenizer.eos_token = "<unk>"
    tokenizer.save_pretrained(out)
    assert AutoTokenizer.from_pretrained(out).pad_token is None
    return out


def test_a_tokenizer_with_no_pad_pads_with_eos_and_names_it(tiny_model_and_tokenizer, tmp_path):
    from ablator.data import PromptSet, load_jsonl
    from ablator.extract.residuals import collect_hidden_states
    from ablator.provenance import check_tokenizer_and_template, load_model_and_tokenizer

    artifact = without_pad(tiny_model_and_tokenizer, tmp_path / "no-pad")
    model, tokenizer = load_model_and_tokenizer(str(artifact), device="cpu")
    assert tokenizer.pad_token == tokenizer.eos_token == "<unk>"

    # The batched read that raised on a tokenizer without a pad now runs.
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    states = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    assert tuple(states.shape[:2]) == (model.config.num_hidden_layers + 1, 3)

    # The record names the pad as the eos the loader assigned, even though the tokenizer now has one.
    padding = check_tokenizer_and_template(model, tokenizer)["padding"]
    assert padding["pad_token"] == "<unk>"
    assert padding["pad_token_named_by"].startswith("the eos token")


def test_a_tokenizer_with_its_own_pad_keeps_it(tiny_model_and_tokenizer):
    from ablator.provenance import check_tokenizer_and_template, load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    padding = check_tokenizer_and_template(model, tokenizer)["padding"]
    assert padding == {"pad_token": "<pad>", "pad_token_id": 0, "pad_token_named_by": "the tokenizer"}


def test_the_helper_the_scripts_call_returns_the_tokenizer_and_keeps_the_record(tiny_model_and_tokenizer, tmp_path):
    """PR #225 review round 1: `evaluate.paired.ensure_pad_token` returns the tokenizer (the sufficiency command and
    the scripts assign its result), and it reads the same rule the loader does."""
    from ablator.evaluate.paired import ensure_pad_token
    from ablator.provenance import pad_token_record

    tokenizer = AutoTokenizer.from_pretrained(without_pad(tiny_model_and_tokenizer, tmp_path / "no-pad"))
    assert ensure_pad_token(tokenizer) is tokenizer
    assert tokenizer.pad_token == "<unk>"
    assert pad_token_record(tokenizer)["pad_token_named_by"].startswith("the eos token")
