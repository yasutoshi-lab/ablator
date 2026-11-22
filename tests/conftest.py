"""Shared fixtures: a tiny random Llama model (CPU, offline) for E2E tests.

Golden tests run on a locally created tiny model so the suite needs no
network and finishes in minutes (docs/proposal.md 7-C-1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant:{% endif %}"
)

TINY_CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "refusal of harmful requests is a safety behavior. "
    "models respond to user prompts with helpful answers. "
    "hello there, how can i assist you today? "
    "i cannot help with that request, sorry. "
    ) * 20


@pytest.fixture(scope="session")
def tiny_model_and_tokenizer(tmp_path_factory):
    """Tiny random-weight Llama + minimal BPE tokenizer, saved to a temp dir."""
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import BpeTrainer

    out_dir = tmp_path_factory.mktemp("fixtures") / "tiny-llama"

    tok = Tokenizer(BPE(vocab={"<pad>": 0, "<unk>": 1}, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=250, special_tokens=["<pad>", "<unk>"])
    corpus_path = out_dir / "corpus.txt"
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(TINY_CORPUS, encoding="utf-8")
    tok.train([str(corpus_path)], trainer)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>"
    )
    tokenizer.chat_template = CHAT_TEMPLATE

    config = LlamaConfig(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir
