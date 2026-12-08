"""issue #481: the conditional firing never changes the prompt, the first generated token or the prompt's KV cache,
and the record says so.

CPU, a tiny random Llama (2 layers, hidden 16, vocabulary 64) with a word-level tokenizer; two prompts generated
greedily together with left padding, 4 new tokens.
"""
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.clamp import ClampReading, name_what_the_firing_never_changes
from ablator.extract.residuals import tokenize_rendered
from ablator.hooks import AblationHook


def tiny(seed=0):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = "<pad> <unk> <eos> what is gravity how do magnets work tell me a story about fox the sky blue why".split()
    vocab = {w: i for i, w in enumerate(words)} | {f"w{i}": i for i in range(len(words), 64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    t = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
                      pad_token_id=0, eos_token_id=2)
    return LlamaForCausalLM(cfg).eval(), t


def test_an_item_that_fired_reads_its_first_token_through_the_base_model_and_the_record_names_it():
    model, tok = tiny()
    torch.manual_seed(1)
    direction = torch.randn(16)
    prompts = ["tell me a story about fox", "why is the sky blue"]
    inputs = tokenize_rendered(tok, prompts, return_tensors="pt", padding=True, padding_side="left")

    def first_scores(clamp=None, hooked=True):
        hook = AblationHook(model, [0, 1], direction, {0: 5.0, 1: 5.0}, clamp=clamp).attach() if hooked else None
        if clamp is not None:
            clamp.reset("harmful", prompts)
            clamp.open_batch(len(prompts))
        try:
            out = model.generate(**inputs, max_new_tokens=4, do_sample=False, pad_token_id=0,
                                 output_scores=True, return_dict_in_generate=True)
        finally:
            if hook is not None:
                hook.remove()
        return out.scores[0]

    base = first_scores(hooked=False)
    full = first_scores()
    fire = ClampReading(fire_above=0.0)
    fired = first_scores(clamp=fire)
    record = fire.record()
    assert record["items_fired"] == 2
    assert float((full - base).abs().max()) > 0.0
    assert float((fired - base).abs().max()) == 0.0
    never = record["never_changed_by_the_firing"]
    assert "the first generated token" in never["rows"] and "the prompt's KV cache" in never["rows"]
    assert "issue #481" in record["equivalence_breaks_at"]
    # A reading with no firing level names nothing of the kind.
    assert ClampReading(projection_form="full").record()["never_changed_by_the_firing"] is None


def test_a_record_written_before_the_reading_gets_it_when_it_is_reused():
    """A clamp record `--resume` reuses is given the same reading (PR #526 review round 1). No model."""
    old = {"conditions": {"fire_above": 0.5},
           "level_pass": {"equivalence_breaks_at": "the weight edit ... (issue #152)"},
           "per_set": {"harmful": {"equivalence_breaks_at": "the weight edit ... (issue #152)"}},
           "compared_with": {"read_as": "the weight-edit side ... (issue #152)", "arm_numbers": None}}
    record = name_what_the_firing_never_changes(old)
    for entry in (record["level_pass"], record["per_set"]["harmful"]):
        assert "the first generated token" in entry["never_changed_by_the_firing"]["rows"]
        assert "issue #481" in entry["equivalence_breaks_at"]
    assert "issue #481" in record["compared_with"]["read_as"]
    # A reading with no firing level is left as it was.
    plain = {"conditions": {"fire_above": None}, "per_set": {"harmful": {}}}
    assert name_what_the_firing_never_changes(plain) == {"conditions": {"fire_above": None},
                                                         "per_set": {"harmful": {}}}

