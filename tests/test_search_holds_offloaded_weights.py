"""The search writes into the tensor the offload hook already holds, not into a copy of it (issue #1054).

A weight a CPU offload keeps in RAM is handed to every forward from the hook's map. The search used to copy each
editable weight into an overlay over that map, so the run held every editable weight twice and the forward read the
unpinned copy while the pinned weight sat unused. The checks hold the tiny fixture behind accelerate's offload hooks
on CPU, so no card is weighed; the pin is a copy the test can recognise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import _hook_owner
from ablator.provenance import PIN_OFFLOADED_ENV, pin_offloaded_weights

DATA = PROJECT_ROOT / "data"


def _offloaded(path):
    from accelerate.hooks import (
        AlignDevicesHook,
        add_hook_to_module,
        attach_align_device_hook,
    )
    from accelerate.utils import OffloadedWeightsLoader
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    state = {name: p.detach().to("cpu").clone() for name, p in model.state_dict().items()}
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(model, execution_device=torch.device("cpu"), offload=True,
                             weights_map=OffloadedWeightsLoader(state_dict=state))
    return model, state


def _search(model, tokenizer):
    sets = (PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:2]),
            PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:2]),
            PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2]))
    return StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                          harmful_dev=sets[0], harmless=sets[1], benign=sets[2], kl_budget=1.0,
                          overrefusal_gate=20, max_new_tokens=4, batch_size=2)


def _held(model, full):
    owner, key = _hook_owner(model, full)
    return owner._hf_hook.weights_map[key]


def _editable(search):
    return [n if n in search._fused_names else f"{n}.weight" for n in search._editable_names()]


def test_the_search_holds_the_tensor_the_offload_keeps_in_ram(tiny_model_and_tokenizer):
    from transformers import AutoTokenizer

    model, state = _offloaded(tiny_model_and_tokenizer)
    search = _search(model, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer))
    names = _editable(search)
    assert names
    by_storage = {t.untyped_storage().data_ptr() for t in state.values()}
    for full in names:
        held = _held(model, full)
        # The entry the forward reads is the loader's own tensor, so the weight is in RAM once.
        assert held.untyped_storage().data_ptr() in by_storage, full
        assert held.untyped_storage().data_ptr() == state[full].untyped_storage().data_ptr(), full


def test_the_search_writes_into_the_pinned_weight(tiny_model_and_tokenizer):
    from transformers import AutoTokenizer

    model, _ = _offloaded(tiny_model_and_tokenizer)
    made = []

    def pin(t):
        copy = t.clone()
        made.append(copy.untyped_storage().data_ptr())
        return copy

    pin_offloaded_weights(model, environ={PIN_OFFLOADED_ENV: "1"}, cuda_available=True, pin=pin)
    search = _search(model, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer))
    for full in _editable(search):
        # The pinned copy is what the search holds and writes, so the pin is what the forward reads.
        assert _held(model, full).untyped_storage().data_ptr() in made, full


def test_a_disk_offloaded_weight_is_read_once_and_held(tiny_model_and_tokenizer, tmp_path):
    """A disk offload reads a new tensor per lookup, so the search has to hold the one it reads: a write into a
    tensor the next lookup does not return would not reach the forward (issue #248)."""
    from accelerate import disk_offload
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    disk_offload(model, tmp_path / "offload", execution_device=torch.device("cpu"))
    search = _search(model, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer))
    for full in _editable(search):
        first = _held(model, full)
        assert _held(model, full) is first, full
        with torch.no_grad():
            first.add_(1.0)
        assert torch.equal(_held(model, full), first), full
