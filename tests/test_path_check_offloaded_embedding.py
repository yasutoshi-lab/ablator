"""issue #601: the input side's path check puts its token ids on the first device that holds real data, so an
offloaded embedding (a meta placeholder at the first parameter) does not leave every module unreadable. A tiny Llama
with random weights; nothing is downloaded, and the offload runs on the CPU."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit.input_gain import input_gain_record

accelerate = pytest.importorskip("accelerate")


def test_the_check_runs_with_the_embedding_offloaded():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).eval()
    names = ["model.layers.0.self_attn.q_proj"]
    accelerate.cpu_offload(model.model.embed_tokens, execution_device=torch.device("cpu"))
    assert model.device.type == "meta"
    block = input_gain_record(model, names, 16)
    entry = block["per_module"][names[0]]
    assert entry["reading"] == "rms_gain", entry
    assert "(cpu)" in block["path_check"]
    assert "meta" not in entry["path_read_as"]
