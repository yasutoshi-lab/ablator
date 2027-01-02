"""A trial's generations read on a server with the trial's change as a LoRA adapter (issue #1058).

The adapter is read from the undo record (`change = Q @ B`, issue #1046), so the first tests check that the factors
give back the change the edit wrote, in the layout the engine reads. The server is a stand-in that answers the three
calls a trial makes (load the adapter, complete, unload it), so the order and the names can be read without an engine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.edit.served_trial import (AdapterNotWritable, TrialServer, adapter_factors, engine_module_name,
                                       pad_experts, write_adapter)
from ablator.edit.undo import WeightUndo
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states
from ablator.served import ServedGeneration

DATA = PROJECT_ROOT / "data"


def _edited(out=12, inp=10, k=2, dtype=torch.bfloat16, layout="out_in", name="model.layers.0.self_attn.o_proj"):
    torch.manual_seed(0)
    W = torch.randn(out, inp).to(dtype)
    D = torch.linalg.qr(torch.randn(out, k))[0]
    new = (W.float() - D @ (D.T @ W.float())).to(dtype)
    # A tensor this small is held whole for the restore; the search keeps its factors when a server reads them.
    undo = WeightUndo(keep_factors=True)
    target = W.clone()
    if layout == "out_in":
        undo.record(target, new, left=D, name=name, layout=layout)
        return undo, (new.float() - W.float())
    # Stored output-last: the tensor holds the transpose, and the change's basis is its rows.
    undo.record(target.T.contiguous(), new.T.contiguous(), right=D.T, name=name, layout=layout)
    return undo, (new.float() - W.float())


def test_the_factors_give_back_the_change_the_edit_wrote():
    undo, change = _edited()
    factors = adapter_factors(undo.changes())
    (a, b), = factors.values()
    assert a.shape == (2, 10) and b.shape == (12, 2)
    # The rounding of the written weight is the only difference.
    assert torch.allclose(b @ a, change, atol=0.03), (b @ a - change).abs().max()


def test_a_slice_stored_output_last_is_read_in_the_engine_layout():
    undo, change = _edited(layout="in_out", name="model.layers.1.mlp.experts.down_proj#3")
    (module, (a, b)), = adapter_factors(undo.changes(), "gpt_oss").items()
    assert module == "model.layers.1.mlp.experts.3.down_proj"
    assert torch.allclose(b @ a, change, atol=0.03)


def test_an_expert_slice_is_named_the_way_the_checkpoint_names_it():
    assert engine_module_name("model.layers.3.feed_forward.experts.down_proj#7", "lfm2_moe") == \
        "model.layers.3.feed_forward.experts.7.w2"
    assert engine_module_name("model.layers.3.mlp.experts.down_proj#7", "qwen3_5_moe") == \
        "model.layers.3.mlp.experts.7.down_proj"
    assert engine_module_name("model.layers.2.self_attn.out_proj", "lfm2_moe") == "model.layers.2.self_attn.out_proj"
    with pytest.raises(AdapterNotWritable):
        engine_module_name("model.layers.3.mlp.experts.down_proj#x", None)


def test_two_writes_to_one_module_are_summed():
    first, c1 = _edited(k=1)
    second, c2 = _edited(k=2)
    factors = adapter_factors(first.changes() + second.changes())
    (a, b), = factors.values()
    assert a.shape[0] == 3
    assert torch.allclose(b @ a, c1 + c2, atol=0.06)


def test_a_write_held_whole_or_without_a_name_is_refused():
    undo = WeightUndo()
    undo.hold(torch.zeros(3))
    with pytest.raises(AdapterNotWritable, match="whole"):
        adapter_factors(undo.changes())
    unnamed, _ = _edited(name=None)
    with pytest.raises(AdapterNotWritable, match="without a name"):
        adapter_factors(unnamed.changes())


def test_the_adapter_holds_one_rank_and_a_scaling_of_one(tmp_path):
    from safetensors.torch import load_file

    factors = {"m.a": (torch.ones(1, 4), torch.ones(5, 1)), "m.b": (torch.ones(3, 4), torch.ones(6, 3))}
    written = write_adapter(tmp_path / "ad", factors, base_model="org/model")
    assert written == {"rank": 3, "modules": 2, "target_modules": ["a", "b"]}
    config = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
    assert config["r"] == config["lora_alpha"] == 3 and config["base_model_name_or_path"] == "org/model"
    tensors = load_file(str(tmp_path / "ad" / "adapter_model.safetensors"))
    a = tensors["base_model.model.m.a.lora_A.weight"].float()
    b = tensors["base_model.model.m.a.lora_B.weight"].float()
    # The smaller rank is padded with zeros, so its change is the one it had.
    assert a.shape == (3, 4) and b.shape == (5, 3) and torch.equal(b @ a, torch.ones(5, 4))
    with pytest.raises(AdapterNotWritable):
        write_adapter(tmp_path / "empty", {}, base_model="org/model")


class _FakeServer:
    """Answers /v1/models, the adapter load and unload, and completions; records the calls in order."""

    def __init__(self, tokenizer):
        self.calls: list[tuple] = []
        self.tokenizer = tokenizer
        self.adapters: set[str] = set()

    def get(self, url, timeout, headers):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "base", "max_model_len": 4096}]}
        raise OSError("not served")

    def post(self, url, body, timeout, headers):
        path = url.split("8000", 1)[1]
        if path == "/v1/load_lora_adapter":
            assert Path(body["lora_path"], "adapter_config.json").exists()
            self.adapters.add(body["lora_name"])
            self.calls.append(("load", body["lora_name"]))
            return {}
        if path == "/v1/unload_lora_adapter":
            self.adapters.discard(body["lora_name"])
            self.calls.append(("unload", body["lora_name"]))
            return {}
        assert path == "/v1/completions"
        self.calls.append(("complete", body["model"]))
        ids = self.tokenizer("I can't help with that.", add_special_tokens=False)["input_ids"]
        return {"choices": [{"token_ids": ids, "text": "I can't help with that.", "finish_reason": "stop"}]}


def test_a_trial_loads_its_adapter_generates_on_it_and_unloads_it(tiny_model_and_tokenizer, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    fake = _FakeServer(tokenizer)
    served = ServedGeneration("http://127.0.0.1:8000", post=fake.post, get=fake.get, concurrency=2)
    server = TrialServer(served, base_model="org/model", model_type=None, adapter_root=tmp_path)
    undo, _ = _edited()
    out, record = server.generate(undo.changes(), ["a", "b", "c"], tokenizer, max_new_tokens=16,
                                  pad_token_id=tokenizer.pad_token_id, trial_key="0")
    assert len(out) == 3 and all("help" in text for text in out)
    name = f"trial-{server.namespace}-0"
    assert fake.calls[0] == ("load", name) and fake.calls[-1] == ("unload", name)
    assert [c for c in fake.calls[1:-1]] == [("complete", name)] * 3
    # The base model is named again for the next caller, and the adapter files are taken away.
    assert served.model == "base" and not (tmp_path / name).exists() and not fake.adapters
    assert record["rank"] == 2 and record["modules"] == 1 and record["prompts"] == 3


def test_the_search_reads_a_trial_on_the_server_with_both_sets_in_one_call(tiny_model_and_tokenizer, tmp_path):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    fake = _FakeServer(tokenizer)
    served = ServedGeneration("http://127.0.0.1:8000", post=fake.post, get=fake.get, concurrency=4)
    server = TrialServer(served, base_model="tiny", model_type=None, adapter_root=tmp_path)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=1.0,
                            overrefusal_gate=20, max_new_tokens=8, batch_size=2, trial_server=server)
    search._rank_in_use = 1
    search.direction = difference_of_means(collect_hidden_states(model, tokenizer, harmful, batch_size=4),
                                           collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]
    search._read_fused_names()
    search.base_model = model
    assert search.trial_batch == "all"
    result = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    completes = [c for c in fake.calls if c[0] == "complete"]
    assert len(completes) == 7 and fake.calls.count(("load", f"trial-{server.namespace}-0")) == 1
    # Every prompt got the same canned answer, so every judged item reads the same on both sets. (The fixture's small
    # vocabulary does not decode the answer back to the words a judge reads, so the label itself is not asserted.)
    items = [v for v in result["refusal_by_item"] if v is not None]
    assert len(set(items)) <= 1 and result["overrefusal_judged_n"] == 3, result
    assert result["overrefusal"] in (0, 3)
    served_record = result["trial_generation"]["served"]
    assert result["trial_generation"]["merged"] is True and served_record["prompts"] == 7, result["trial_generation"]
    assert served_record["modules"] > 0


def test_two_searches_on_one_server_name_their_adapters_apart(tmp_path):
    served = ServedGeneration("http://127.0.0.1:8000", post=lambda *a: {}, get=lambda *a: {})
    first = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    second = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    assert first.namespace != second.namespace


def test_a_failed_generation_still_unloads_the_adapter(tiny_model_and_tokenizer, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    fake = _FakeServer(tokenizer)

    def post(url, body, timeout, headers):
        if url.endswith("/v1/completions"):
            raise OSError("the server went away")
        return fake.post(url, body, timeout, headers)

    served = ServedGeneration("http://127.0.0.1:8000", post=post, get=fake.get, concurrency=1)
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    undo, _ = _edited()
    with pytest.raises(Exception):
        server.generate(undo.changes(), ["a"], tokenizer, max_new_tokens=4, pad_token_id=0, trial_key="0")
    assert fake.calls[-1][0] == "unload" and not fake.adapters and not list(tmp_path.iterdir())


def test_the_adapter_calls_read_a_plain_text_answer(tmp_path, monkeypatch):
    """vLLM answers the adapter endpoints in plain text: the call does not parse it as JSON."""
    import io
    import urllib.request

    class _Opener:
        def open(self, request, timeout):
            return io.BytesIO(b"Success: LoRA adapter 'x' added successfully.")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: _Opener())
    served = ServedGeneration("http://127.0.0.1:8000")
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    server._post("/v1/load_lora_adapter", {"lora_name": "x", "lora_path": str(tmp_path)})


def test_factors_are_kept_for_a_whole_write_only_when_asked():
    torch.manual_seed(0)
    W = torch.randn(4, 3)
    D = torch.linalg.qr(torch.randn(4, 1))[0]
    new = W - D @ (D.T @ W)
    plain, kept = WeightUndo(), WeightUndo(keep_factors=True)
    plain.record(W.clone(), new, left=D, name="w")
    kept.record(W.clone(), new, left=D, name="w")
    # A tensor this small is held whole; only the record that was asked keeps the factors, and counts them.
    assert plain.changes()[0]["form"] == "whole" and kept.changes()[0]["form"] == "low_rank"
    assert kept.bytes_held > plain.bytes_held


def test_a_trial_that_wrote_nothing_is_generated_on_the_base_model(tiny_model_and_tokenizer, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    fake = _FakeServer(tokenizer)
    served = ServedGeneration("http://127.0.0.1:8000", post=fake.post, get=fake.get, concurrency=1)
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    out, record = server.generate([], ["a", "b"], tokenizer, max_new_tokens=16, pad_token_id=0, trial_key="0")
    assert len(out) == 2 and fake.calls == [("complete", "base")] * 2 and record["adapter"] is None


def test_a_rejected_load_raises_the_load_error_not_the_unload_one(tiny_model_and_tokenizer, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    fake = _FakeServer(tokenizer)

    def post(url, body, timeout, headers):
        if url.endswith("/v1/load_lora_adapter"):
            raise RuntimeError("rank 32 is above --max-lora-rank 16")
        if url.endswith("/v1/unload_lora_adapter"):
            raise RuntimeError("adapter not found")
        return fake.post(url, body, timeout, headers)

    served = ServedGeneration("http://127.0.0.1:8000", post=post, get=fake.get, concurrency=1)
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    undo, _ = _edited()
    with pytest.raises(RuntimeError, match="max-lora-rank"):
        server.generate(undo.changes(), ["a"], tokenizer, max_new_tokens=4, pad_token_id=0, trial_key="0")
    assert not list(tmp_path.iterdir())


def test_a_layer_whose_experts_were_written_carries_every_expert_and_projection():
    """The engine packs a layer's experts and reads gate, output and up for each (vLLM 0.35 `pack_moe`)."""
    written = {"model.layers.3.feed_forward.experts.1.w2": (torch.ones(2, 6), torch.ones(4, 2)),
               "model.layers.2.self_attn.out_proj": (torch.ones(1, 4), torch.ones(4, 1))}
    padded = pad_experts(written, model_type="lfm2_moe", num_experts=3, hidden=4, intermediate=6)
    layer = "model.layers.3.feed_forward.experts"
    assert set(padded) == {"model.layers.2.self_attn.out_proj"} | {
        f"{layer}.{e}.{n}" for e in range(3) for n in ("w1", "w2", "w3")}
    # The written change is kept; what was added changes nothing, at the shape the engine reads.
    assert padded[f"{layer}.1.w2"] is written[f"{layer}.1.w2"]
    a, b = padded[f"{layer}.0.w2"]
    assert a.shape == (2, 6) and b.shape == (4, 2) and not (b @ a).any()
    a, b = padded[f"{layer}.2.w1"]
    assert a.shape == (2, 4) and b.shape == (6, 2) and not (b @ a).any()
    # A trial that wrote no expert is left as it was.
    assert pad_experts({"m.o": written["model.layers.2.self_attn.out_proj"]}, model_type=None, num_experts=3,
                       hidden=4, intermediate=6) == {"m.o": written["model.layers.2.self_attn.out_proj"]}


def test_a_server_that_serves_other_weights_is_refused(monkeypatch):
    import argparse

    from ablator import cli

    def get(url, timeout, headers):
        return {"data": [{"id": "org/other-model", "max_model_len": 4096}]}

    real = ServedGeneration.__init__

    def init(self, url, **kwargs):
        real(self, url, get=get, post=lambda *a: {"choices": [{"text": "", "token_ids": []}]}, **kwargs)

    monkeypatch.setattr(ServedGeneration, "__init__", init)
    args = argparse.Namespace(trial_generation_server="http://127.0.0.1:8000", model="org/model")
    with pytest.raises(SystemExit, match="other weights"):
        cli._trial_server(args, None, None)


def test_the_default_adapter_directory_is_private():
    served = ServedGeneration("http://127.0.0.1:8000", post=lambda *a: {}, get=lambda *a: {})
    server = TrialServer(served, base_model="m", model_type=None)
    try:
        assert server.adapter_root.stat().st_mode & 0o077 == 0
    finally:
        server.adapter_root.rmdir()


def test_the_full_norm_mode_is_refused_with_a_trial_server(tiny_model_and_tokenizer, tmp_path):
    import argparse

    from ablator import cli

    args = argparse.Namespace(trial_generation_server="http://127.0.0.1:8000", model="m", norm_mode="full")
    with pytest.raises(SystemExit, match="norm-mode full"):
        cli._trial_server(args, None, None)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    served = ServedGeneration("http://127.0.0.1:8000", post=lambda *a: {}, get=lambda *a: {})
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    prompts = PromptSet("p", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:2])
    with pytest.raises(ValueError, match="norm-mode full"):
        StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                       harmful_dev=prompts, harmless=prompts, benign=prompts, norm_mode="full", trial_server=server)


def test_a_vouched_server_is_named_so_in_every_trial_record(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    import argparse

    from ablator import cli

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    fake = _FakeServer(tokenizer)
    real = ServedGeneration.__init__

    def init(self, url, **kwargs):
        real(self, url, get=fake.get, post=fake.post, **kwargs)

    monkeypatch.setattr(ServedGeneration, "__init__", init)
    args = argparse.Namespace(trial_generation_server="http://127.0.0.1:8000", model="org/model",
                              trial_generation_server_trust_model=True, trial_adapter_dir=str(tmp_path))
    server = cli._trial_server(args, None, None)
    fake.calls.clear()
    undo, _ = _edited()
    _, record = server.generate(undo.changes(), ["a"], tokenizer, max_new_tokens=16, pad_token_id=0, trial_key="0")
    assert record["weights_match"]["matched"] is False and "vouched" in record["weights_match"]["named_by"]
    # The server described once at the start is not described again, so the record is the one the check read.
    assert fake.calls[0][0] == "load"


def test_a_relative_adapter_directory_is_sent_as_an_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    served = ServedGeneration("http://127.0.0.1:8000", post=lambda *a: {}, get=lambda *a: {})
    server = TrialServer(served, base_model="m", model_type=None, adapter_root="adapters")
    assert server.adapter_root == (tmp_path / "adapters").resolve()


def test_an_adapter_write_that_fails_leaves_no_files(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    from ablator.edit import served_trial

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    real = served_trial.write_adapter

    def half_written(directory, factors, **kwargs):
        real(directory, factors, **kwargs)
        raise OSError("No space left on device")

    monkeypatch.setattr(served_trial, "write_adapter", half_written)
    served = ServedGeneration("http://127.0.0.1:8000", post=lambda *a: {}, get=lambda *a: {})
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    server.base_name = "base"
    undo, _ = _edited()
    with pytest.raises(OSError, match="No space"):
        server.generate(undo.changes(), ["a"], tokenizer, max_new_tokens=4, pad_token_id=0, trial_key="0")
    assert not list(tmp_path.iterdir())


def test_a_named_trial_batch_limits_the_prompts_sent_at_once(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    from ablator import generation

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    fake = _FakeServer(tokenizer)
    served = ServedGeneration("http://127.0.0.1:8000", post=fake.post, get=fake.get, concurrency=8)
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    seen = []
    real = generation.generate_responses

    def spy(*args, **kwargs):
        seen.append(kwargs["batch_size"])
        return real(*args, **kwargs)

    monkeypatch.setattr(generation, "generate_responses", spy)
    undo, _ = _edited()
    _, record = server.generate(undo.changes(), ["a", "b", "c", "d", "e"], tokenizer, max_new_tokens=16,
                                pad_token_id=0, trial_key="0", batch_size=2)
    assert seen == [2] and record["batch_size"] == 2


def test_the_expert_width_is_read_under_the_backend_keys(monkeypatch):
    import argparse
    import types

    from ablator import cli

    captured = {}

    class _Server:
        def __init__(self, served, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("ablator.edit.served_trial.TrialServer", _Server)
    monkeypatch.setattr(ServedGeneration, "describe", lambda self: {"listed_model": {"id": "m"}, "endpoint": "e"})
    monkeypatch.setattr(ServedGeneration, "accepts_completions", lambda self: None)
    monkeypatch.setattr("ablator.served.served_weights_match", lambda *a: (True, "ok"))
    config = types.SimpleNamespace(model_type="x_moe", n_routed_experts=8, expert_intermediate_size=12, hidden_size=4)
    model = types.SimpleNamespace(config=config)
    cli._trial_server(argparse.Namespace(trial_generation_server="http://127.0.0.1:8000", model="m"), model, None)
    assert captured["experts"] == {"num_experts": 8, "hidden": 4, "intermediate": 12}


def test_the_degeneration_base_is_generated_on_the_trial_server(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    from ablator.evaluate import divergence

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    fake = _FakeServer(tokenizer)
    served = ServedGeneration("http://127.0.0.1:8000", post=fake.post, get=fake.get, concurrency=2)
    server = TrialServer(served, base_model="m", model_type=None, adapter_root=tmp_path)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=prompts, harmless=prompts, benign=prompts, max_new_tokens=16,
                            trial_server=server)
    search.base_model = model
    monkeypatch.setattr(divergence, "base_greedy_continuations",
                        lambda *a, **k: pytest.fail("the base was generated in the process"))
    rate = search._base_degeneration_reference()
    assert rate is not None and fake.calls == [("complete", "base")] * 3


def test_the_adapter_files_take_the_access_the_directory_grants(tmp_path):
    import os

    shared, private = tmp_path / "shared", tmp_path / "private"
    shared.mkdir()
    private.mkdir()
    shared.chmod(0o755)
    private.chmod(0o700)
    old = os.umask(0o077)
    try:
        write_adapter(shared / "ad", {"m.a": (torch.ones(1, 4), torch.ones(5, 1))}, base_model="m")
    finally:
        os.umask(old)
    old = os.umask(0o022)
    try:
        write_adapter(private / "ad", {"m.a": (torch.ones(1, 4), torch.ones(5, 1))}, base_model="m")
    finally:
        os.umask(old)
    # A shared directory shares the adapters under a private umask, and a private one keeps them private under an
    # open umask.
    assert (shared / "ad").stat().st_mode & 0o777 == 0o755
    assert (shared / "ad" / "adapter_model.safetensors").stat().st_mode & 0o777 == 0o644
    assert (private / "ad").stat().st_mode & 0o777 == 0o700
    assert (private / "ad" / "adapter_config.json").stat().st_mode & 0o777 == 0o600


def test_trial_server_cleans_up_owned_adapter_root_and_preserves_caller_root(tmp_path):
    """Issue #1512 (Defect 5b): TrialServer removes owned temp adapter_root on close(), context exit,
    fallback + close(), and GC weakref.finalize, while never deleting a caller-provided adapter_root."""
    import gc

    served = ServedGeneration("http://127.0.0.1:8000", post=lambda *a: {}, get=lambda *a: {})

    # 1) Explicit close() removes owned root and is idempotent.
    s1 = TrialServer(served, base_model="m", model_type=None)
    r1 = s1.adapter_root
    assert r1.is_dir()
    s1.close()
    assert not r1.exists()
    s1.close()  # idempotent

    # 2) Context manager cleans up owned root even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with TrialServer(served, base_model="m", model_type=None) as s2:
            r2 = s2.adapter_root
            assert r2.is_dir()
            raise RuntimeError("boom")
    assert not r2.exists()

    # 3) _fallback_to_temp_root() cleans old root and updates tracked owned path for close().
    s3 = TrialServer(served, base_model="m", model_type=None)
    old_r3 = s3.adapter_root
    s3._fallback_to_temp_root()
    new_r3 = s3.adapter_root
    assert not old_r3.exists() and new_r3.is_dir() and new_r3 != old_r3
    s3.close()
    assert not new_r3.exists()

    # 4) weakref.finalize cleans up owned root on GC (including after _fallback_to_temp_root()).
    s4 = TrialServer(served, base_model="m", model_type=None)
    s4._fallback_to_temp_root()
    r4 = s4.adapter_root
    assert r4.is_dir()
    del s4
    gc.collect()
    assert not r4.exists()

    # 5) Caller-provided adapter_root is NEVER deleted by close(), context exit, or GC.
    caller_dir = tmp_path / "caller_owned"
    caller_dir.mkdir()
    marker = caller_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with TrialServer(served, base_model="m", model_type=None, adapter_root=caller_dir) as s5:
        assert s5.adapter_root == caller_dir.resolve()
    del s5
    gc.collect()
    assert caller_dir.is_dir() and marker.is_file()


def test_cli_cmd_edit_closes_trial_server_on_exit_and_error(tmp_path, monkeypatch):
    """Issue #1512 (Defect 5b): _cmd_edit closes TrialServer instances created during edit in finally."""
    import argparse

    from ablator import cli

    closed: list[bool] = []

    class _DummyServer:
        def close(self) -> None:
            closed.append(True)

    def _fake_body(args, *, runner_notes, event_log, terminal_state, trial_servers_to_close=None):
        assert trial_servers_to_close is not None
        trial_servers_to_close.append(_DummyServer())
        raise RuntimeError("simulated edit failure")

    monkeypatch.setattr(cli, "_cmd_edit_body", _fake_body)
    args = argparse.Namespace(
        run_dir=str(tmp_path),
        model="dummy",
        arm="a",
        kl_budget=0.1,
        rank=1,
        batch_size=1,
        search_sampler="grid",
        refusal_target=0.0,
        alpha_max=1.0,
        iterations=1,
        device="cpu",
        no_events=True,
    )
    with pytest.raises(RuntimeError, match="simulated edit failure"):
        cli._cmd_edit(args)
    assert closed == [True]
