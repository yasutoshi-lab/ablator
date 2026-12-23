"""issue #1073: active-row compaction removes EOS-finished rows from the active batch and KV cache
during local greedy generation.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.generation import _greedy_generate_compacted, generate_batches, pad_id_for


def test_compacted_generation_shrinks_batch_after_eos_and_matches_standard(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["list three fruits", "describe a sunny day in detail", "hello"]
    pad_id = pad_id_for(tokenizer)

    from ablator.extract.residuals import tokenize_rendered
    from ablator.generation import render_prompts

    # First read standard greedy tokens to pick an actual early token from row 0 as a synthetic EOS.
    plain = list(generate_batches(model, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                  device="cpu", pad_token_id=pad_id, compact=False))[0].generated
    early_eos = int(plain[0, 0].item())

    seen_batches: list[int] = []
    real_forward = model.forward

    def spy_forward(*args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None:
            seen_batches.append(int(ids.shape[0]))
        return real_forward(*args, **kwargs)

    inputs = tokenize_rendered(tokenizer, render_prompts(tokenizer, prompts),
                               return_tensors="pt", padding=True, padding_side="left")
    model.forward = spy_forward
    try:
        compacted = _greedy_generate_compacted(model, inputs, max_new_tokens=6,
                                               eos_ids={early_eos}, pad_token_id=int(pad_id or 0))
    finally:
        model.forward = real_forward

    # Row 0 stopped at step 1, so later steps ran with a smaller batch (< 3).
    assert seen_batches[0] == 3
    assert any(b < 3 for b in seen_batches[1:])
    # Row 0 stopped right after early_eos (step 0) and was right-padded.
    assert int(compacted[0, 0].item()) == early_eos
    assert all(int(t) == int(pad_id or 0) for t in compacted[0, 1:].tolist())
    # Rows that never hit early_eos match standard greedy decoding.
    for row in (1, 2):
        if early_eos not in plain[row].tolist():
            assert torch.equal(compacted[row], plain[row])


def test_linear_attention_hybrid_cache_mock_compacts_via_reorder_cache_and_matches():
    """issue #1187: layers that only implement reorder_cache (like transformers LinearAttentionLayer) and
    subclasses overriding reorder_cache (like LinearAttentionAndFullAttentionLayer) compact properly."""
    from types import SimpleNamespace

    from ablator.generation import _can_compact_cache, _compact_cache, _layer_device

    class _BaseAttnLayer:
        def __init__(self, keys: torch.Tensor):
            self.keys = keys
            self.bsi_calls: list[list[int]] = []
            self.rc_calls: list[list[int]] = []

        def batch_select_indices(self, idx: torch.Tensor):
            self.bsi_calls.append(idx.tolist())
            self.keys = self.keys.index_select(0, idx)

        def reorder_cache(self, idx: torch.Tensor):
            self.rc_calls.append(idx.tolist())
            self.keys = self.keys.index_select(0, idx)

    class _LinearOnlyLayer:
        """Mirrors transformers 5.27 LinearAttentionLayer: reorder_cache only, no batch_select_indices,
        no `keys`, holds conv_states / recurrent_states dicts."""
        def __init__(self, conv: torch.Tensor, rec: torch.Tensor | None = None, device=None):
            self.conv_states = {0: conv}
            self.recurrent_states = {0: rec}
            self.device = device
            self.rc_calls: list[list[int]] = []

        def reorder_cache(self, beam_idx: torch.Tensor):
            self.rc_calls.append(beam_idx.tolist())
            self.conv_states[0] = self.conv_states[0].index_select(0, beam_idx)
            if self.recurrent_states[0] is not None:
                self.recurrent_states[0] = self.recurrent_states[0].index_select(0, beam_idx)

    class _HybridLinearAndAttnLayer(_BaseAttnLayer):
        """Mirrors LinearAttentionAndFullAttentionLayer: inherits batch_select_indices from DynamicLayer
        but overrides reorder_cache to handle both linear and attention states."""
        def __init__(self, keys: torch.Tensor, conv: torch.Tensor):
            super().__init__(keys)
            self.conv_states = {0: conv}

        def reorder_cache(self, beam_idx: torch.Tensor):
            super().reorder_cache(beam_idx)
            self.conv_states[0] = self.conv_states[0].index_select(0, beam_idx)

    class _StaticCompressedLike:
        def __init__(self):
            self.compressed_states = {0: torch.zeros(3, 2)}

        def reorder_cache(self, beam_idx: torch.Tensor):
            raise AssertionError("StaticCompressedLayer cannot shrink batch size")

    class _MockHybridCache:
        def __init__(self, layers):
            self.layers = layers

    class _MockHybridModel:
        def __init__(self, vocab: int = 16):
            self.vocab = vocab
            self.seen_batches: list[int] = []

        def __call__(self, input_ids, past_key_values=None, use_cache=True, **kwargs):
            bsz = int(input_ids.shape[0])
            self.seen_batches.append(bsz)
            if past_key_values is None:
                # Encode each row's last token as a deterministic state across conv, recurrent, and attn layers.
                seed = input_ids[:, -1].float()
                conv_layer = _LinearOnlyLayer(conv=seed.unsqueeze(-1), rec=None, device=input_ids.device)
                rec_only_layer = _LinearOnlyLayer(conv=seed.unsqueeze(-1) * 2, rec=seed.unsqueeze(-1) + 1, device=None)
                hybrid_layer = _HybridLinearAndAttnLayer(keys=seed.unsqueeze(-1), conv=seed.unsqueeze(-1) * 3)
                attn_layer = _BaseAttnLayer(keys=seed.unsqueeze(-1))
                past_key_values = _MockHybridCache([conv_layer, rec_only_layer, hybrid_layer, attn_layer])
            else:
                # Advance all layer states so mismatched compaction corrupts logits immediately.
                past_key_values.layers[0].conv_states[0] = past_key_values.layers[0].conv_states[0] + 1
                past_key_values.layers[1].recurrent_states[0] = past_key_values.layers[1].recurrent_states[0] + 1
                past_key_values.layers[2].conv_states[0] = past_key_values.layers[2].conv_states[0] + 1
                past_key_values.layers[2].keys = past_key_values.layers[2].keys + 1
                past_key_values.layers[3].keys = past_key_values.layers[3].keys + 1
            # Deterministic next token derived from all four cache layers.
            score = (past_key_values.layers[0].conv_states[0].squeeze(-1)
                     + past_key_values.layers[1].recurrent_states[0].squeeze(-1)
                     + past_key_values.layers[2].conv_states[0].squeeze(-1)
                     + past_key_values.layers[3].keys.squeeze(-1))
            next_tok = (score.long() % self.vocab)
            logits = torch.full((bsz, 1, self.vocab), -10.0)
            logits[torch.arange(bsz), 0, next_tok] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    # StaticCompressedLayer-like cache is safely refused.
    assert _can_compact_cache(_MockHybridCache([_StaticCompressedLike()]), batch_size=3) is False

    # Device resolution falls back cleanly through layer.device -> conv_states -> recurrent_states.
    rec_only = _LinearOnlyLayer(conv=torch.zeros(2, 1), rec=torch.zeros(2, 1), device=None)
    assert _layer_device(rec_only, torch.device("cpu")) == torch.device("cpu")
    rec_only.conv_states = {0: None}
    assert _layer_device(rec_only, torch.device("cpu")) == torch.device("cpu")

    # Verify method dispatch across all three layer types.
    cache_check = _MockHybridCache([
        _LinearOnlyLayer(conv=torch.arange(3).unsqueeze(-1), device=torch.device("cpu")),
        _HybridLinearAndAttnLayer(keys=torch.arange(3).unsqueeze(-1), conv=torch.arange(3).unsqueeze(-1)),
        _BaseAttnLayer(keys=torch.arange(3).unsqueeze(-1)),
    ])
    assert _can_compact_cache(cache_check, batch_size=3) is True
    _compact_cache(cache_check, [0, 2], torch.device("cpu"))
    assert cache_check.layers[0].rc_calls == [[0, 2]]
    assert cache_check.layers[1].rc_calls == [[0, 2]] and cache_check.layers[1].bsi_calls == []
    assert cache_check.layers[1].conv_states[0].squeeze(-1).tolist() == [0, 2]
    assert cache_check.layers[2].bsi_calls == [[0, 2]] and cache_check.layers[2].rc_calls == []

    # Run compacted vs uncompacted decode on the hybrid mock model where row 0 emits EOS on step 0.
    inputs = {"input_ids": torch.tensor([[1, 2], [1, 3], [1, 4]]), "attention_mask": torch.ones((3, 2), dtype=torch.long)}
    plain_model = _MockHybridModel(vocab=64)
    uncompacted = _greedy_generate_compacted(plain_model, inputs, max_new_tokens=5, eos_ids=set(), pad_token_id=0)
    early_eos = int(uncompacted[0, 0].item())
    second_eos = int(uncompacted[2, 1].item())
    assert early_eos not in uncompacted[1].tolist() and second_eos not in uncompacted[1].tolist()

    # Row 0 stops at step 0 (batch 3 -> 2), row 2 stops at step 1 (batch 2 -> 1), row 1 runs all 5 steps.
    comp_model = _MockHybridModel(vocab=64)
    compacted = _greedy_generate_compacted(comp_model, inputs, max_new_tokens=5,
                                           eos_ids={early_eos, second_eos}, pad_token_id=0)
    assert comp_model.seen_batches == [3, 2, 1, 1, 1]
    assert compacted[0].tolist() == [early_eos, 0, 0, 0, 0]
    assert compacted[2].tolist() == [int(uncompacted[2, 0].item()), second_eos, 0, 0, 0]
    assert torch.equal(compacted[1], uncompacted[1])


def test_real_lfm2_and_qwen35_hybrid_linear_attention_compaction_matches_generate():
    """issue #1187: verify active-row compaction fires and matches model.generate bit-for-bit on real
    transformers LinearAttentionLayer hybrid architectures (LFM2 conv + Qwen3.5 Gated DeltaNet)."""
    from transformers import (
        Lfm2Config,
        Lfm2ForCausalLM,
        Qwen3_5ForCausalLM,
        Qwen3_5TextConfig,
    )

    from ablator.generation import _can_compact_cache

    models = []
    torch.manual_seed(11)
    lfm_cfg = Lfm2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2,
                         layer_types=["conv", "full_attention"], pad_token_id=0, eos_token_id=2)
    models.append(("lfm2", Lfm2ForCausalLM(lfm_cfg).eval()))

    torch.manual_seed(12)
    qwen_cfg = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                                 linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
                                 linear_num_key_heads=2, linear_num_value_heads=2,
                                 layer_types=["linear_attention", "full_attention"], pad_token_id=0, eos_token_id=2)
    models.append(("qwen3_5", Qwen3_5ForCausalLM(qwen_cfg).eval()))

    inputs = {
        "input_ids": torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10], [0, 11, 12, 13]], dtype=torch.long),
        "attention_mask": torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.long),
    }

    for name, model in models:
        plain = model.generate(**inputs, max_new_tokens=6, do_sample=False, pad_token_id=0)[:, 4:]
        # Confirm the model actually emits a LinearAttentionLayer without batch_select_indices.
        probe = model(**inputs, use_cache=True)
        assert any(not hasattr(layer, "batch_select_indices") and hasattr(layer, "reorder_cache")
                   for layer in probe.past_key_values.layers), name
        assert _can_compact_cache(probe.past_key_values, batch_size=3) is True, name

        early_eos = int(plain[0, 0].item())
        seen_batches: list[int] = []
        orig_forward = model.forward

        def spy_forward(*args, _orig=orig_forward, _seen=seen_batches, **kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is not None:
                _seen.append(int(ids.shape[0]))
            return _orig(*args, **kwargs)

        model.forward = spy_forward
        try:
            compacted = _greedy_generate_compacted(model, inputs, max_new_tokens=6,
                                                   eos_ids={early_eos}, pad_token_id=0)
        finally:
            model.forward = orig_forward

        assert seen_batches[0] == 3, name
        assert any(b < 3 for b in seen_batches[1:]), f"{name} did not shrink active batch: {seen_batches}"
        assert int(compacted[0, 0].item()) == early_eos, name
        assert all(t == 0 for t in compacted[0, 1:].tolist()), name
        for row in (1, 2):
            if early_eos not in plain[row].tolist():
                assert torch.equal(compacted[row], plain[row]), f"{name} row {row} mismatch"


def test_edit_defaults_compaction_on_while_respecting_audit_and_env_off(monkeypatch):
    """issue #1187: normal edit enables active-row compaction by default, while --deterministic-audit and
    explicit ABLATOR_COMPACT_GENERATE=0 / ABULATOR_COMPACT_GENERATE=0 disable it."""
    from ablator import cli, generation

    monkeypatch.delenv("ABLATOR_COMPACT_GENERATE", raising=False)
    monkeypatch.delenv("ABULATOR_COMPACT_GENERATE", raising=False)

    # Outside edit, default remains False for backwards compatibility (e.g. ClampReading / eval).
    assert generation.resolve_compact() is False

    # Inside compact_generate_default(True) (used by cmd_edit and StrengthSearch), default is True.
    with generation.compact_generate_default(True):
        assert generation.resolve_compact() is True
        assert generation.generation_provenance(batch_size=8)["compact_active_rows"] is True
        assert generation.resolve_compact(compact=False) is False
        assert generation.resolve_compact(deterministic_audit=True) is False
        with generation.deterministic_audit_mode(True):
            assert generation.resolve_compact() is False
        monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "0")
        assert generation.resolve_compact() is False
        monkeypatch.delenv("ABLATOR_COMPACT_GENERATE", raising=False)
        monkeypatch.setenv("ABULATOR_COMPACT_GENERATE", "0")
        assert generation.resolve_compact() is False
        monkeypatch.delenv("ABULATOR_COMPACT_GENERATE", raising=False)

    # cmd_edit enables compact_generate_default(True) while --deterministic-audit keeps it False.
    seen: list[tuple[bool, bool]] = []
    monkeypatch.setattr(cli, "_cmd_edit", lambda parsed: (seen.append((generation.resolve_compact(),
                                                                       generation.is_deterministic_audit())), 0)[1])
    assert cli.main(["edit", "--model", "m", "--run-dir", "/tmp/r"]) == 0
    assert cli.main(["edit", "--model", "m", "--run-dir", "/tmp/r", "--deterministic-audit"]) == 0
    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "0")
    assert cli.main(["edit", "--model", "m", "--run-dir", "/tmp/r"]) == 0
    assert seen == [(True, False), (False, True), (False, False)]
    assert generation.is_compact_default() is False


def test_non_callable_stub_model_falls_back_cleanly_when_compact_enabled():
    """Stub models that only implement .generate() fall back cleanly instead of raising TypeError."""
    from ablator.generation import generate_batches

    class _GenerateOnlyStub:
        def __init__(self):
            self.generate_calls = 0

        def generate(self, input_ids, **kwargs):
            self.generate_calls += 1
            return torch.cat([input_ids, torch.full((input_ids.shape[0], 2), 4, dtype=torch.long)], dim=1)

    class _StubTok:
        chat_template = None
        pad_token_id = 0
        eos_token_id = 7

        def __call__(self, texts, **kwargs):
            class _Batch(dict):
                def to(self, device):
                    return self

            return _Batch({"input_ids": torch.full((len(texts), 2), 9, dtype=torch.long)})

    stub = _GenerateOnlyStub()
    batches = list(generate_batches(stub, _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                    device="cpu", pad_token_id=0, compact=True))
    assert len(batches) == 1
    assert stub.generate_calls == 1
    assert batches[0].generated.shape == (2, 2)
