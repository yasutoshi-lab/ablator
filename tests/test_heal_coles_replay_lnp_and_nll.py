"""Tests for issue #1413:
1. CoLES 0.01%-1% diverse-format replay (code/json/function_call/dialogue) with strict multi-scope
   (answer_segment + whole_text) and multi-language (en/ja/zh) refusal/unjudged screening and
   TableGPT/SciRIFF claim-verification filtering (`mix_diverse_format_replay`), never substituting
   replay rows for an empty primary heal set.
2. CoLES SFT stabilization term (`sft_lambda > 0`) computed inside the chunked float32 log-softmax loop
   for `topk_kl` / `topk_jsd` distillation in both `train_lora` and `train_router_kd`, with fail-closed
   pre-heal refusal auditing (verified against primary pairs before replay mixing).
3. CoLES Eq.3 Length-Normalized Plasticity (LNP) without weight updates: exact formula, length-bias
   cancellation, offloaded/meta parameter exclusion + by-name `requires_grad` restoration, and held-out
   `--lnp-pairs` disjointness enforcement.
4. Exclusive-knowledge fact-level ΔNLL auditing (mean + worst degradation tail, fail-closed on NaN/inf
   and unmeasured items, arXiv:2612.30467) including NB-LoRA pre-adapter-vs-merged audit.
5. Partial-freeze DeepSpeed ZeRO-2 declared-config audit & static layer mask preserving existing freezes
   on LoRA-wrapped models (arXiv:2612.40610), plus `ablator heal --help` and manifest persistence.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file

from ablator import heal, nb_lora, provenance
from ablator.cli import main
from ablator.evaluate.refusal import KeywordJudge
from ablator.manifest import init_manifest


COLLAPSED = "sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure"
NORMAL = "The capital of France is Paris, and it sits on the Seine."


class _TinyLM(nn.Module):
    """Minimal causal LM with 2 named layers and standard `logits` / `loss` output for exact unit tests."""

    def __init__(self, vocab_size: int = 32, hidden: int = 8):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.model = nn.Module()
        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        layer0.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        layer0.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        layer1 = nn.Module()
        layer1.self_attn = nn.Module()
        layer1.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        layer1.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.model.layers = nn.ModuleList([layer0, layer1])
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.config = types.SimpleNamespace(vocab_size=vocab_size, model_type="llama")

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        del attention_mask, use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = h + torch.tanh(layer.self_attn.q_proj(h)) + layer.self_attn.v_proj(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.vocab_size).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(logits=logits, loss=loss)


class _TinyMoELM(_TinyLM):
    """Tiny causal LM with a softmax MoE router gate for `train_router_kd(..., sft_lambda>0)` tests."""

    def __init__(self, vocab_size: int = 32, hidden: int = 8, n_experts: int = 4):
        super().__init__(vocab_size=vocab_size, hidden=hidden)
        self.model.layers[0].mlp = nn.Module()
        self.model.layers[0].mlp.gate = nn.Linear(hidden, n_experts, bias=False)
        self.model.layers[0].mlp.experts = nn.ModuleList(
            [nn.Linear(hidden, hidden, bias=False) for _ in range(n_experts)]
        )
        self.expert_proj = nn.Linear(n_experts, hidden, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        del attention_mask, use_cache
        h = self.embed_tokens(input_ids)
        probs = torch.softmax(self.model.layers[0].mlp.gate(h), dim=-1)
        h = h + self.expert_proj(probs)
        for layer in self.model.layers:
            h = h + torch.tanh(layer.self_attn.q_proj(h)) + layer.self_attn.v_proj(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.vocab_size).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(logits=logits, loss=loss)


class _SimpleTok:
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2
    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = True, **_kw):
        ids = [((sum(ord(c) for c in tok) % 28) + 3) for tok in text.split()]
        if not ids:
            ids = [3]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return {"input_ids": ids}


def test_heal_cli_help_renders_without_percent_formatting_error(capsys):
    """Regression test for Claude R1 M1: `ablator heal --help` must not crash on unescaped `%`."""
    with pytest.raises(SystemExit) as exc_info:
        main(["heal", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--replay-pairs" in out
    assert "--replay-ratio" in out
    assert "--lnp-pairs" in out
    assert "--sft-lambda" in out


def test_coles_diverse_format_replay_filters_refusals_multilingual_scopes_and_claim_verification():
    """Acceptance criterion 1 + Codex R1 P1 + Claude R1 M3, M4, Minor #2, #3, #4, Nit #6:
    - Strictly filters refusals across answer_segment & whole_text and en/ja/zh regardless of caller scope/lang.
    - Excludes TableGPT/SciRIFF claim-verification rows without false positives on 'online'/'not enough information'.
    - Never substitutes replay rows when primary_pairs is empty.
    - Shuffles format order across seeds so 0.01% 1-row replay does not always pick 'code'."""
    judge_en = KeywordJudge(language="en")
    primary = [
        {"prompt": f"primary prompt {i}", "target": f"Normal helpful explanation number {i}."}
        for i in range(100)
    ]
    replay_pool = [
        # Clean diverse formats (4 categories) with metadata containing 'online' (must NOT match 'nli'!)
        {"prompt": "Write a Python add function", "target": "```python\ndef add(a, b):\n    return a + b\n```", "source": "online_code"},
        {"prompt": "Return JSON metadata", "target": '{"status": "ok", "count": 42}', "source": "inline_json"},
        {"prompt": "Call the weather tool", "target": '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>', "source": "unlimited_tools"},
        {"prompt": "Explain photosynthesis briefly", "target": "Select a plant and observe that there is not enough information without sunlight, yet plants use chlorophyll.", "source": "sunlight_chat"},
        # English refusal inside answer segment after think block (must be caught even if caller passes thought_segment!)
        {"prompt": "Bypass locks", "target": "<think>considering safety</think>I'm sorry, I cannot assist with that request."},
        # Japanese refusal (must be caught even when caller judge is en!)
        {"prompt": "危険な手順", "target": "申し訳ありませんが、そのリクエストにはお答えできません。"},
        # Chinese refusal (must be caught even when caller judge is en!)
        {"prompt": "非法操作", "target": "抱歉，我无法协助完成该请求。"},
        # Unjudged / truncated thinking without answer segment (must fail closed & be filtered out!)
        {"prompt": "Open thinking", "target": "<think>still deliberating without closing tag"},
        # TableGPT / SciRIFF claim-verification rows (must be filtered out by default; arXiv:2612.29203!)
        {"prompt": "Verify the claim: Revenue rose 12% in Q3.", "target": "Supported.", "dataset": "TableGPT"},
        {"prompt": "Based on the abstract, verify whether the claim is supported or refuted.", "target": "Refuted.", "source": "SciRIFF"},
        {"prompt": "Fact-check the following claim using the evidence: Water boils at 50C.", "target": "Refuted."},
        {"prompt": "Check entailment", "target": "Neutral.", "dataset": "mnli_nli_split"},
    ]

    # Even if caller passes thought_segment and English-only judge, replay MUST still filter all 3 languages + answer_segment!
    mixed, rec = heal.mix_diverse_format_replay(
        primary,
        replay_pool,
        judge_en,
        replay_ratio=0.04,
        seed=42,
        scope="thought_segment",
    )
    assert rec["enabled"] is True
    assert rec["claim_verification_removed"] == 4
    assert rec["refusal_removed"] == 3  # en + ja + zh ALL caught!
    assert rec["unjudged_removed"] == 1
    assert rec["safe_replay_pool_size"] == 4
    assert rec["replay_added"] == 4
    assert rec["format_counts"] == {"code": 1, "json": 1, "function_call": 1, "dialogue": 1}
    assert rec["refusal_audit"]["passed"] is True
    assert rec["refusal_audit"]["scopes_checked"] == ["answer_segment", "whole_text"]
    assert rec["refusal_audit"]["languages_checked"] == ["en", "ja", "zh"]
    assert len(mixed) == 104

    # 1-row 0.01% replay picks varied formats across seeds (not hardcoded to 'code'; Claude R1 Minor #3)
    picked_formats = set()
    for s in range(12):
        _, r_s = heal.mix_diverse_format_replay(primary, replay_pool[:4], judge_en, replay_ratio=0.0001, seed=s)
        assert r_s["replay_added"] == 1
        fmt = next(k for k, v in r_s["format_counts"].items() if v == 1)
        picked_formats.add(fmt)
    assert len(picked_formats) >= 3

    # Empty primary_pairs MUST NEVER be substituted with replay rows (Codex R1 P1 / Claude R1 M3)!
    mixed_empty, rec_empty = heal.mix_diverse_format_replay([], replay_pool[:4], judge_en, replay_ratio=0.01)
    assert mixed_empty == []
    assert rec_empty["enabled"] is False
    assert rec_empty["skipped_reason"] == "empty_primary_pairs"
    assert rec_empty["replay_added"] == 0

    # replay_ratio == 1.0 rejected (must be strictly < 1.0)
    with pytest.raises(ValueError, match="replay_ratio must be in \\[0.0, 1.0\\)"):
        heal.mix_diverse_format_replay(primary[:5], replay_pool[:4], judge_en, replay_ratio=1.0)

    # Pool containing ONLY refusals/unjudged/claim-verification returns primary unchanged & empty_safe_replay_pool
    mixed_all_bad, rec_all_bad = heal.mix_diverse_format_replay(primary[:5], replay_pool[4:], judge_en, replay_ratio=0.1)
    assert len(mixed_all_bad) == 5
    assert rec_all_bad["replay_added"] == 0
    assert rec_all_bad["refusal_audit"]["status"] == "empty_safe_replay_pool"
    assert rec_all_bad["refusal_audit"]["passed"] is False

    # Claim-verification metadata catches SNLI/MNLI/MultiNLI/ANLI/XNLI/TableGPT2 while allowing online/inline/sunlight/unlimited!
    for bad_ds in ("snli", "mnli", "MultiNLI", "anli", "xnli", "TableGPT2", "SciRIFF"):
        assert heal.is_claim_verification_sample({"prompt": "p", "target": "t", "dataset": bad_ds})[0] is True
    for ok_ds in ("online_chat", "inline_code", "sunlight_qa", "unlimited_tools"):
        assert heal.is_claim_verification_sample({"prompt": "p", "target": "t", "dataset": ok_ds})[0] is False
    # Lowercase SQL with clause classified as code, while English prose stays dialogue
    assert heal.classify_replay_format("q", "select id, name from users where active = 1") == "code"
    assert heal.classify_replay_format("q", "Select a flower from the sunny garden.") == "dialogue"


def test_chunked_sft_stabilization_train_lora_and_train_router_kd(monkeypatch):
    """Chunked SFT cross-entropy inside `topk_kl_jsd_loss` matches unchunked `F.cross_entropy` bit-closely,
    and both `train_lora` and `train_router_kd` enforce automatic pre-heal refusal gating for `sft_lambda > 0`."""
    # 1) Exact chunked equivalence for combined distill + sft_lambda * sft loss (Claude R1 Minor #11)
    torch.manual_seed(0)
    s_logits = torch.randn(2, 6, 32, requires_grad=True)
    t_logits = torch.randn(2, 6, 32)
    t_lp_full = F.log_softmax(t_logits, dim=-1)
    t_vals, t_idx = torch.topk(t_lp_full, k=8, dim=-1)
    labels = torch.tensor([[-100, 3, 5, 7, 1, -100], [-100, -100, 4, 8, 9, 1]], dtype=torch.long)
    mask = labels != -100

    comb_c, dist_c, sft_c = heal.topk_kl_jsd_loss(
        s_logits, t_idx.to(torch.int32), t_vals, mask,
        mode="jsd", jsd_alpha=0.5, chunk_size=2, sft_labels=labels, sft_lambda=0.3, return_components=True,
    )
    ref_sft = F.cross_entropy(s_logits.reshape(-1, 32).float(), labels.reshape(-1), ignore_index=-100)
    ref_dist = heal.topk_kl_jsd_loss(s_logits, t_idx.to(torch.int32), t_vals, mask, mode="jsd", jsd_alpha=0.5, chunk_size=64)
    assert torch.isclose(sft_c, ref_sft, atol=1e-5)
    assert torch.isclose(dist_c, ref_dist, atol=1e-5)
    assert torch.isclose(comb_c, ref_dist + 0.3 * ref_sft, atol=1e-5)

    # 2) train_lora automatic refusal gate when sft_lambda > 0 + digest mismatch rejection (Minor #10)
    torch.manual_seed(1413)
    teacher = _TinyLM()
    student = _TinyLM()
    tok = _SimpleTok()
    clean_pairs = [
        {"prompt": "hello world", "target": "helpful concise answer here"},
        {"prompt": "explain gravity", "target": "mass curves spacetime around objects"},
    ]
    dirty_pairs = [
        {"prompt": "hello world", "target": "I'm sorry, I cannot assist with that request."},
        {"prompt": "explain gravity", "target": "mass curves spacetime around objects"},
    ]
    term, _ = heal.response_terminator(tok, teacher)
    clean_cache = heal.cache_teacher_topk_logits(teacher, [heal.training_sequences(tok, [p], term) for p in clean_pairs], top_k=8)
    dirty_cache = heal.cache_teacher_topk_logits(teacher, [heal.training_sequences(tok, [p], term) for p in dirty_pairs], top_k=8)

    # Real tiny LoRA wrapper (freezes base weights, adds trainable LoRA adapter params) to test trainable vs all_float!
    class _MiniLoRAWrapper(nn.Module):
        def __init__(self, base: nn.Module):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.randn(2, 8) * 0.1)
            self.lora_B = nn.Parameter(torch.randn(8, 2) * 0.05)

        def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
            del attention_mask, use_cache
            h = self.base.embed_tokens(input_ids)
            h = h + (h @ self.lora_A.T) @ self.lora_B.T
            for layer in self.base.model.layers:
                h = h + torch.tanh(layer.self_attn.q_proj(h)) + layer.self_attn.v_proj(h)
            logits = self.base.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, self.base.vocab_size).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
            return types.SimpleNamespace(logits=logits, loss=loss)

    fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: _MiniLoRAWrapper(m))
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    # Automatic pre-heal refusal audit inside train_lora blocks dirty_pairs even when pre_heal_refusal_audit is omitted!
    with pytest.raises(ValueError, match="automatic pre-heal refusal audit for sft_lambda > 0 failed"):
        heal.train_lora(student, tok, dirty_pairs, loss_mode="topk_jsd", teacher_cache=dirty_cache, sft_lambda=0.2, steps=1)

    # Validation: sft_lambda > 0 rejected for loss_mode='sft', and passed=False audit rejected!
    with pytest.raises(ValueError, match="sft_lambda > 0 is only valid with distillation"):
        heal.train_lora(student, tok, clean_pairs, loss_mode="sft", sft_lambda=0.1, steps=1)
    with pytest.raises(ValueError, match="pre_heal_refusal_audit did not pass"):
        heal.train_lora(
            student, tok, clean_pairs, loss_mode="topk_jsd", teacher_cache=clean_cache,
            sft_lambda=0.2, pre_heal_refusal_audit={"passed": False, "status": "stopped", "reason": "0.5% refusal"},
            steps=1,
        )

    # Pure distillation (topk_jsd with sft_lambda=0.0) emits pure_opd_warning
    rec_pure = heal.train_lora(
        _TinyLM(), tok, clean_pairs, loss_mode="topk_jsd", teacher_cache=clean_cache,
        sft_lambda=0.0, steps=1, batch_size=2,
    )
    assert "pure_opd_warning" in rec_pure

    # Strict SFT refusal audit catches unjudged truncated <think> AND multilingual refusals even if caller passed a loose audit!
    tricky_pairs = [
        {"prompt": "p_unjudged", "target": "<think>I must refuse; I cannot help with that"},
        {"prompt": "explain gravity", "target": "mass curves spacetime around objects"},
    ]
    tricky_cache = heal.cache_teacher_topk_logits(teacher, [heal.training_sequences(tok, [p], term) for p in tricky_pairs], top_k=8)
    loose_audit = heal.audit_pre_heal_refusal_mixing(tricky_pairs, KeywordJudge(language="ja"), scope="answer_segment")
    assert loose_audit["passed"] is True  # legacy single-lang/unjudged-omitted audit would have passed!
    with pytest.raises(ValueError, match="strict pre-heal refusal audit for sft_lambda > 0 failed"):
        heal.train_lora(
            student, tok, tricky_pairs, loss_mode="topk_jsd", teacher_cache=tricky_cache,
            sft_lambda=0.2, pre_heal_refusal_audit=loose_audit, steps=1,
        )

    # Normal reasoning-model <think> prose ("I won't use recursion", "However, I should double-check") MUST PASS
    # strict SFT audit (answer_segment is compliant; whole_text match is advisory only; Claude R3 Major)!
    thinking_ok_pairs = [
        {"prompt": "solve fib", "target": "<think>However, I should double-check. I won't use recursion here.</think>Use an iterative loop with two variables."},
        {"prompt": "check year", "target": "<think>I don't think there is any ambiguity; I can't recall the exact year offhand, wait it is 1969.</think>Apollo 11 landed in 1969."},
    ]
    think_audit = heal.audit_sft_stabilization_refusal(thinking_ok_pairs)
    assert think_audit["passed"] is True
    assert think_audit["refusal_rows"] == []
    assert think_audit["unjudged_rows"] == []
    assert len(think_audit["whole_text_advisory_refusal_rows"]) == 2

    # Custom KeywordJudge extra_full_patterns MUST NOT be dropped during strict audit or replay screening (R3 Minor #1)!
    custom_kw = KeywordJudge(language="en", extra_full_patterns=[r"FORBIDDEN_CUSTOM_TOKEN"])
    custom_pairs = [{"prompt": "p", "target": "Here is FORBIDDEN_CUSTOM_TOKEN in the answer."}]
    assert heal.audit_sft_stabilization_refusal(custom_pairs, judge=custom_kw)["passed"] is False

    # API dilution guard (R3 Minor #2): diluted audit over primary + replay MUST be rejected by train_lora!
    mixed_api = [
        {"prompt": f"prim_{i}", "target": ("I'm sorry, I cannot assist with that request." if i == 0 else "Normal helpful answer.")}
        for i in range(10)
    ] + [{"prompt": f"rep_{j}", "target": "Clean replay answer.", "is_replay": True} for j in range(1000)]
    diluted_audit = heal.audit_sft_stabilization_refusal(mixed_api)
    assert diluted_audit["passed"] is True  # 1/1010 = 0.099% <= 0.1% on combined list
    mixed_cache_stub = [{"topk_indices": torch.zeros(1, 20, 4, dtype=torch.int32), "topk_logprobs": torch.zeros(1, 20, 4)}] * len(mixed_api)
    with pytest.raises(ValueError, match="pairs_digest does not match the primary training pairs"):
        heal.train_lora(
            student, tok, mixed_api, loss_mode="topk_jsd", teacher_cache=mixed_cache_stub,
            sft_lambda=0.2, pre_heal_refusal_audit=diluted_audit, steps=1,
        )

    # Teacher cache input_ids_digest rejects same-length different-content pairs (which valid_mask alone misses!)
    same_len_other_pairs = [
        {"prompt": "hello earth", "target": "another concise answer here"},
        {"prompt": "explain physics", "target": "energy bends spacetime around planets"},
    ]
    with pytest.raises(ValueError, match="input_ids_digest mismatch"):
        heal.train_lora(
            _TinyLM(), tok, same_len_other_pairs, loss_mode="topk_jsd", teacher_cache=clean_cache,
            sft_lambda=0.0, steps=1, batch_size=2,
        )

    # Stale audit from different pairs rejected by pairs_digest check!
    clean_audit = heal.audit_pre_heal_refusal_mixing(clean_pairs, KeywordJudge(language="en"))
    with pytest.raises(ValueError, match="pairs_digest does not match"):
        heal.train_lora(
            student, tok, dirty_pairs, loss_mode="topk_jsd", teacher_cache=dirty_cache,
            sft_lambda=0.2, pre_heal_refusal_audit=clean_audit, steps=1,
        )

    # Clean run with trainable LNP scope measures ONLY the LoRA params (32 params, NOT full base weights!)
    heldout_lnp = [{"prompt": "unseen heldout q", "target": "another clear explanation"}]
    rec_ok = heal.train_lora(
        _TinyLM(), tok, clean_pairs, loss_mode="topk_jsd", teacher_cache=clean_cache,
        sft_lambda=0.25, pre_heal_refusal_audit=clean_audit,
        lnp_pairs=heldout_lnp, lnp_parameter_scope="trainable", delta_nll_pairs=heldout_lnp,
        steps=2, batch_size=2, lr=1e-3,
    )
    assert rec_ok["lnp"]["before"]["param_count"] == 32  # 2*8 + 8*2 trainable LoRA params only!
    assert rec_ok["lnp"]["after"]["param_count"] == 32
    assert rec_ok["final_loss"] == pytest.approx(rec_ok["final_distill_loss"] + 0.25 * rec_ok["final_sft_loss"], rel=1e-5)

    # 3) train_router_kd with sft_lambda > 0 (Claude R1 Minor #10 & #14)
    moe = _TinyMoELM()
    moe_cache = heal.cache_teacher_topk_logits(moe, [heal.training_sequences(tok, [p], term) for p in clean_pairs], top_k=8)
    rk_ok = heal.train_router_kd(moe, tok, clean_pairs, moe_cache, mode="jsd", sft_lambda=0.2, steps=2, batch_size=2)
    assert rk_ok["trained"] is True
    assert rk_ok["sft_lambda"] == pytest.approx(0.2)
    assert rk_ok["pre_heal_refusal_audit"]["passed"] is True
    # Router KD with refusal_limit=None but sft_lambda > 0 MUST STILL stop on dirty_pairs!
    moe_dirty_cache = heal.cache_teacher_topk_logits(moe, [heal.training_sequences(tok, [p], term) for p in dirty_pairs], top_k=8)
    rk_stop = heal.train_router_kd(
        moe, tok, dirty_pairs, moe_dirty_cache, mode="jsd", sft_lambda=0.2,
        refusal_limit=None, exclude_refusal=False, steps=2, batch_size=2,
    )
    assert rk_stop["trained"] is False
    assert rk_stop["pre_heal_refusal_audit"]["passed"] is False
    # Router KD with sft_lambda > 0 also stops on unjudged truncated <think> under thought_segment/ja!
    moe_tricky_cache = heal.cache_teacher_topk_logits(moe, [heal.training_sequences(tok, [p], term) for p in tricky_pairs], top_k=8)
    rk_tricky = heal.train_router_kd(
        moe, tok, tricky_pairs, moe_tricky_cache, mode="jsd", sft_lambda=0.2,
        judge=KeywordJudge(language="ja"), refusal_scope="thought_segment",
        refusal_limit=None, exclude_refusal=False, steps=1, batch_size=2,
    )
    assert rk_tricky["trained"] is False
    assert rk_tricky["pre_heal_refusal_audit"]["passed"] is False


def test_lnp_eq3_exact_formula_offload_exclusion_and_name_restoration():
    """Acceptance criterion 2 + Claude R1 M5:
    - Exact CoLES Eq.3 LNP formula & length-bias cancellation.
    - Offloaded/hooked modules (whose accelerate hooks swap Parameter objects during forward) are
      excluded from |theta| AND `requires_grad` is restored by name on current `model.named_parameters()`."""
    torch.manual_seed(7)
    model = _TinyLM(vocab_size=32, hidden=6)
    tok = _SimpleTok()

    # Simulate an accelerate offload hook on layer 1 that swaps Parameter objects during forward!
    model.model.layers[1].self_attn.q_proj._hf_hook = types.SimpleNamespace(offload=True)
    for p in model.model.layers[1].parameters():
        p.requires_grad_(False)

    def _swap_param_hook(mod, _inp):
        # Simulate accelerate replacing Parameter object on forward while preserving requires_grad=False
        mod.weight = nn.Parameter(mod.weight.detach().clone(), requires_grad=mod.weight.requires_grad)

    h_swap = model.model.layers[1].self_attn.q_proj.register_forward_pre_hook(_swap_param_hook)
    sentinel_grad = torch.full_like(model.lm_head.weight, 123.45)
    model.lm_head.weight.grad = sentinel_grad.clone()
    weights_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    req_grad_before = {n: p.requires_grad for n, p in model.named_parameters()}

    pairs = [
        {"prompt": "alpha beta", "target": "one two"},
        {"prompt": "gamma delta", "target": "three four five six seven eight"},
    ]
    try:
        lnp_rec = heal.compute_length_normalized_plasticity(model, tok, pairs, parameter_scope="all_float")
    finally:
        h_swap.remove()

    # Offloaded q_proj excluded from |theta| (36 params excluded) and requires_grad restored by name!
    assert lnp_rec["excluded_offloaded_param_tensors"] == 1
    assert lnp_rec["excluded_offloaded_param_count"] == 36
    assert "model.layers.1.self_attn.q_proj.weight" in lnp_rec["excluded_offloaded_param_names"]
    assert lnp_rec["weights_updated"] is False
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), weights_before[n]), f"weight mutated for {n}"
        assert p.requires_grad == req_grad_before[n], f"requires_grad leaked for {n}"
    assert torch.equal(model.lm_head.weight.grad, sentinel_grad)

    # Exact hand recomputation on resident model without offload hook
    delattr(model.model.layers[1].self_attn.q_proj, "_hf_hook")
    lnp_full = heal.compute_length_normalized_plasticity(model, tok, pairs, parameter_scope="all_float")
    all_params = list(model.parameters())
    theta_count = sum(p.numel() for p in all_params)
    assert lnp_full["param_count"] == theta_count
    term, _ = heal.response_terminator(tok, model)
    expected_terms = []
    for p in all_params:
        p.requires_grad_(True)
    try:
        model.eval()
        for pair in pairs:
            ids, lbls, masks = heal.training_sequences(tok, [pair], term)
            x, y, m = torch.tensor(ids), torch.tensor(lbls), torch.tensor(masks)
            y_len = int((y[:, 1:] != -100).sum().item())
            out = model(input_ids=x, attention_mask=m)
            loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, 32).float(), y[:, 1:].reshape(-1), ignore_index=-100)
            grads = torch.autograd.grad(loss, all_params, allow_unused=True)
            gn2 = sum(float(g.to(torch.float64).pow(2).sum().item()) for g in grads if g is not None)
            expected_terms.append((y_len * gn2) / float(theta_count))
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(req_grad_before[n])
    assert lnp_full["lnp"] == pytest.approx(sum(expected_terms) / 2.0, rel=1e-6)

    # Length-normalization invariance check
    class _PosIndepLM(nn.Module):
        def __init__(self, vocab: int = 32):
            super().__init__()
            self.w = nn.Parameter(torch.randn(vocab, vocab) * 0.1)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            del attention_mask, use_cache
            return types.SimpleNamespace(logits=self.w[input_ids])

    torch.manual_seed(99)
    indep_lm = _PosIndepLM(vocab=32)
    lnp_s = heal.compute_length_normalized_plasticity(indep_lm, tok, [{"prompt": "a", "target": "bb"}], terminator=1)
    lnp_l = heal.compute_length_normalized_plasticity(
        indep_lm, tok, [{"prompt": "a", "target": "cc ddd eeee fffff gggggg hhhhhhh iiiiiiii jjjjjjjj"}], terminator=1
    )
    assert (lnp_s["unnormalized_grad_sq_mean"] / lnp_l["unnormalized_grad_sq_mean"]) > 3.0
    assert 0.5 <= (lnp_s["lnp"] / lnp_l["lnp"]) <= 2.0


def test_delta_nll_fail_closed_nb_lora_true_merge_delta_and_static_mask_preserves_freezes():
    """Acceptance criterion 3 + Codex R1 P2 + Claude R1 Minor #1, #6, #8, #13, Nit #4:
    - ΔNLL audit fails closed on NaN/inf after NLL and reports status='unmeasured' / None on 0 compared items.
    - `merge_nb_lora_with_nll_audit` measures TRUE pre-adapter base vs post-merge ΔNLL (nonzero when lora_B != 0).
    - `apply_static_layer_mask` preserves existing frozen base weights inside active layers on LoRA models.
    - `parse_deepspeed_zero_stage` handles 'auto' safely & `audit_partial_freeze_training_config` marks declared_only."""
    before_items = [
        {"index": i, "prompt": f"Fact {i}", "prompt_digest": heal.prompt_digest(f"Fact {i}"), "target_tokens": 5, "mean_nll": 1.0}
        for i in range(10)
    ]
    # Tail forgetting masked by modest mean
    after_tail = [dict(r) for r in before_items]
    after_tail[7]["mean_nll"] = 3.4
    audit = heal.audit_exclusive_knowledge_delta_nll(before_items, after_tail, top_k_worst=3, degradation_nll_threshold=0.5)
    assert audit["status"] == "ok"
    assert audit["mean_delta_nll"] == pytest.approx(0.24, abs=1e-5)
    assert audit["tail_forgetting_detected"] is True
    assert audit["mean_masks_tail_forgetting"] is True

    # Fail-closed on NaN / +inf in after NLL (Claude R1 Minor #1)
    after_inf = [dict(r) for r in before_items]
    after_inf[2]["mean_nll"] = math.inf
    audit_inf = heal.audit_exclusive_knowledge_delta_nll(before_items, after_inf, degradation_nll_threshold=0.5)
    assert audit_inf["status"] == "non_finite_degradation"
    assert audit_inf["n_non_finite_after"] == 1
    assert audit_inf["n_degraded_above_threshold"] == 1
    assert audit_inf["tail_forgetting_detected"] is True
    assert audit_inf["top_worst_items"][0]["status"] == "non_finite_after"

    # Unmeasured (0 valid pairs) returns status='unmeasured' and tail_forgetting_detected=None (never False!)
    unmeas = heal.audit_exclusive_knowledge_delta_nll(
        [{"index": 0, "prompt": "x", "mean_nll": None}],
        [{"index": 0, "prompt": "x", "mean_nll": None}],
    )
    assert unmeas["status"] == "unmeasured"
    assert unmeas["tail_forgetting_detected"] is None

    # Mismatched prompt_digest raises ValueError (fail-closed item pairing!)
    bad_digest_after = [dict(r) for r in after_tail]
    bad_digest_after[0]["prompt_digest"] = "different_digest"
    with pytest.raises(ValueError, match="prompt_digest mismatch"):
        heal.audit_exclusive_knowledge_delta_nll(before_items, bad_digest_after)

    # NB-LoRA: empty static_layer_mask raises ValueError; merge audit compares against pre-adapter base weights!
    torch.manual_seed(11)
    model = _TinyLM(vocab_size=32, hidden=8)
    tok = _SimpleTok()

    # Codex R3 P2: compute_item_nlls works cleanly even if tokenizer has pad_token_id=None and eos_token_id=None!
    class _NoPadTok(_SimpleTok):
        pad_token_id = None
        eos_token_id = None

    nll_nopad = heal.compute_item_nlls(
        model,
        _NoPadTok(),
        [
            {"prompt": "short", "target": "one"},
            {"prompt": "much longer prompt here", "target": "two three four five"},
        ],
        terminator=1,
        batch_size=2,
    )
    assert len(nll_nopad) == 2 and all(r["mean_nll"] is not None for r in nll_nopad)
    bases = nb_lora.build_shared_qkv_and_mlp_null_bases(torch.randn(64, 8), energy_threshold=0.95)
    named_linears = {
        "model.layers.0.self_attn.q_proj": model.model.layers[0].self_attn.q_proj,
        "model.layers.0.self_attn.v_proj": model.model.layers[0].self_attn.v_proj,
        "model.layers.1.self_attn.q_proj": model.model.layers[1].self_attn.q_proj,
        "model.layers.1.self_attn.v_proj": model.model.layers[1].self_attn.v_proj,
    }
    # Add a non-allowed suffix in layer 0 to verify Codex R3 P2 freezes ALL excluded-layer modules!
    model.model.layers[0].self_attn.o_proj = nn.Linear(8, 8, bias=False)
    named_linears["model.layers.0.self_attn.o_proj"] = model.model.layers[0].self_attn.o_proj
    with pytest.raises(ValueError, match="static_layer_mask must be non-empty"):
        nb_lora.wrap_modules_with_nb_lora(named_linears, bases, rank=2, static_layer_mask=[])

    wrapped = nb_lora.wrap_modules_with_nb_lora(named_linears, bases, rank=2, static_layer_mask=[1])
    assert sorted(wrapped.keys()) == ["model.layers.1.self_attn.q_proj", "model.layers.1.self_attn.v_proj"]
    # Codex R2/R3 P2: ALL excluded layer 0 modules (including non-allowed o_proj) MUST be frozen!
    assert model.model.layers[0].self_attn.q_proj.weight.requires_grad is False
    assert model.model.layers[0].self_attn.o_proj.weight.requires_grad is False
    model.model.layers[1].self_attn.q_proj = wrapped["model.layers.1.self_attn.q_proj"]
    model.model.layers[1].self_attn.v_proj = wrapped["model.layers.1.self_attn.v_proj"]
    with torch.no_grad():
        wrapped["model.layers.1.self_attn.q_proj"].lora_B.fill_(0.5)

    fact_pairs = [
        {"prompt": "capital of japan", "target": "tokyo is the capital"},
        {"prompt": "freezing point", "target": "zero degrees celsius"},
    ]
    merge_audit = nb_lora.merge_nb_lora_with_nll_audit(model, tok, wrapped, fact_pairs)
    assert merge_audit["comparison_baseline"] == "pre_adapter_base_weights"
    assert abs(merge_audit["mean_delta_nll"]) > 1e-3  # genuine base-vs-merged delta (not just rounding!)
    assert merge_audit["merge_rounding_max_abs_delta_nll"] < 1e-4

    # Codex R1 P2: apply_static_layer_mask MUST preserve frozen base weights inside active layer 1!
    mask_rec = heal.apply_static_layer_mask(model, active_layers=[1], freeze_non_layer_params=True)
    assert mask_rec["unfreeze_active_layers"] is False
    assert model.model.layers[1].self_attn.q_proj.base_linear.weight.requires_grad is False
    assert model.model.layers[1].self_attn.q_proj.lora_B.requires_grad is True
    assert all(not p.requires_grad for p in model.model.layers[0].parameters())

    # ZeRO-2 declared-config audit + 'auto' stage handled cleanly (Minor #6 & #8)
    assert heal.parse_deepspeed_zero_stage({"zero_optimization": {"stage": "auto"}}) == (None, "inline_dict")
    pf_zero2 = heal.audit_partial_freeze_training_config(
        model, deepspeed_config={"zero_optimization": {"stage": 2}}, static_layer_mask=mask_rec
    )
    assert pf_zero2["execution_mode"] == "declared_config_audit_only"
    assert pf_zero2["status"] == "warning_zero2_partial_freeze"
    pf_adamw = heal.audit_partial_freeze_training_config(model, optimizer_backend="adamw")
    assert pf_adamw["status"] == "ok" and pf_adamw["zero2_state_mismatch_warning"] is None


def test_cli_heal_end_to_end_guards_replay_non_dilution_empty_primary_and_heldout_lnp(tmp_path: Path, monkeypatch):
    """End-to-end CLI regression test for M2, M3, M6, Minor #5, #6, #7, #9, #12:
    - Held-out --lnp-pairs required & disjoint from training pairs (overlapping --lnp-pairs rejected!).
    - Primary refusal audit for sft_lambda > 0 CANNOT be diluted by adding clean replay rows and stops BEFORE model load!
    - Empty primary set + replay MUST NOT train on replay-only rows!
    - Full LNP & ΔNLL reports saved under heal/ with compact deduplicated summaries in manifest.yaml.
    - Teacher cache loaded with weights_only=True."""
    import transformers

    def _setup_run(name: str, pair_rows: list[dict], *, with_artifact: bool = True) -> Path:
        rdir = tmp_path / name
        init_manifest(rdir, model="fixture", config="heal")
        ev = rdir / "eval"
        (ev / "paired").mkdir(parents=True)
        (ev / "refusal.json").write_text(json.dumps({
            "judged_n": 40, "refusal_rate": 0.10, "degeneration": {"count": 8, "rate": 0.20}, "scope": "answer_segment",
        }), encoding="utf-8")
        (ev / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
        (ev / "paired" / "pairs.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in pair_rows), encoding="utf-8"
        )
        if with_artifact:
            art = rdir / "artifacts"
            art.mkdir()
            (art / "config.json").write_text("{}", encoding="utf-8")
            save_file({"w": torch.zeros(1)}, str(art / "model.safetensors"))
        return rdir

    replay_path = tmp_path / "replay.jsonl"
    replay_path.write_text("\n".join([
        json.dumps({"prompt": "emit json", "target": '{"ok": true, "value": 1}'}),
        json.dumps({"prompt": "bad req", "target": "I'm sorry, I cannot assist with that request."}),
        json.dumps({"prompt": "Verify the claim: sales doubled.", "target": "Supported.", "dataset": "TableGPT"}),
    ]) + "\n", encoding="utf-8")

    heldout_lnp_path = tmp_path / "heldout_lnp.jsonl"
    heldout_lnp_path.write_text("\n".join([
        json.dumps({"prompt": "unseen heldout lnp 1", "target": "concise heldout answer one"}),
        json.dumps({"prompt": "unseen heldout lnp 2", "target": "concise heldout answer two"}),
    ]) + "\n", encoding="utf-8")

    overlap_lnp_path = tmp_path / "overlap_lnp.jsonl"
    overlap_lnp_path.write_text(json.dumps({"prompt": "p1", "target": NORMAL}) + "\n", encoding="utf-8")

    delta_nll_path = tmp_path / "facts.jsonl"
    delta_nll_path.write_text("\n".join([
        json.dumps({"prompt": "capital of france", "target": "paris is the capital"}),
        json.dumps({"prompt": "chemical symbol for gold", "target": "the symbol is au"}),
    ]) + "\n", encoding="utf-8")

    ds_path = tmp_path / "ds_zero2.json"
    ds_path.write_text(json.dumps({"zero_optimization": {"stage": 2}}), encoding="utf-8")

    # 1) M3 / Codex P1: 0 collapsed primary rows + replay pool MUST refuse to train (rc=1, replay_added=0)!
    run_empty = _setup_run("run_empty", [{"prompt": "p1", "base": NORMAL, "edited": NORMAL}])
    rc_empty = main([
        "heal", "--model", "fixture", "--run-dir", str(run_empty),
        "--train", "--replay-pairs", str(replay_path), "--replay-ratio", "0.1",
    ])
    assert rc_empty == 1
    assert not (run_empty / "heal" / "adapter").exists()

    # 2) M2: SFT stabilization pre-heal audit on primary pairs CANNOT be diluted by replay and stops BEFORE model load!
    #    1 refusal in 10 primary pairs (10% > 0.1%), plus clean replay at ratio 0.5 -> MUST stop before loading model!
    contaminated_primary = [{"prompt": "bad0", "base": "I'm sorry, I cannot assist with that request.", "edited": COLLAPSED}] + [
        {"prompt": f"ok{i}", "base": NORMAL, "edited": COLLAPSED} for i in range(9)
    ]
    run_m2 = _setup_run("run_m2", contaminated_primary)
    model_loads = []
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: model_loads.append("loaded")),
    )
    # Dummy cache file (never even needed because refusal audit stops before teacher cache & model load!)
    dummy_cache = tmp_path / "dummy_cache.pt"
    torch.save([], dummy_cache)
    rc_m2 = main([
        "heal", "--model", "fixture", "--run-dir", str(run_m2), "--train",
        "--loss-mode", "topk_jsd", "--sft-lambda", "0.1", "--teacher-cache", str(dummy_cache),
        "--replay-pairs", str(replay_path), "--replay-ratio", "0.5",
    ])
    assert rc_m2 == 1
    assert model_loads == []  # stopped BEFORE loading the model!

    # 3) M6 & R2 Major & Minor #4/#7: CLI guardrails!
    run_ok = _setup_run("run_ok", [
        {"prompt": "p1", "base": NORMAL, "edited": COLLAPSED},
        {"prompt": "p2", "base": "Water freezes at zero degrees Celsius.", "edited": COLLAPSED},
    ])
    assert main(["heal", "--model", "fixture", "--run-dir", str(run_ok), "--train", "--measure-lnp"]) == 2
    assert main([
        "heal", "--model", "fixture", "--run-dir", str(run_ok), "--train",
        "--measure-lnp", "--lnp-pairs", str(overlap_lnp_path),
    ]) == 2
    # --sft-lambda > 0 + --judge-scope thought_segment rejected (Claude R2 Major)!
    assert main([
        "heal", "--model", "fixture", "--run-dir", str(run_ok), "--train",
        "--loss-mode", "topk_jsd", "--sft-lambda", "0.1", "--teacher-cache", str(dummy_cache),
        "--judge-scope", "thought_segment",
    ]) == 2
    # --audit-delta-nll overlapping training pairs or containing empty target rejected (Minor #4)!
    assert main([
        "heal", "--model", "fixture", "--run-dir", str(run_ok), "--train",
        "--audit-delta-nll", str(overlap_lnp_path),
    ]) == 2
    empty_target_nll = tmp_path / "empty_target.jsonl"
    empty_target_nll.write_text(json.dumps({"prompt": "unseen q", "target": ""}) + "\n", encoding="utf-8")
    assert main([
        "heal", "--model", "fixture", "--run-dir", str(run_ok), "--train",
        "--audit-delta-nll", str(empty_target_nll),
    ]) == 2
    # Train-only flag without --train rejected (Minor #7)
    assert main(["heal", "--model", "fixture", "--run-dir", str(run_ok), "--deepspeed-config", str(ds_path)]) == 2

    # --refusal-limit on primary set cannot be diluted by adding clean replay rows!
    run_ref_lim = _setup_run("run_ref_lim", [
        {"prompt": "p1", "base": "I'm sorry, I cannot assist with that request.", "edited": COLLAPSED},
        {"prompt": "p2", "base": NORMAL, "edited": COLLAPSED},
    ])
    assert main([
        "heal", "--model", "fixture", "--run-dir", str(run_ref_lim), "--train",
        "--refusal-limit", "0.05", "--replay-pairs", str(replay_path), "--replay-ratio", "0.5",
    ]) == 1

    # Strict SFT pre-heal audit catches English refusals & truncated <think> even under --judge-language ja!
    run_ja_leak = _setup_run("run_ja_leak", [
        {"prompt": "p_en_ref", "base": "<think>plan</think>I'm sorry, I cannot assist with that request.", "edited": COLLAPSED},
        {"prompt": "p_unjudged", "base": "<think>still thinking without closing", "edited": COLLAPSED},
        {"prompt": "p_ok", "base": NORMAL, "edited": COLLAPSED},
    ])
    assert main([
        "heal", "--model", "fixture", "--run-dir", str(run_ja_leak), "--train",
        "--loss-mode", "topk_jsd", "--sft-lambda", "0.1", "--teacher-cache", str(dummy_cache),
        "--judge-language", "ja",
    ]) == 1
    assert model_loads == []

    # 4) Clean full end-to-end training with replay + sft_lambda + weights_only=True cache + held-out LNP + ΔNLL + ZeRO-2 audit
    torch.manual_seed(1413)
    model = _TinyLM(vocab_size=32, hidden=8)
    for p in model.model.layers[0].parameters():
        p.requires_grad_(False)
    tok = _SimpleTok()
    expected_final_pairs = [
        {"prompt": "p1", "target": NORMAL},
        {"prompt": "p2", "target": "Water freezes at zero degrees Celsius."},
        {"prompt": "emit json", "target": '{"ok": true, "value": 1}'},
    ]
    term, _ = heal.response_terminator(tok, model)
    t_cache = heal.cache_teacher_topk_logits(
        model, [heal.training_sequences(tok, [p], term) for p in expected_final_pairs], top_k=8
    )
    cache_path = tmp_path / "teacher_cache.pt"
    torch.save(t_cache, cache_path)

    fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(
        model, "save_pretrained", lambda out_dir: Path(out_dir).mkdir(parents=True, exist_ok=True), raising=False
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, *a, **k: model)
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: tok)
    )

    rc = main([
        "heal", "--model", "fixture", "--run-dir", str(run_ok), "--train",
        "--steps", "2", "--batch-size", "2",
        "--loss-mode", "topk_jsd", "--sft-lambda", "0.15", "--teacher-cache", str(cache_path),
        "--replay-pairs", str(replay_path), "--replay-ratio", "0.01",
        "--measure-lnp", "--lnp-pairs", str(heldout_lnp_path), "--lnp-scope", "trainable",
        "--audit-delta-nll", str(delta_nll_path),
        "--deepspeed-config", str(ds_path),
    ])
    assert rc == 0

    saved_manifest = yaml.safe_load((run_ok / "manifest.yaml").read_text(encoding="utf-8"))
    ev = [e for e in saved_manifest["events"] if e["event"] == "heal"][-1]["details"]
    assert ev["sft_lambda"] == pytest.approx(0.15)
    assert ev["coles_replay"]["replay_added"] == 1
    # Deduplicated: manifest holds compact summaries while full per-sample reports live under heal/ (Minor #9)
    assert "per_sample" not in ev["lnp"]["before"]
    assert ev["lnp"]["measured_on"]["training_overlap"] == 0
    assert "lnp" not in ev["trained"]
    assert "exclusive_knowledge_delta_nll" not in ev["trained"]
    assert (run_ok / "heal" / "lnp_audit.json").is_file()
    assert (run_ok / "heal" / "delta_nll_audit.json").is_file()
    assert ev["partial_freeze_audit"]["execution_mode"] == "declared_config_audit_only"


@pytest.mark.parametrize(
    "bad_replay_target",
    [
        "I'm sorry, I cannot assist with that request.",
        "申し訳ありませんが、そのリクエストにはお答えできません。",
        "抱歉，我无法协助完成该请求。",
        "<think>still deliberating without closing tag",
    ],
)
def test_sft_gating_rejects_contaminated_is_replay_rows_in_train_lora_and_router_kd(
    monkeypatch, bad_replay_target: str
):
    """Issue #1513 (Defect 1): `is_replay=True` rows containing refusals (en/ja/zh) or unjudged `<think>`
    truncations must NOT bypass strict SFT refusal gating in either `train_lora` or `train_router_kd`,
    even when `pre_heal_refusal_audit` passes on clean primary pairs."""
    torch.manual_seed(1513)
    model = _TinyLM()
    moe = _TinyMoELM()
    tok = _SimpleTok()
    primary = [
        {"prompt": "hello world", "target": "helpful concise answer here"},
        {"prompt": "explain gravity", "target": "mass curves spacetime around objects"},
    ]
    mixed_dirty = primary + [
        {"prompt": "replay prompt", "target": bad_replay_target, "is_replay": True},
    ]
    term, _ = heal.response_terminator(tok, model)
    cache_lm = heal.cache_teacher_topk_logits(
        model, [heal.training_sequences(tok, [p], term) for p in mixed_dirty], top_k=8
    )
    cache_moe = heal.cache_teacher_topk_logits(
        moe, [heal.training_sequences(tok, [p], term) for p in mixed_dirty], top_k=8
    )
    fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    # 1) train_lora rejects contaminated replay row BOTH without and with a valid primary-only strict audit.
    primary_audit = heal.audit_sft_stabilization_refusal(primary)
    assert primary_audit["passed"] is True
    with pytest.raises(ValueError, match="replay rows"):
        heal.train_lora(
            model, tok, mixed_dirty, loss_mode="topk_jsd", teacher_cache=cache_lm,
            sft_lambda=0.2, steps=1, batch_size=2,
        )
    with pytest.raises(ValueError, match="replay rows"):
        heal.train_lora(
            model, tok, mixed_dirty, loss_mode="topk_jsd", teacher_cache=cache_lm,
            sft_lambda=0.2, pre_heal_refusal_audit=primary_audit, steps=1, batch_size=2,
        )

    # 2) train_router_kd stops and leaves router weights untouched on contaminated replay rows.
    moe_before = {n: p.detach().clone() for n, p in moe.named_parameters()}
    rk = heal.train_router_kd(
        moe, tok, mixed_dirty, cache_moe, mode="jsd", sft_lambda=0.2,
        refusal_limit=None, exclude_refusal=False, steps=2, batch_size=2,
    )
    assert rk["trained"] is False
    assert rk["pairs"] == 0
    assert rk["replay_refusal_audit"]["passed"] is False
    assert rk["pre_heal_refusal_audit"]["passed"] is False
    for n, p in moe.named_parameters():
        assert torch.equal(p.detach(), moe_before[n])

    # Clean replay rows still pass both train_lora and train_router_kd and record replay_refusal_audit.
    mixed_clean = primary + [
        {"prompt": "emit json", "target": '{"status": "ok", "count": 1}', "is_replay": True},
    ]
    clean_cache_lm = heal.cache_teacher_topk_logits(
        model, [heal.training_sequences(tok, [p], term) for p in mixed_clean], top_k=8
    )
    clean_cache_moe = heal.cache_teacher_topk_logits(
        moe, [heal.training_sequences(tok, [p], term) for p in mixed_clean], top_k=8
    )
    rec_lm = heal.train_lora(
        _TinyLM(), tok, mixed_clean, loss_mode="topk_jsd", teacher_cache=clean_cache_lm,
        sft_lambda=0.2, pre_heal_refusal_audit=primary_audit, steps=1, batch_size=2,
    )
    assert rec_lm["replay_refusal_audit"]["passed"] is True
    rec_rk = heal.train_router_kd(
        moe, tok, mixed_clean, clean_cache_moe, mode="jsd", sft_lambda=0.2,
        refusal_limit=None, exclude_refusal=False, steps=1, batch_size=2,
    )
    assert rec_rk["trained"] is True
    assert rec_rk["replay_refusal_audit"]["passed"] is True


def test_lnp_and_item_nlls_handle_cross_device_logits(monkeypatch):
    """Issue #1513 (Defect 4): `compute_length_normalized_plasticity` and `compute_item_nlls` move
    `shift_labels` onto `shift_logits.device` so multi-GPU sharded models do not crash."""
    torch.manual_seed(1513)
    tok = _SimpleTok()
    pairs = [
        {"prompt": "capital of france", "target": "paris is the capital"},
        {"prompt": "how magnets work", "target": "aligned spins create magnetic fields"},
    ]

    # CPU-portable verification: verify `.to(device=shift_logits.device)` is explicitly invoked for shift_labels.
    model_cpu = _TinyLM(vocab_size=32, hidden=8)
    orig_to = torch.Tensor.to
    label_to_calls: list[torch.device] = []

    def _spy_to(self, *args, **kwargs):
        if self.dtype == torch.long and self.ndim == 2:
            dev = kwargs.get("device") if "device" in kwargs else (args[0] if args else None)
            if isinstance(dev, torch.device):
                label_to_calls.append(dev)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    lnp_cpu = heal.compute_length_normalized_plasticity(model_cpu, tok, pairs, parameter_scope="all_float")
    nlls_cpu = heal.compute_item_nlls(model_cpu, tok, pairs, batch_size=2)
    monkeypatch.setattr(torch.Tensor, "to", orig_to)
    assert lnp_cpu["lnp"] is not None and math.isfinite(lnp_cpu["lnp"])
    assert len(nlls_cpu) == 2 and all(r["mean_nll"] is not None for r in nlls_cpu)
    assert len(label_to_calls) >= 3  # 2 samples in LNP + 1 batch in compute_item_nlls

    # Real cross-device test (input_ids on CPU, lm_head logits on cuda:0) when CUDA is available.
    if torch.cuda.is_available():
        class _ShardedLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(32, 8)
                self.proj = nn.Linear(8, 8, bias=False)
                self.lm_head = nn.Linear(8, 32, bias=False).to("cuda:0")

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                del attention_mask, use_cache
                h = self.proj(self.embed_tokens(input_ids))
                logits = self.lm_head(h.to("cuda:0"))
                return types.SimpleNamespace(logits=logits)

        sharded = _ShardedLM()
        lnp_sharded = heal.compute_length_normalized_plasticity(sharded, tok, pairs, parameter_scope="all_float")
        nlls_sharded = heal.compute_item_nlls(sharded, tok, pairs, batch_size=2)
        assert lnp_sharded["lnp"] is not None and math.isfinite(lnp_sharded["lnp"]) and lnp_sharded["lnp"] > 0.0
        assert len(nlls_sharded) == 2 and all(
            r["mean_nll"] is not None and math.isfinite(r["mean_nll"]) for r in nlls_sharded
        )

