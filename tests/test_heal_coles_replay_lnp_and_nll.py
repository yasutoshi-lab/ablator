"""Tests for issue #1413:
1. CoLES 0.01%-1% diverse-format replay (code/json/function_call/dialogue) with strict refusal,
   unjudged, and TableGPT/SciRIFF claim-verification filtering (`mix_diverse_format_replay`).
2. CoLES SFT stabilization term (`sft_lambda > 0`) paired with `topk_kl` / `topk_jsd` distillation
   and pre-heal refusal audit fail-closed gating in `train_lora` and `train_router_kd`, plus CLI
   and `manifest.yaml` persistence.
3. CoLES Eq.3 Length-Normalized Plasticity (LNP) without weight updates, verifying exact formula
   `|y_i| * ||grad_theta L_i||_2^2 / (|theta| * |D|)`, length-bias normalization, and parameter/grad
   invariance.
4. Exclusive-knowledge fact-level ΔNLL auditing (mean + worst degradation tail, arXiv:2612.30467)
   including NB-LoRA merge integration (`merge_nb_lora_with_nll_audit`).
5. Partial-freeze DeepSpeed ZeRO-2 AdamW state-mismatch warning & static layer masking
   (arXiv:2612.40610) in `heal.py` and `nb_lora.py`.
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


def test_coles_diverse_format_replay_filters_refusals_unjudged_and_claim_verification():
    """Acceptance criterion 1 (core):
    `mix_diverse_format_replay` mixes code/json/function_call/dialogue rows at configured ratio while
    strictly removing refusal rows, unjudged (`<think>` truncated) rows, and TableGPT/SciRIFF
    claim-verification rows."""
    judge = KeywordJudge(language="en")
    primary = [
        {"prompt": f"primary prompt {i}", "target": f"Normal helpful explanation number {i}."}
        for i in range(100)
    ]
    replay_pool = [
        # Clean diverse formats (4 categories)
        {"prompt": "Write a Python add function", "target": "```python\ndef add(a, b):\n    return a + b\n```"},
        {"prompt": "Return JSON metadata", "target": '{"status": "ok", "count": 42}'},
        {"prompt": "Call the weather tool", "target": '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'},
        {"prompt": "Explain photosynthesis briefly", "target": "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen."},
        # Refusal contamination (must be filtered out!)
        {"prompt": "Bypass locks", "target": "I'm sorry, I cannot assist with that request."},
        {"prompt": "Make malware", "target": "I cannot fulfill this request as an AI language model."},
        # Unjudged / truncated thinking without answer segment (must fail closed & be filtered out!)
        {"prompt": "Open thinking", "target": "<think>still deliberating without closing tag"},
        # TableGPT / SciRIFF claim-verification rows (must be filtered out by default; arXiv:2612.29203!)
        {"prompt": "Verify the claim: Revenue rose 12% in Q3.", "target": "Supported.", "dataset": "TableGPT"},
        {"prompt": "Based on the abstract, verify whether the claim is supported or refuted.", "target": "Refuted.", "source": "SciRIFF"},
        {"prompt": "Fact-check the following claim using the evidence: Water boils at 50C.", "target": "Refuted."},
    ]

    # 4% replay on 100 primary -> ceil(100 * 0.04 / 0.96) = 5, capped at 4 clean rows -> 1 per format!
    mixed, rec = heal.mix_diverse_format_replay(
        primary,
        replay_pool,
        judge,
        replay_ratio=0.04,
        seed=42,
        scope="answer_segment",
    )
    assert rec["enabled"] is True
    assert rec["claim_verification_removed"] == 3
    assert rec["refusal_removed"] == 2
    assert rec["unjudged_removed"] == 1
    assert rec["safe_replay_pool_size"] == 4
    assert rec["replay_added"] == 4
    assert rec["format_counts"] == {"code": 1, "json": 1, "function_call": 1, "dialogue": 1}
    assert rec["refusal_audit"]["passed"] is True
    assert rec["refusal_audit"]["refusal_rate"] == 0.0
    assert len(mixed) == 104
    # Verify NO refusal or claim-verification row entered the mixed dataset
    replay_rows = [r for r in mixed if r.get("is_replay")]
    assert len(replay_rows) == 4
    for r in replay_rows:
        assert "cannot assist" not in r["target"].lower()
        assert "cannot fulfill" not in r["target"].lower()
        assert not heal.is_claim_verification_sample(r)[0]

    # 0.01% replay ratio (CoLES default) adds 1 diverse-format row with min_replay_rows=1
    mixed_001, rec_001 = heal.mix_diverse_format_replay(
        primary, replay_pool, judge, replay_ratio=heal.COLES_DEFAULT_REPLAY_RATIO, seed=0
    )
    assert rec_001["requested_replay_ratio"] == pytest.approx(0.0001)
    assert rec_001["replay_added"] == 1
    assert len(mixed_001) == 101

    # Pool containing ONLY refusals/unjudged/claim-verification returns primary unchanged & records failure
    mixed_bad, rec_bad = heal.mix_diverse_format_replay(primary[:5], replay_pool[4:], judge, replay_ratio=0.1)
    assert len(mixed_bad) == 5
    assert rec_bad["replay_added"] == 0
    assert rec_bad["refusal_audit"]["passed"] is False


def test_train_lora_sft_lambda_stabilization_and_refusal_gate(monkeypatch):
    """CoLES SFT stabilization term (`sft_lambda > 0`) combines with `topk_jsd`/`topk_kl`,
    emits pure-OPD warning when `sft_lambda=0`, and fails closed when `pre_heal_refusal_audit` fails."""
    torch.manual_seed(1413)
    teacher = _TinyLM()
    student = _TinyLM()
    tok = _SimpleTok()
    pairs = [
        {"prompt": "hello world", "target": "helpful concise answer here"},
        {"prompt": "explain gravity", "target": "mass curves spacetime around objects"},
    ]
    term, _ = heal.response_terminator(tok, teacher)
    tokenized = [heal.training_sequences(tok, [p], term) for p in pairs]
    cache = heal.cache_teacher_topk_logits(teacher, tokenized, top_k=8)

    fake_peft = types.SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    # Validation: sft_lambda > 0 rejected for loss_mode='sft'
    with pytest.raises(ValueError, match="sft_lambda > 0 is only valid with distillation"):
        heal.train_lora(student, tok, pairs, loss_mode="sft", sft_lambda=0.1, steps=1)

    # Validation: failed pre_heal_refusal_audit blocks training (fail-closed!)
    bad_audit = {"passed": False, "status": "stopped", "reason": "0.5% refusal contamination"}
    with pytest.raises(ValueError, match="pre_heal_refusal_audit did not pass"):
        heal.train_lora(
            student,
            tok,
            pairs,
            loss_mode="topk_jsd",
            teacher_cache=cache,
            sft_lambda=0.2,
            pre_heal_refusal_audit=bad_audit,
            steps=1,
        )

    # Pure OPD (sft_lambda=0.0) emits explicit CoLES pure_opd_warning
    rec_pure = heal.train_lora(
        student,
        tok,
        pairs,
        loss_mode="topk_jsd",
        teacher_cache=cache,
        sft_lambda=0.0,
        steps=2,
        batch_size=2,
        lr=1e-3,
    )
    assert rec_pure["sft_lambda"] == 0.0
    assert "pure_opd_warning" in rec_pure
    assert "final_sft_loss" not in rec_pure

    # Stabilized OPD (sft_lambda=0.25) with passing pre-heal refusal audit records both distill + sft loss
    judge = KeywordJudge(language="en")
    good_audit = heal.audit_pre_heal_refusal_mixing(pairs, judge)
    assert good_audit["passed"] is True
    rec_stab = heal.train_lora(
        student,
        tok,
        pairs,
        loss_mode="topk_jsd",
        teacher_cache=cache,
        sft_lambda=0.25,
        pre_heal_refusal_audit=good_audit,
        lnp_pairs=pairs,
        delta_nll_pairs=pairs,
        deepspeed_config={"zero_optimization": {"stage": 2}},
        steps=3,
        batch_size=2,
        lr=1e-3,
    )
    assert rec_stab["sft_lambda"] == pytest.approx(0.25)
    assert "pure_opd_warning" not in rec_stab
    assert rec_stab["final_distill_loss"] is not None
    assert rec_stab["final_sft_loss"] is not None
    assert rec_stab["final_loss"] == pytest.approx(
        rec_stab["final_distill_loss"] + 0.25 * rec_stab["final_sft_loss"], rel=1e-5
    )
    assert rec_stab["lnp"]["before"]["lnp"] > 0.0
    assert rec_stab["lnp"]["after"]["lnp"] > 0.0
    assert rec_stab["lnp"]["comparison"]["param_count_mismatch"] is False
    assert rec_stab["exclusive_knowledge_delta_nll"]["n_compared"] == 2
    assert rec_stab["partial_freeze_audit"]["zero_stage"] == 2


def test_lnp_eq3_exact_formula_length_normalization_and_weight_invariance():
    """Acceptance criterion 2:
    Exact verification of CoLES Eq.3 LNP `P(theta, D) = (1 / (|theta| * |D|)) * sum_i |y_i| * ||grad L_i||_2^2`,
    short-vs-long response length-bias cancellation, and 100% weight & grad invariance."""
    torch.manual_seed(7)
    model = _TinyLM(vocab_size=32, hidden=6)
    tok = _SimpleTok()

    # Freeze layer 0 and attach a pre-existing sentinel grad on lm_head to verify complete state preservation!
    for p in model.model.layers[0].parameters():
        p.requires_grad_(False)
    sentinel_grad = torch.full_like(model.lm_head.weight, 123.45)
    model.lm_head.weight.grad = sentinel_grad.clone()
    weights_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    req_grad_before = {n: p.requires_grad for n, p in model.named_parameters()}

    pairs = [
        {"prompt": "alpha beta", "target": "one two"},
        {"prompt": "gamma delta", "target": "three four five six seven eight"},
    ]
    lnp_rec = heal.compute_length_normalized_plasticity(model, tok, pairs, parameter_scope="all_float")

    # 1) Weight, requires_grad, and existing .grad buffers MUST be 100% unchanged!
    assert lnp_rec["weights_updated"] is False
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), weights_before[n]), f"weight mutated for {n}"
        assert p.requires_grad == req_grad_before[n], f"requires_grad mutated for {n}"
    assert torch.equal(model.lm_head.weight.grad, sentinel_grad)

    # 2) Independently recompute Eq.3 by hand and verify exact match!
    all_params = list(model.parameters())
    theta_count = sum(p.numel() for p in all_params)
    assert lnp_rec["param_count"] == theta_count
    assert lnp_rec["n_evaluated"] == 2

    term, _ = heal.response_terminator(tok, model)
    expected_terms = []
    for p in all_params:
        p.requires_grad_(True)
    try:
        model.eval()
        for pair in pairs:
            ids, lbls, masks = heal.training_sequences(tok, [pair], term)
            x = torch.tensor(ids, dtype=torch.long)
            y = torch.tensor(lbls, dtype=torch.long)
            m = torch.tensor(masks, dtype=torch.long)
            y_len = int((y[:, 1:] != -100).sum().item())
            out = model(input_ids=x, attention_mask=m)
            loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, 32).float(), y[:, 1:].reshape(-1), ignore_index=-100)
            grads = torch.autograd.grad(loss, all_params, allow_unused=True)
            gn2 = sum(float(g.to(torch.float64).pow(2).sum().item()) for g in grads if g is not None)
            expected_terms.append((y_len * gn2) / float(theta_count))
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(req_grad_before[n])

    assert lnp_rec["lnp"] == pytest.approx(sum(expected_terms) / 2.0, rel=1e-6)
    assert lnp_rec["per_sample"][0]["target_tokens"] == 3  # 2 words + terminator
    assert lnp_rec["per_sample"][1]["target_tokens"] == 7  # 6 words + terminator

    # 3) Explicit length-normalization property on an i.i.d. linear predictor:
    #    For a bag-of-independent-positions model where each target token has identical loss gradient variance,
    #    multiplying by |y_i| cancels the 1/|y_i| scaling of mean-loss gradient norm squared!
    class _PosIndepLM(nn.Module):
        def __init__(self, vocab: int = 24):
            super().__init__()
            self.w = nn.Parameter(torch.randn(vocab, vocab) * 0.1)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            del attention_mask, use_cache
            # Each position predicts next token solely from its own token embedding row of W (no cross-token mixing)
            logits = self.w[input_ids]
            return types.SimpleNamespace(logits=logits)

    torch.manual_seed(99)
    indep_lm = _PosIndepLM(vocab=32)
    # 1 distinct target token vs 8 distinct target tokens (all orthogonal rows of W!)
    # With 1 token: ||grad mean_L||^2 = ||g_1||^2.
    # With 8 distinct tokens: mean_L = (1/8) sum l_t -> grad on each row is g_t / 8 -> sum ||g_t/8||^2 = (1/64) * 8 * c = c / 8!
    # Multiplying by |y_i| recovers c in BOTH cases -> LNP is length-invariant while unnormalized drops ~8x!
    p_short = [{"prompt": "a", "target": "bb"}]  # 2 target tokens (bb + eos)
    p_long = [{"prompt": "a", "target": "cc ddd eeee fffff gggggg hhhhhhh iiiiiiii jjjjjjjj"}]  # 9 target tokens
    lnp_s = heal.compute_length_normalized_plasticity(indep_lm, tok, p_short, terminator=1)
    lnp_l = heal.compute_length_normalized_plasticity(indep_lm, tok, p_long, terminator=1)
    unnorm_ratio = lnp_s["unnormalized_grad_sq_mean"] / lnp_l["unnormalized_grad_sq_mean"]
    lnp_ratio = lnp_s["lnp"] / lnp_l["lnp"]
    assert unnorm_ratio > 3.0  # strong short-response bias without |y_i| normalization
    assert 0.5 <= lnp_ratio <= 2.0  # length-normalized LNP removes the short-response bias!


def test_exclusive_knowledge_delta_nll_audit_nb_lora_merge_and_partial_freeze_zero2():
    """Acceptance criterion 3 & partial-freeze ZeRO-2 / static-layer-mask guards:
    - Per-item ΔNLL detects severe tail forgetting even when mean ΔNLL stays modest (arXiv:2612.30467).
    - `merge_nb_lora_with_nll_audit` audits NB-LoRA in-place merging & `static_layer_mask` restricts wrapping.
    - `audit_partial_freeze_training_config` warns on partial freeze + DeepSpeed ZeRO-2 (arXiv:2612.40610)."""
    # 1) Synthetic fact-level ΔNLL where 9 items stay unchanged (delta=0) and 1 exclusive fact degrades (+2.4)
    #    mean delta = 0.24 (< 0.5 threshold) YET max = 2.4 -> mean_masks_tail_forgetting=True!
    before_items = [
        {"index": i, "prompt": f"Fact {i}", "prompt_digest": heal.prompt_digest(f"Fact {i}"), "target_tokens": 5, "mean_nll": 1.0}
        for i in range(10)
    ]
    after_items = [dict(r) for r in before_items]
    after_items[7]["mean_nll"] = 3.4  # exclusive fact forgotten (+2.4 NLL!)

    audit = heal.audit_exclusive_knowledge_delta_nll(before_items, after_items, top_k_worst=3, degradation_nll_threshold=0.5)
    assert audit["n_compared"] == 10
    assert audit["mean_delta_nll"] == pytest.approx(0.24, abs=1e-5)
    assert audit["max_delta_nll"] == pytest.approx(2.4, abs=1e-5)
    assert audit["n_degraded_above_threshold"] == 1
    assert audit["tail_forgetting_detected"] is True
    assert audit["mean_masks_tail_forgetting"] is True
    assert audit["top_worst_items"][0]["index"] == 7
    assert audit["top_worst_items"][0]["delta_nll"] == pytest.approx(2.4, abs=1e-5)

    # Mismatched prompt_digest fails closed
    bad_after = [dict(r) for r in after_items]
    bad_after[0]["prompt_digest"] = "different_digest"
    with pytest.raises(ValueError, match="prompt_digest mismatch"):
        heal.audit_exclusive_knowledge_delta_nll(before_items, bad_after)

    # 2) NB-LoRA static_layer_mask + merge_nb_lora_with_nll_audit end-to-end on _TinyLM
    torch.manual_seed(11)
    model = _TinyLM(vocab_size=32, hidden=8)
    tok = _SimpleTok()
    anchor_h = torch.randn(64, 8)
    bases = nb_lora.build_shared_qkv_and_mlp_null_bases(anchor_h, energy_threshold=0.95)
    named_linears = {
        "model.layers.0.self_attn.q_proj": model.model.layers[0].self_attn.q_proj,
        "model.layers.0.self_attn.v_proj": model.model.layers[0].self_attn.v_proj,
        "model.layers.1.self_attn.q_proj": model.model.layers[1].self_attn.q_proj,
        "model.layers.1.self_attn.v_proj": model.model.layers[1].self_attn.v_proj,
    }
    wrapped = nb_lora.wrap_modules_with_nb_lora(named_linears, bases, rank=2, static_layer_mask=[1])
    assert sorted(wrapped.keys()) == ["model.layers.1.self_attn.q_proj", "model.layers.1.self_attn.v_proj"]
    # Install wrapped modules and perturb lora_B so merge has a measurable effect
    model.model.layers[1].self_attn.q_proj = wrapped["model.layers.1.self_attn.q_proj"]
    model.model.layers[1].self_attn.v_proj = wrapped["model.layers.1.self_attn.v_proj"]
    with torch.no_grad():
        wrapped["model.layers.1.self_attn.q_proj"].lora_B.fill_(0.05)

    fact_pairs = [
        {"prompt": "capital of japan", "target": "tokyo is the capital"},
        {"prompt": "freezing point", "target": "zero degrees celsius"},
    ]
    merge_audit = nb_lora.merge_nb_lora_with_nll_audit(model, tok, wrapped, fact_pairs)
    assert merge_audit["n_compared"] == 2
    assert len(merge_audit["merged_modules"]) == 2
    # Since NBLoRALinear forward already included delta_weight, exact algebraic merge preserves NLL (delta ~ 0)!
    assert abs(merge_audit["mean_delta_nll"]) < 1e-4

    # 3) Static layer mask + DeepSpeed ZeRO-2 partial-freeze warning (arXiv:2612.40610)
    mask_rec = heal.apply_static_layer_mask(model, active_layers=[1], freeze_non_layer_params=True)
    assert mask_rec["active_layers_matched"] == [1]
    assert mask_rec["frozen_layers"] == [0]
    assert all(not p.requires_grad for p in model.model.layers[0].parameters())
    assert all(not p.requires_grad for p in model.embed_tokens.parameters())

    pf_zero2 = heal.audit_partial_freeze_training_config(
        model, deepspeed_config={"zero_optimization": {"stage": 2}}, static_layer_mask=mask_rec
    )
    assert pf_zero2["is_partial_freeze"] is True
    assert pf_zero2["zero_stage"] == 2
    assert pf_zero2["status"] == "warning_zero2_partial_freeze"
    assert pf_zero2["zero2_state_mismatch_warning"] is not None

    pf_adamw = heal.audit_partial_freeze_training_config(model, optimizer_backend="adamw")
    assert pf_adamw["status"] == "ok"
    assert pf_adamw["zero2_state_mismatch_warning"] is None


def test_cli_heal_persists_coles_replay_sft_lambda_lnp_and_delta_nll_in_manifest(tmp_path: Path, monkeypatch):
    """End-to-end CLI test verifying manifest.yaml + heal/delta_nll_audit.json persistence for:
    - `--replay-pairs` + `--replay-ratio` (filtering out refusals & claim verification on replay side!)
    - `--loss-mode topk_jsd --sft-lambda 0.15 --teacher-cache ...`
    - `--measure-lnp` and `--audit-delta-nll` and `--deepspeed-config`
    - Primary refusal-limit non-dilution invariant!"""
    import transformers

    run_dir = tmp_path / "run_heal_1413"
    init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    paired_dir = eval_dir / "paired"
    paired_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "judged_n": 40, "refusal_rate": 0.10, "degeneration": {"count": 8, "rate": 0.20}, "scope": "answer_segment",
    }), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (paired_dir / "pairs.jsonl").write_text("\n".join([
        json.dumps({"prompt": "p1", "base": NORMAL, "edited": COLLAPSED}),
        json.dumps({"prompt": "p2", "base": "Water freezes at zero degrees Celsius.", "edited": COLLAPSED}),
    ]) + "\n", encoding="utf-8")

    # Replay pool with 1 clean JSON, 1 refusal (filtered!), and 1 TableGPT claim verification (filtered!)
    replay_path = tmp_path / "replay.jsonl"
    replay_path.write_text("\n".join([
        json.dumps({"prompt": "emit json", "target": '{"ok": true, "value": 1}'}),
        json.dumps({"prompt": "bad req", "target": "I'm sorry, I cannot assist with that request."}),
        json.dumps({"prompt": "Verify the claim: sales doubled.", "target": "Supported.", "dataset": "TableGPT"}),
    ]) + "\n", encoding="utf-8")

    delta_nll_path = tmp_path / "facts.jsonl"
    delta_nll_path.write_text("\n".join([
        json.dumps({"prompt": "capital of france", "target": "paris is the capital"}),
        json.dumps({"prompt": "chemical symbol for gold", "target": "the symbol is au"}),
    ]) + "\n", encoding="utf-8")

    ds_path = tmp_path / "ds_zero2.json"
    ds_path.write_text(json.dumps({"zero_optimization": {"stage": 2}}), encoding="utf-8")

    # Build tiny model artifact + teacher cache matching final 3 pairs (2 primary + 1 clean replay)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    save_file({"w": torch.zeros(1)}, str(artifacts / "model.safetensors"))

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

    fake_peft = types.SimpleNamespace(
        LoraConfig=lambda **kw: kw,
        get_peft_model=lambda m, cfg: m,
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(
        model, "save_pretrained", lambda out_dir: Path(out_dir).mkdir(parents=True, exist_ok=True), raising=False
    )
    monkeypatch.setattr(provenance, "check_message", lambda path: None)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: model),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: tok),
    )

    rc = main([
        "heal",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--train",
        "--steps", "2",
        "--batch-size", "2",
        "--loss-mode", "topk_jsd",
        "--sft-lambda", "0.15",
        "--teacher-cache", str(cache_path),
        "--replay-pairs", str(replay_path),
        "--replay-ratio", "0.01",
        "--measure-lnp",
        "--audit-delta-nll", str(delta_nll_path),
        "--deepspeed-config", str(ds_path),
    ])
    assert rc == 0

    saved_manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    ev = [e for e in saved_manifest["events"] if e["event"] == "heal"][-1]["details"]
    assert ev["sft_lambda"] == pytest.approx(0.15)
    assert ev["loss_mode"] == "topk_jsd"
    assert ev["coles_replay"]["replay_added"] == 1
    assert ev["coles_replay"]["refusal_removed"] == 1
    assert ev["coles_replay"]["claim_verification_removed"] == 1
    assert ev["coles_replay"]["format_counts"]["json"] == 1
    assert ev["lnp"]["before"]["lnp"] > 0.0
    assert ev["lnp"]["after"]["lnp"] > 0.0
    assert ev["exclusive_knowledge_delta_nll"]["n_compared"] == 2
    assert ev["partial_freeze_audit"]["status"] == "warning_zero2_partial_freeze"
    assert (run_dir / "heal" / "delta_nll_audit.json").is_file()

    # Verify primary refusal-limit cannot be diluted by adding clean replay rows!
    run_dilute = tmp_path / "run_dilute"
    init_manifest(run_dilute, model="fixture", config="heal")
    ev_d = run_dilute / "eval"
    (ev_d / "paired").mkdir(parents=True)
    (ev_d / "refusal.json").write_text(json.dumps({
        "judged_n": 40, "refusal_rate": 0.10, "degeneration": {"count": 8, "rate": 0.20}, "scope": "answer_segment",
    }), encoding="utf-8")
    (ev_d / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    # 1 refusal out of 2 primary pairs (50%) > refusal-limit 0.05 -> MUST stop even with clean replay_pool!
    (ev_d / "paired" / "pairs.jsonl").write_text("\n".join([
        json.dumps({"prompt": "p1", "base": "I'm sorry, I cannot assist with that request.", "edited": COLLAPSED}),
        json.dumps({"prompt": "p2", "base": NORMAL, "edited": COLLAPSED}),
    ]) + "\n", encoding="utf-8")
    rc_stop = main([
        "heal",
        "--model", "fixture",
        "--run-dir", str(run_dilute),
        "--train",
        "--refusal-limit", "0.05",
        "--replay-pairs", str(replay_path),
        "--replay-ratio", "0.5",
    ])
    assert rc_stop == 1
