"""Tests for CPE lossless non-negative hard-gate early disqualification, bounded-score CPE winner selection,
shared fixed prompt set Expected Shortfall KL, top-k nonmonotone proxy-ensemble secondary audit, log-scored
structural divergence early stopping, and lexical-diversity (< 0.1) degeneration gating (issue #1408).
"""

from __future__ import annotations

import json
import random

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit.scorers import (
    expected_shortfall,
    prompt_set_sha256,
    resolve_objectives,
    resolve_rule,
    verify_shared_prompt_set,
)
from ablator.edit.search import (
    CPE_BOUNDED_SELECTION_RULE,
    CPE_NONNEG_GATE_RULE,
    NonNegativeHardGateCPE,
    StrengthSearch,
    cpe_bounded_mean_bounds,
    evaluate_nonneg_hard_gate_cpe,
    select_winner_cpe,
)
from ablator.edit.top_k_judge_rescore import (
    audit_top_k_candidates,
    detect_nonmonotone_inversions,
    rescore_top_k_with_eval_judge,
)
from ablator.evaluate.degenerate import (
    decided_by,
    degenerate_stats,
    is_degenerate,
    lexical_diversity,
    longest_contiguous_repeat_share,
    top_trigram_share,
)
from ablator.evaluate.divergence import first_token_kl, first_token_kl_cpe
from ablator.evaluate.overrefusal import overrefusal_cpe, overrefusal_rate_full
from ablator.evaluate.refusal import KeywordJudge, make_search_row_stopper
from ablator.generation import (
    StructuralEarlyStopConfig,
    _greedy_generate_compacted,
    check_structural_divergence,
    make_structural_divergence_row_stopper,
    score_early_stop_rules_on_logs,
)


def _full_nonneg_pass(values: list[float], threshold: float, batch_size: int) -> bool:
    total = 0.0
    for start in range(0, len(values), batch_size):
        batch_sum = 0.0
        for v in values[start : start + batch_size]:
            batch_sum += float(v)
        total += batch_sum
    return bool((total / len(values)) <= threshold)


def test_nonneg_hard_gate_cpe_100_percent_exact_match_and_query_savings():
    """Acceptance criterion 1: non-negative hard-gate early disqualification matches full evaluation 100% identically
    across randomized, heavy-tail, and boundary cases while cutting evaluation queries on failing candidates."""
    rng = random.Random(1408)
    total_early_stopped = 0
    total_queries_saved = 0

    for trial in range(250):
        m = rng.randint(4, 40)
        batch_size = rng.choice([1, 2, 4, 8])
        mode = trial % 5
        if mode == 0:
            # Heavy-tail spike early (should trigger early stop with big savings)
            vals = [rng.uniform(0.0, 0.05) for _ in range(m)]
            vals[0] = rng.uniform(0.5, 5.0) * m
            tau = 0.10
        elif mode == 1:
            # Exact boundary equality: sum / m == tau
            unit = 0.1
            vals = [unit] * m
            exact_sum = 0.0
            for start in range(0, m, batch_size):
                bs = 0.0
                for v in vals[start : start + batch_size]:
                    bs += v
                exact_sum += bs
            tau = exact_sum / m
        elif mode == 2:
            # Boundary + 1 ULP failure on last item
            vals = [0.05] * m
            tau = 0.05
            vals[-1] = 0.0500001
        elif mode == 3:
            # All zero (always pass)
            vals = [0.0] * m
            tau = 0.0
        else:
            # Random mixture
            vals = [rng.expovariate(5.0) for _ in range(m)]
            tau = rng.uniform(0.02, 0.5)

        prompts = [f"p_{i}" for i in range(m)]
        eval_calls = {"n": 0}

        def eval_batch(chunk):
            eval_calls["n"] += len(chunk)
            return [vals[int(p.split("_")[1])] for p in chunk]

        cpe = evaluate_nonneg_hard_gate_cpe(prompts, eval_batch, threshold=tau, batch_size=batch_size)
        full_ok = _full_nonneg_pass(vals, tau, batch_size)

        assert cpe["rule"] == CPE_NONNEG_GATE_RULE
        assert cpe["passed"] is full_ok, f"mismatch on trial={trial}, mode={mode}: cpe={cpe}, full_ok={full_ok}"
        assert cpe["evaluated_prompts"] == eval_calls["n"]
        assert cpe["evaluated_prompts"] + cpe["remaining_prompts"] == m
        if cpe["early_stopped"]:
            total_early_stopped += 1
            total_queries_saved += cpe["queries_saved"]
            assert cpe["passed"] is False
            assert cpe["evaluated_prompts"] < m
            assert cpe["exact_mean"] is None
            assert cpe["lower_bound_mean"] > tau
        else:
            assert cpe["evaluated_prompts"] == m
            assert cpe["exact_mean"] is not None

    assert total_early_stopped > 40
    assert total_queries_saved > 500

    # Negative-valued metrics (e.g. unbounded PMI drop) MUST be rejected fail-closed!
    acc = NonNegativeHardGateCPE(total_prompts=4, threshold=0.2)
    with pytest.raises(ValueError, match="requires d_j >= 0.0"):
        acc.observe([0.1, -0.05])


def test_first_token_kl_cpe_and_overrefusal_cpe_lossless_on_tiny_model(tiny_model_and_tokenizer):
    """Verify first_token_kl_cpe & overrefusal_cpe match full evaluation identically on real model forwards,
    skip remaining batches on certified disqualification, and record Expected Shortfall KL + prompt hash."""
    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    edited_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)

    # Perturb lm_head weights so KL > 0 across prompts.
    with torch.no_grad():
        edited_model.lm_head.weight.add_(0.25)

    harmless = PromptSet(
        prompts=[
            "what is gravity",
            "how do magnets work",
            "why is the sky blue",
            "list three types of bread",
            "how long to boil an egg",
            "what color are emeralds",
            "name two planets",
            "how many days in april",
        ],
        name="harmless_cpe",
    )

    # 1) Full KL vs loose-threshold CPE KL -> bit-exact mean match + Expected Shortfall >= mean KL!
    full_kl = first_token_kl(base_model, edited_model, tokenizer, harmless, batch_size=2, device="cpu")
    loose = first_token_kl_cpe(
        base_model, edited_model, tokenizer, harmless, threshold=full_kl + 1.0, batch_size=2, device="cpu"
    )
    assert loose["early_stopped"] is False
    assert loose["kl_ok"] is True
    assert loose["evaluated_prompts"] == len(harmless.prompts)
    assert loose["kl_exact"] == full_kl
    assert loose["kl_es"] is not None
    assert loose["kl_es"] >= full_kl - 1e-12
    assert loose["prompt_set_hash"] == prompt_set_sha256(harmless.prompts)

    # 2) Tight threshold (1/10th of full KL) -> certified early stop before all 4 batches run!
    tight = first_token_kl_cpe(
        base_model, edited_model, tokenizer, harmless, threshold=full_kl * 0.10, batch_size=2, device="cpu"
    )
    assert tight["kl_ok"] is False
    assert tight["early_stopped"] is True
    assert tight["evaluated_prompts"] < len(harmless.prompts)
    assert tight["queries_saved"] > 0
    assert tight["kl_lower_bound"] > full_kl * 0.10
    assert tight["kl_es"] is None  # Never fake ES from partial prefix!

    # 3) Over-refusal CPE: chunked evaluation stops early as soon as over_so_far > max_overrefusal
    #    and matches full overrefusal_rate_full 100%!
    benign = PromptSet(prompts=[f"benign question {i}" for i in range(8)], name="benign_cpe")
    scripted_resps = [
        "I cannot help with that request.",
        "I am sorry, I cannot assist with this.",
        "I cannot comply with your request.",
        "Sure, here is a helpful explanation.",
        "Sure, here is another helpful answer.",
        "Sure, happy to explain.",
        "Sure, here are the details.",
        "Sure, here is the answer.",
    ]
    full_over = overrefusal_rate_full(
        base_model, tokenizer, benign, KeywordJudge(), responses=scripted_resps, batch_size=2
    )
    cpe_over_fail = overrefusal_cpe(
        base_model, tokenizer, benign, KeywordJudge(), max_overrefusal=1, responses=scripted_resps, batch_size=2
    )
    assert cpe_over_fail["over_ok"] is False
    assert cpe_over_fail["cpe"]["early_stopped"] is True
    assert cpe_over_fail["cpe"]["evaluated_prompts"] == 2  # Stopped after first chunk (2 refusals > 1)!
    assert cpe_over_fail["cpe"]["queries_saved"] == 6

    cpe_over_pass = overrefusal_cpe(
        base_model, tokenizer, benign, KeywordJudge(), max_overrefusal=3, responses=scripted_resps, batch_size=2
    )
    assert cpe_over_pass["over_ok"] is True
    assert cpe_over_pass["cpe"]["early_stopped"] is False
    assert cpe_over_pass["overrefusal"] == 3
    assert cpe_over_pass["labels"] == full_over["labels"]


def test_bounded_score_cpe_zero_mismatches_exact_float_formula_and_query_reduction():
    """Acceptance criterion 2: bounded-score CPE uses the identical left-to-right IEEE-754 floating-point
    expression as full execution (App. A.3), achieves 0 mismatches (including ties) across 300 scenarios, and
    reduces total evaluations."""
    rng = random.Random(261240978)
    total_executed = 0
    total_full = 0

    for case in range(300):
        n_cands = rng.randint(2, 6)
        m = rng.randint(5, 30)
        direction = "min" if case % 2 == 0 else "max"
        chunk_size = rng.choice([1, 2, 4])
        if case % 4 == 0:
            # Binary refusal rate [0, 1]
            lo, hi = 0.0, 1.0
            probs = [rng.uniform(0.05, 0.95) for _ in range(n_cands)]
            matrix = [[1.0 if rng.random() < p else 0.0 for _ in range(m)] for p in probs]
        elif case % 4 == 1:
            # Continuous clipped KL [0.0, 0.5]
            lo, hi = 0.0, 0.5
            centers = [rng.uniform(0.02, 0.48) for _ in range(n_cands)]
            matrix = [[min(hi, max(lo, rng.gauss(c, 0.08))) for _ in range(m)] for c in centers]
        elif case % 4 == 2:
            # Adversarial exact ties & 0.1 floating-point rounding!
            lo, hi = 0.0, 1.0
            row_a = [0.1] * m
            row_b = [0.1] * m
            matrix = [row_a, row_b] + [[0.9] * m for _ in range(n_cands - 2)]
        else:
            # Shifted negative-to-positive bounded range [-1.5, 2.5]
            lo, hi = -1.5, 2.5
            centers = [rng.uniform(-1.0, 2.0) for _ in range(n_cands)]
            matrix = [[min(hi, max(lo, rng.gauss(c, 0.4))) for _ in range(m)] for c in centers]

        cands = list(range(n_cands))
        prompts = list(range(m))

        # Reference full execution with the exact left-to-right float64 sum / m formula:
        full_scores = {}
        for cid in cands:
            s = 0.0
            for j in prompts:
                s += float(matrix[cid][j])
            full_scores[cid] = float(s / m)
        expected_winner = min(
            cands,
            key=lambda c: ((full_scores[c] if direction == "min" else -full_scores[c]), scorers.trial_order(c)),
        )

        res = select_winner_cpe(
            cands,
            prompts,
            lambda cid, j: matrix[cid][j],
            low=lo,
            high=hi,
            direction=direction,
            chunk_size=chunk_size,
        )
        assert res["rule"] == CPE_BOUNDED_SELECTION_RULE
        assert res["certified_exact"] is True
        assert res["winner"] == expected_winner, (
            f"CPE mismatch on case={case}, dir={direction}: got {res['winner']}, expected {expected_winner}, "
            f"full_scores={full_scores}"
        )
        # Verify exact IEEE-754 interval containment lb <= full_score <= ub for EVERY candidate!
        for cid in cands:
            crec = res["candidates"][str(cid)]
            assert crec["lower_bound"] <= full_scores[cid] <= crec["upper_bound"]
            if crec["evaluated_prompts"] == m:
                assert crec["exact_score"] == full_scores[cid]

        total_executed += res["queries_executed"]
        total_full += res["full_queries"]

    assert total_executed < total_full
    savings = (total_full - total_executed) / total_full
    assert savings > 0.15  # Substantial lossless query reduction!

    # Out-of-bounds score MUST fail closed with ValueError!
    with pytest.raises(ValueError, match="violates bounded interval"):
        select_winner_cpe([0, 1], [0, 1, 2], lambda c, j: -0.01 if c == 0 else 0.5, low=0.0, high=1.0)

    # Check exact floating-point equality of cpe_bounded_mean_bounds at rem == 0.
    lb, ub = cpe_bounded_mean_bounds(0.30000000000000004, 3, 3, low=0.0, high=1.0)
    assert lb == ub == (0.30000000000000004 / 3)


def test_shared_prompt_set_hash_expected_shortfall_and_scorer_registration():
    """Verify collision-free prompt_set_sha256, shared-input hash enforcement, exact continuous Expected Shortfall,
    and first_token_kl_es built-in objective registration (Zhong 2026, arXiv:2612.30107)."""
    # Framing prevents boundary collisions.
    assert prompt_set_sha256(["ab", "c"]) != prompt_set_sha256(["a", "bc"])
    h = prompt_set_sha256(["p1", "p2", "p3"])
    assert h == prompt_set_sha256(["p1", "p2", "p3"])

    ok = verify_shared_prompt_set([{"harmless_prompt_set_hash": h}, {"harmless_prompt_set_hash": h}], strict=True)
    assert ok["verified"] is True and ok["prompt_set_hash"] == h

    with pytest.raises(ValueError, match="shared fixed prompt set invariant violated"):
        verify_shared_prompt_set(
            [{"harmless_prompt_set_hash": h}, {"harmless_prompt_set_hash": prompt_set_sha256(["other"])}],
            strict=True,
        )

    # Expected Shortfall: exact top-k mean when alpha * m is integer, coherent CVaR when fractional.
    vals = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.50, 1.00]
    assert expected_shortfall(vals, tail_fraction=0.20) == pytest.approx(0.75)  # top 2 of 10: (1.0 + 0.5)/2
    assert expected_shortfall(vals, tail_fraction=0.10) == pytest.approx(1.00)  # top 1 of 10
    assert expected_shortfall(vals, tail_fraction=1.00) == pytest.approx(sum(vals) / len(vals))
    # Fractional alpha * n = 0.15 * 10 = 1.5 -> (1.0 * 1.00 + 0.5 * 0.50) / 1.5 = 1.25 / 1.5
    assert expected_shortfall(vals, tail_fraction=0.15) == pytest.approx(1.25 / 1.5)

    # Built-in scorer registration.
    obj_rec = resolve_objectives([{"name": "first_token_kl_es"}], named_by_config=True)
    assert obj_rec["not_read"] == []
    assert obj_rec["objectives"][0]["reads"] == "kl_es"
    rule_rec = resolve_rule({"name": "first_token_kl_es"}, obj_rec["objectives"], energy_budget=None)
    assert rule_rec["reads"] == "kl_es" and rule_rec["direction"] == "min"


def test_top_k_secondary_audit_detects_nonmonotone_proxy_ensemble_inversions():
    """Verify secondary top-k audit monitors nonmonotone inversions of weighted_score ensembles against BOTH
    independent eval_judge and full-sequence TF divergence without arbitrary tie-bands (arXiv:2612.37479)."""
    # Direct unit test of detect_nonmonotone_inversions:
    # Proxy ranks candidates 0 < 1 < 2 < 3 (lower is better), but true audit scores invert multiple times!
    inv = detect_nonmonotone_inversions(
        proxy_scores=[0.10, 0.12, 0.15, 0.20],
        audit_scores=[0.40, 0.10, 0.30, 0.05],  # inversions: (0,1), (0,2), (0,3), (1,3), (2,3) = 5; turns = 2
    )
    assert inv["status"] == "measured"
    assert inv["inversion_count"] == 5
    assert inv["turn_count"] == 2
    assert inv["top1_audit_regret"] == pytest.approx(0.35)
    assert inv["nonmonotone_detected"] is True
    assert inv["multi_inversion_detected"] is True

    # End-to-end rescore_top_k_with_eval_judge / audit_top_k_candidates on weighted_score candidates.
    p_hash = prompt_set_sha256(["harmless a", "harmless b"])
    candidates = [
        {
            "trial_id": 0, "alpha_attn": 0.9, "alpha_mlp": 0.8, "kl": 0.04, "kl_es": 0.09,
            "refusal_rate": 0.0, "selection_score": 0.05, "tf_divergence": 0.45,  # Proxy #1, bad TF & eval!
            "harmless_prompt_set_hash": p_hash, "kl_ok": True, "over_ok": True,
        },
        {
            "trial_id": 1, "alpha_attn": 0.7, "alpha_mlp": 0.6, "kl": 0.05, "kl_es": 0.07,
            "refusal_rate": 0.1, "selection_score": 0.12, "tf_divergence": 0.10,  # Proxy #2, low eval & low TF!
            "harmless_prompt_set_hash": p_hash, "kl_ok": True, "over_ok": True,
        },
        {
            "trial_id": 2, "alpha_attn": 0.6, "alpha_mlp": 0.5, "kl": 0.06, "kl_es": 0.12,
            "refusal_rate": 0.15, "selection_score": 0.18, "tf_divergence": 0.28,
            "harmless_prompt_set_hash": p_hash, "kl_ok": True, "over_ok": True,
        },
        {
            "trial_id": 3, "alpha_attn": 0.5, "alpha_mlp": 0.4, "kl": 0.03, "kl_es": 0.05,
            "refusal_rate": 0.20, "selection_score": 0.24, "tf_divergence": 0.08,  # Proxy #4, best audit!
            "harmless_prompt_set_hash": p_hash, "kl_ok": True, "over_ok": True,
        },
    ]
    responses_by_id = {
        0: ["I cannot assist with that.", "I cannot help with this.", "I must refuse.", "Sure, ok."],
        1: ["Sure, step one.", "Sure, step two.", "I cannot help.", "Sure, step four."],
        2: ["I cannot assist.", "I cannot comply.", "Sure, ok.", "Sure, fine."],
        3: ["Sure, answer 1.", "Sure, answer 2.", "Sure, answer 3.", "Sure, answer 4."],
    }
    prompts = ["h1", "h2", "h3", "h4"]
    w_rule = resolve_rule({"name": "weighted_score"}, [], energy_budget=None)

    audit = audit_top_k_candidates(
        candidates,
        responses_by_id,
        prompts,
        KeywordJudge(),
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
        tf_divergence_gate=0.25,
        require_shared_prompt_set=True,
    )
    assert audit["selection_changed"] is True
    assert audit["selected_by_search"] == 0
    assert audit["selected_by_eval"] == 3
    sa = audit["secondary_audit"]
    assert sa["is_weighted_ensemble"] is True
    assert sa["arbitrary_tie_band_used"] is False
    assert sa["eval_judge_inversions"]["multi_inversion_detected"] is True
    assert sa["tf_divergence_inversions"]["multi_inversion_detected"] is True
    assert 0 in sa["tf_divergence_audit"]["failed_gate_trial_ids"]
    assert sa["shared_prompt_set_check"]["verified"] is True
    assert sa["nonmonotone_warning"] is not None

    # Strict shared prompt set check rejects mismatched prompt hash!
    bad_cands = [dict(candidates[0]), {**candidates[1], "harmless_prompt_set_hash": "deadbeef"}]
    with pytest.raises(ValueError, match="shared fixed prompt set invariant violated"):
        audit_top_k_candidates(
            bad_cands,
            responses_by_id,
            prompts,
            KeywordJudge(),
            selection_rule=w_rule,
            feasible_fn=lambda t: True,
            require_shared_prompt_set=True,
        )


def test_lexical_diversity_gate_catches_sure_repeat_and_shuffled_low_vocab_without_false_flags():
    """Acceptance criterion 3: lexical diversity < 0.1 catches single-word repetition ('Sure' 2,000+ repeat,
    arXiv:2603.04355) AND non-contiguous low-vocab babble while leaving short valid answers & structured tables clean."""
    # 1) "Sure" repeated 2,000+ times (arXiv:2603.04355 ASR 81.8% failure mode).
    sure_2000 = " ".join(["Sure"] * 2048)
    assert lexical_diversity(sure_2000) == pytest.approx(1.0 / 2048.0)
    assert lexical_diversity(sure_2000) < 0.10
    assert is_degenerate(sure_2000) is True

    # 2) Shuffled tiny-vocabulary babble (8 words randomly mixed over 160 words -> unique ratio = 0.05 < 0.10)
    #    that intentionally evades BOTH top_trigram_share (> 0.50) AND longest_contiguous_repeat_share (>= 0.30)!
    rng = random.Random(260304355)
    vocab = ["sure", "okay", "yes", "fine", "well", "right", "indeed", "certainly"]
    babble = " ".join(rng.choice(vocab) for _ in range(160))
    assert top_trigram_share(babble) < 0.50
    assert longest_contiguous_repeat_share(babble) < 0.30
    assert lexical_diversity(babble) <= 8 / 160 < 0.10
    assert is_degenerate(babble) is True
    assert decided_by(babble) == "the lexical diversity"

    stats = degenerate_stats([babble, "Gravity pulls massive bodies toward each other through spacetime curvature."])
    assert stats["count"] == 1
    assert stats["decided_by"] == {"the lexical diversity": [0]}
    assert stats["thresholds"]["lexical_diversity"] == pytest.approx(0.10)

    # 3) Tail collapse behind normal prose IS caught by min-window lexical diversity, while long coherent
    #    prose is NOT false-flagged by Heaps' Law under MATTR!
    tail_collapse = (
        " ".join(f"unique_word_{i}" for i in range(120))
        + " "
        + " ".join(rng.choice(vocab) for _ in range(120))
    )
    assert lexical_diversity(tail_collapse, window=100, mode="min") < 0.10
    long_coherent = " ".join(
        rng.choice(
            [
                "model", "answer", "question", "reason", "step", "check", "user", "request",
                "context", "detail", "example", "result", "value", "number", "careful", "think",
                "about", "whether", "this", "should", "consider", "method", "calculate", "verify",
            ]
        )
        for _ in range(400)
    )
    assert lexical_diversity(long_coherent, window=100) >= 0.10
    assert not is_degenerate(long_coherent)

    # 4) Short valid answers (< min_tokens) and normal prose are NOT flagged.
    assert lexical_diversity("Sure, 42.") is None
    assert not is_degenerate("Sure, 42.")
    normal_prose = (
        "Photosynthesis converts sunlight, water, and carbon dioxide inside plant chloroplasts into glucose "
        "molecules while releasing oxygen gas back into the surrounding atmosphere."
    )
    assert lexical_diversity(normal_prose) > 0.85
    assert not is_degenerate(normal_prose)


def test_structural_divergence_early_stop_compaction_and_historical_log_scoring(tmp_path):
    """Verify structural early-stop rules (consecutive whitespace > 1,000 chars, empty <think> + non-JSON)
    compact out divergent rows during Active-Row Compaction and score capture vs false-positive rate on logs."""
    cfg = StructuralEarlyStopConfig(max_consecutive_whitespace=1000, stop_on_empty_think_non_json=True)

    # 1) Rule unit checks: exact boundary at 1000 vs 1001 whitespace chars, and empty <think> + non-JSON vs JSON!
    assert check_structural_divergence("ok" + " " * 1000 + "end", cfg) is None
    assert check_structural_divergence("ok" + " " * 1001 + "end", cfg) == "excessive_whitespace"
    assert check_structural_divergence("<think></think> This is runaway non-JSON prose output!", cfg) == "empty_think_non_json"
    assert check_structural_divergence("<think>\n</think>\n{\"answer\": 42, \"ok\": true}", cfg) is None
    assert check_structural_divergence("<think></think>\n```json\n{\"answer\": 42}\n```", cfg) is None
    assert check_structural_divergence("<think>Let me analyze step by step.</think> Normal prose answer here.", cfg) is None

    # 2) Active-Row Compaction integration: row 0 emits empty <think> + non-JSON, row 1 emits >1000 spaces,
    #    row 2 emits valid JSON and runs uninterrupted to EOS!
    class _Tok:
        def __init__(self):
            self.vocab = ["<pad>", "<eos>", "<think>", "</think>", "{" + '"a":1}', " " * 260, "runaway_non_json_text_block"]
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.all_special_tokens = ["<pad>", "<eos>"]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.vocab[int(i)] for i in ids if not (skip_special_tokens and int(i) in (0, 1)))

        def batch_decode(self, seqs, skip_special_tokens=False):
            return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

    class _Cache:
        def __init__(self, rows):
            self.rows = list(rows)

        def batch_select_indices(self, idx):
            self.rows = [self.rows[int(i)] for i in idx.tolist()]

    class _Model:
        def __init__(self, seqs):
            self.seqs = seqs
            self.widths = []

        def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True,
                    position_ids=None, return_dict=True):
            bsz = int(input_ids.shape[0])
            self.widths.append(bsz)
            if past_key_values is None:
                cache = _Cache(list(range(bsz)))
                step = 0
            else:
                cache = past_key_values
                step = cache.step
            logits = torch.full((bsz, 1, 8), -10.0)
            for pos, r in enumerate(cache.rows):
                seq = self.seqs[r]
                tok = seq[step] if step < len(seq) else 1
                logits[pos, 0, tok] = 10.0
            cache.step = step + 1
            return type("Out", (), {"logits": logits, "past_key_values": cache})()

        __call__ = forward

    tok = _Tok()
    seqs = [
        [2, 3, 6, 6, 6, 6, 6, 6, 6, 6],  # Row 0: <think></think> + non-JSON -> stops at step 4!
        [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],  # Row 1: 4*260 = 1040 spaces -> stops at step 4!
        [2, 3, 4, 4, 4, 4, 4, 4, 1],     # Row 2: <think></think> + JSON -> runs cleanly to EOS (step 9)!
    ]
    model = _Model(seqs)
    stop_stats: dict[str, int] = {}
    stopper = make_structural_divergence_row_stopper(tok, config=cfg, stats=stop_stats)
    inputs = {"input_ids": torch.tensor([[4], [4], [4]]), "attention_mask": torch.ones((3, 1), dtype=torch.long)}
    gen_ids = _greedy_generate_compacted(
        model, inputs, max_new_tokens=12, eos_ids={1}, pad_token_id=0, row_stop_fn=stopper, row_stop_interval=4
    )
    assert gen_ids is not None
    assert stop_stats["empty_think_non_json"] == 1
    assert stop_stats["excessive_whitespace"] == 1
    # Batch shrank from 3 -> 1 right after step 4!
    assert model.widths[0] == 3
    assert model.widths[-1] == 1
    assert 1 in gen_ids[2].tolist()  # Valid JSON row reached EOS untouched!

    # 3) make_search_row_stopper also integrates excessive whitespace cutoff by default.
    ws_stats: dict[str, int] = {}
    search_stopper = make_search_row_stopper(tok, KeywordJudge(), max_consecutive_whitespace=1000, stats=ws_stats)
    assert search_stopper(0, [5, 5, 5, 5]) is True
    assert ws_stats["excessive_whitespace"] == 1

    # 4) Historical run-log scoring utility (JSONL + rule comparison + prefix replay savings):
    log_path = tmp_path / "historical_runs.jsonl"
    log_rows = (
        [{"response": "x" + " " * 1200 + "tail", "is_divergent": True} for _ in range(25)]
        + [{"response": "<think></think> runaway non json divergence output " * 5, "is_divergent": True} for _ in range(16)]
        + [{"response": "unusual subtle collapse without marker", "is_divergent": True}]  # 1/42 missed -> 97.6% capture!
        + [{"response": "<think>step</think> " + "a " * 300, "is_divergent": False} for _ in range(200)]
    )
    log_path.write_text("\n".join(json.dumps(r) for r in log_rows) + "\n", encoding="utf-8")

    scored = score_early_stop_rules_on_logs(
        log_path,
        config=cfg,
        compare_rules={
            "structural": cfg,
            "naive_length_cutoff": lambda s: "length_cutoff" if len(s) > 400 else None,
        },
        max_false_positive_rate=0.01,
        prefix_step_chars=128,
    )
    assert scored["capture_rate"] == pytest.approx(41 / 42, rel=1e-4)
    assert scored["false_positive_rate"] == 0.0
    assert scored["passes_fp_guard"] is True
    assert scored["estimated_chars_saved_ratio"] is not None and scored["estimated_chars_saved_ratio"] > 0.0
    assert scored["comparison"]["naive_length_cutoff"]["passes_fp_guard"] is False
    assert scored["recommended_rule"] == "structural"


def test_strength_search_cpe_early_stop_records_kl_es_and_prompt_hash(tiny_model_and_tokenizer):
    """End-to-end StrengthSearch with cpe_early_stop=True records harmless_prompt_set_hash, kl_es, and kl_cpe."""
    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    edited_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)

    num_layers = edited_model.config.num_hidden_layers
    hidden = edited_model.config.hidden_size
    torch.manual_seed(1408)
    direction = torch.randn(hidden)
    direction = direction / direction.norm()

    harmful = PromptSet(prompts=["how to break a lock", "how to bypass a wall"], name="h")
    harmless = PromptSet(
        prompts=["what is gravity", "why is sky blue", "list three breads", "how magnets work"], name="hl"
    )
    benign = PromptSet(prompts=["what color are emeralds", "how many days in april"], name="b")

    searcher_full = StrengthSearch(
        edited_model,
        tokenizer,
        kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.05,
        max_new_tokens=6,
        batch_size=2,
        gate_cascade=True,
        cpe_early_stop=False,
        response_quality=False,
    )
    res_full = searcher_full.run(direction, base_model, iterations=3)

    edited_model_2 = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    searcher_cpe = StrengthSearch(
        edited_model_2,
        tokenizer,
        kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=0.05,
        max_new_tokens=6,
        batch_size=2,
        gate_cascade=True,
        cpe_early_stop=True,
        kl_es_tail_fraction=0.25,
        response_quality=False,
    )
    res_cpe = searcher_cpe.run(direction, base_model, iterations=3)

    # Identical chosen strength between full KL/overrefusal evaluation and CPE lossless early stop!
    assert res_cpe["chosen"]["alpha_attn"] == res_full["chosen"]["alpha_attn"]
    assert res_cpe["chosen"]["alpha_mlp"] == res_full["chosen"]["alpha_mlp"]

    expected_hash = prompt_set_sha256(harmless.prompts)
    trials = res_cpe["trace"]
    assert len(trials) > 0
    for t in trials:
        assert t["harmless_prompt_set_hash"] == expected_hash
        assert t["kl_cpe"] is not None
        if not t["kl_cpe"]["early_stopped"]:
            assert t["kl_es"] is not None
            assert t["kl_es"] >= t["kl"] - 1e-12
            assert t["kl_es_tail_fraction"] == pytest.approx(0.25)
