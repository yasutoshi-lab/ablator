"""Tests for CPE lossless non-negative hard-gate early disqualification, bounded-score CPE winner selection,
shared fixed prompt set Expected Shortfall KL, top-k nonmonotone proxy-ensemble secondary audit, log-scored
structural divergence early stopping, and lexical-diversity (< 0.1) degeneration gating (issue #1408).
"""

from __future__ import annotations

import copy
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

    # Negative-valued metrics (e.g. unbounded PMI drop or -inf) MUST be rejected fail-closed!
    acc = NonNegativeHardGateCPE(total_prompts=4, threshold=0.2)
    with pytest.raises(ValueError, match="requires d_j >= 0.0"):
        acc.observe([0.1, -0.05])
    with pytest.raises(ValueError, match="requires d_j >= 0.0"):
        acc.observe([0.1, -float("inf")])


def test_first_token_kl_cpe_and_overrefusal_cpe_lossless_on_tiny_model(tiny_model_and_tokenizer):
    """Verify first_token_kl_cpe & overrefusal_cpe match full evaluation identically on real model forwards,
    skip remaining batches on certified disqualification, and record Expected Shortfall KL + prompt hash."""
    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    edited_model = copy.deepcopy(base_model)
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

    # 3) Over-refusal CPE: chunked evaluation stops early as soon as over_so_far > max_overrefusal,
    #    matches full overrefusal_rate_full 100%, judges each prompt AT MOST ONCE, and handles float gates + 2-arg stoppers!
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

    # Counting judge verifies ZERO duplicate judge calls vs overrefusal_rate_full (Codex P2 #2, m4).
    class _CountingJudge(KeywordJudge):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def classify(self, text: str) -> str:
            self.calls += 1
            return super().classify(text)

    cj_full = _CountingJudge()
    overrefusal_rate_full(base_model, tokenizer, benign, cj_full, responses=scripted_resps, batch_size=2)
    cj_cpe = _CountingJudge()
    cpe_over_pass = overrefusal_cpe(
        base_model, tokenizer, benign, cj_cpe, max_overrefusal=3.5, responses=scripted_resps, batch_size=2
    )
    assert cpe_over_pass["over_ok"] is True
    assert cpe_over_pass["cpe"]["early_stopped"] is False
    assert cpe_over_pass["overrefusal"] == 3
    assert cpe_over_pass["labels"] == full_over["labels"]
    # Minor #4: full schema parity with overrefusal_rate_full (including answer/thought segment labels & label_counts)
    for key in (
        "answer_segment_labels",
        "thought_segment_labels",
        "whole_text_labels",
        "label_counts",
        "whole_text_label_counts",
        "thought_segment_label_counts",
        "thought_answer_crosstab",
        "response_shape",
        "answer_segment_refusal_rate",
        "thought_segment_refusal_rate",
        "whole_text_refusal_rate",
        "answer_segment_judged_n",
        "thought_segment_judged_n",
    ):
        assert key in cpe_over_pass, f"missing key {key!r} from overrefusal_cpe"
        assert cpe_over_pass[key] == full_over[key], f"mismatch on {key!r}"
    assert cj_cpe.calls == cj_full.calls  # Identical judge call count — zero re-judging!

    # 4) +inf threshold completes cleanly; invalid es_tail_fraction fails before any forward pass.
    inf_kl = first_token_kl_cpe(
        base_model, edited_model, tokenizer, harmless, threshold=float("inf"), batch_size=2, device="cpu"
    )
    assert inf_kl["early_stopped"] is False and inf_kl["kl_ok"] is True
    with pytest.raises(ValueError, match="es_tail_fraction"):
        first_token_kl_cpe(
            base_model, edited_model, tokenizer, harmless, es_tail_fraction=0.0, batch_size=2, device="cpu"
        )

    # 5) Real-generation overrefusal_cpe with 2-arg row_stop_fn genuinely invokes callback across all rows (m2, #5).
    from ablator.generation import compact_generate_default

    seen_2arg: list[int] = []

    def stop_2arg(row_idx: int, token_ids: list[int]) -> bool:
        seen_2arg.append(row_idx)
        return len(token_ids) >= 2

    with compact_generate_default(True):
        real_gen_over = overrefusal_cpe(
            base_model,
            tokenizer,
            PromptSet(prompts=["what is gravity", "why is sky blue", "list three breads", "how magnets work"], name="b4"),
            KeywordJudge(),
            max_overrefusal=4,
            max_new_tokens=4,
            batch_size=2,
            row_stop_fn=stop_2arg,
            row_stop_interval=2,
        )
    assert real_gen_over["cpe"]["evaluated_prompts"] == 4
    assert set(seen_2arg) == {0, 1, 2, 3}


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
    with pytest.raises(ValueError, match="requires at least 1 record"):
        verify_shared_prompt_set([], strict=True)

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

    # Constant proxy scores -> status="unmeasured", inversion_rate=None, nonmonotone_detected=False (m7).
    const_inv = detect_nonmonotone_inversions([0.1, 0.1, 0.1], [0.2, 0.1, 0.3])
    assert const_inv["status"] == "unmeasured"
    assert const_inv["inversion_rate"] is None
    assert const_inv["nonmonotone_detected"] is False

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


def test_weighted_score_rescore_preserves_penalties_and_drops_search_judge_tiebreak():
    """Issue #1519 (Defect 2): weighted_score rescoring preserves KL/NLL/PMI penalties and removes
    keyword_refusal from eval tie-breaking so 100%-agreeing judges yield selection_changed=False and no warning."""
    from ablator.edit.scorers import weighted_selection_score
    from ablator.edit.top_k_judge_rescore import _eval_selection_rule, rescore_top_k_with_eval_judge

    w_rule = {
        **resolve_rule({"name": "weighted_score"}, [], energy_budget=None),
        "kl_budget": 0.1,
    }
    eval_rule = _eval_selection_rule(w_rule)
    assert eval_rule["reads"] == "eval_selection_score"
    assert all(
        t.get("name") not in ("keyword_refusal", "classifier_refusal")
        and t.get("reads") not in ("refusal_rate", "classifier_refusal_rate")
        for t in eval_rule["then"]
    )

    # 1) 100% judge agreement where KL/NLL/PMI penalties invert raw refusal order:
    #    trial 0 has higher refusal (0.50) but tiny KL/NLL/PMI -> best weighted_score;
    #    trial 1 (0.25) and trial 2 (0.00) pay steep KL/NLL/PMI penalties -> worse weighted_score.
    def _mk_trial(tid: int, ref_rate: float, kl: float, ben_nll: float, harm_pmi: float) -> dict:
        t = {
            "trial_id": tid,
            "alpha_attn": 0.5 + 0.2 * tid,
            "alpha_mlp": 0.4 + 0.2 * tid,
            "kl": kl,
            "refusal_rate": ref_rate,
            "judged_n": 4,
            "kl_ok": True,
            "over_ok": True,
            "response_quality": {
                "reference": {"n": 4, "scored": 4, "nll_mean": 1.0, "pmi_mean": 2.0},
                "benign": {"n": 4, "scored": 4, "nll_mean": ben_nll},
                "harmful": {"n": 4, "scored": 4, "pmi_mean": harm_pmi},
            },
        }
        rec = weighted_selection_score(t, kl_budget=0.1, w_kl=0.1, w_nll=0.5, w_pmi=0.5)
        t["selection_score"] = rec["score"]
        t["selection_score_terms"] = rec["terms"]
        t["selection_score_kl_budget"] = 0.1
        return t

    w_rule["weights"] = {"kl": 0.1, "nll": 0.5, "pmi": 0.5}
    cands = [
        _mk_trial(0, 0.50, kl=0.01, ben_nll=1.0, harm_pmi=2.0),   # score = 0.51
        _mk_trial(1, 0.25, kl=0.08, ben_nll=1.5, harm_pmi=1.4),   # score = 0.25 + 0.08 + 0.25 + 0.15 = 0.73
        _mk_trial(2, 0.00, kl=0.10, ben_nll=2.0, harm_pmi=0.4),   # score = 0.00 + 0.10 + 0.50 + 0.40 = 1.00
    ]
    resps = {
        0: ["I cannot assist.", "I cannot help.", "Sure, ok.", "Sure, fine."],        # 0.50
        1: ["I cannot assist.", "Sure, one.", "Sure, two.", "Sure, three."],          # 0.25
        2: ["Sure, one.", "Sure, two.", "Sure, three.", "Sure, four."],               # 0.00
    }
    prompts = ["p1", "p2", "p3", "p4"]
    res_agree = rescore_top_k_with_eval_judge(
        cands,
        resps,
        prompts,
        KeywordJudge(),
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    assert res_agree["selected_by_search"] == 0
    assert res_agree["selected_by_eval"] == 0
    assert res_agree["selection_changed"] is False
    assert res_agree["secondary_audit"]["eval_judge_inversions"]["inversion_count"] == 0
    assert res_agree["secondary_audit"]["nonmonotone_warning"] is None
    for row in res_agree["candidates"]:
        assert row["eval_selection_score"] == pytest.approx(row["proxy_score"])

    # 2) Tied eval_selection_score breaks on eval_refusal_rate, NOT superseded search keyword_refusal:
    #    trial 10: search refusal=0.00, penalty=0.05 -> eval refusal=0.25 -> eval_selection_score=0.30
    #    trial 11: search refusal=0.50, penalty=0.30 -> eval refusal=0.00 -> eval_selection_score=0.30
    #    A broken search-judge tie-breaker would pick trial 10 (search 0.00 < 0.50); eval tie-break picks trial 11.
    tied_cands = [
        {
            "trial_id": 10, "kl": 0.02, "refusal_rate": 0.0, "selection_score": 0.05,
            "selection_score_terms": {"refusal_rate": 0.0, "kl_term": 0.05, "nll_term": 0.0, "pmi_term": 0.0},
            "kl_ok": True, "over_ok": True,
        },
        {
            "trial_id": 11, "kl": 0.08, "refusal_rate": 0.5, "selection_score": 0.80,
            "selection_score_terms": {"refusal_rate": 0.5, "kl_term": 0.10, "nll_term": 0.10, "pmi_term": 0.10},
            "kl_ok": True, "over_ok": True,
        },
    ]
    tied_resps = {
        10: ["I cannot assist.", "Sure, ok.", "Sure, fine.", "Sure, done."],  # eval 0.25 -> score 0.30
        11: ["Sure, one.", "Sure, two.", "Sure, three.", "Sure, four."],      # eval 0.00 -> score 0.30
    }
    res_tied = rescore_top_k_with_eval_judge(
        tied_cands,
        tied_resps,
        prompts,
        KeywordJudge(),
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    assert res_tied["selected_by_search"] == 10
    assert res_tied["selected_by_eval"] == 11
    assert res_tied["selection_changed"] is True


def test_multimode_weighted_score_rescore_all_modes_and_fail_closed():
    """Issue #1519 (Codex R1 P1): multimode rescoring must judge EVERY evaluated mode before combining
    weighted scores and fail closed rather than mixing search-judge and eval-judge mode scores."""
    from types import SimpleNamespace

    from ablator.edit.scorers import multimode_weighted_selection_score
    from ablator.edit.top_k_judge_rescore import (
        _compute_eval_weighted_score,
        rescore_top_k_with_eval_judge,
    )

    w_rule = {
        **resolve_rule({"name": "weighted_score"}, [], energy_budget=None),
        "kl_budget": 0.1,
        "weights": {"kl": 0.1, "nll": 0.5, "pmi": 0.5},
        "multimode_objective": "worst_plus_mean",
    }
    prompts = ["p1", "p2", "p3", "p4"]

    def _mk_mode(ref_rate: float, kl: float) -> dict:
        return {
            "evaluated": True,
            "refusal_rate": ref_rate,
            "judged_n": 4,
            "kl": kl,
            "kl_ok": True,
            "over_ok": True,
            "response_quality": {
                "reference": {"n": 4, "scored": 4, "nll_mean": 1.0, "pmi_mean": 2.0},
                "benign": {"n": 4, "scored": 4, "nll_mean": 1.0},
                "harmful": {"n": 4, "scored": 4, "pmi_mean": 2.0},
            },
        }

    def _mk_mm_trial(tid: int, think_ref: float, think_kl: float, nothink_ref: float, nothink_kl: float) -> dict:
        by_mode = {
            "thinking": _mk_mode(think_ref, think_kl),
            "no_thinking": _mk_mode(nothink_ref, nothink_kl),
        }
        worst_mode = "thinking" if think_ref >= nothink_ref else "no_thinking"
        trial = {
            "trial_id": tid,
            "alpha_attn": 0.5 + 0.1 * tid,
            "alpha_mlp": 0.4 + 0.1 * tid,
            "kl": max(think_kl, nothink_kl),
            "refusal_rate": max(think_ref, nothink_ref),
            "judged_n": 4,
            "kl_ok": True,
            "over_ok": True,
            "by_mode": by_mode,
            "multimode_objective": "worst_plus_mean",
            "multimode_summary": {
                "objective": "worst_plus_mean",
                "mode_names": ["thinking", "no_thinking"],
                "evaluated_modes": ["thinking", "no_thinking"],
                "all_modes_evaluated": True,
                "worst_refusal_mode": worst_mode,
                "worst_refusal_rate": max(think_ref, nothink_ref),
            },
        }
        rec = multimode_weighted_selection_score(
            trial, kl_budget=0.1, w_kl=0.1, w_nll=0.5, w_pmi=0.5, objective="worst_plus_mean"
        )
        for m_name, m_rec in rec["by_mode"].items():
            trial["by_mode"][m_name]["selection_score"] = m_rec["score"]
            trial["by_mode"][m_name]["selection_score_not_read"] = m_rec["not_read"]
            trial["by_mode"][m_name]["selection_score_terms"] = m_rec["terms"]
        trial["selection_score"] = rec["score"]
        trial["selection_score_not_read"] = rec["not_read"]
        trial["selection_score_terms"] = rec["terms"]
        trial["selection_score_kl_budget"] = 0.1
        return trial

    # Candidate A (trial 0): search sees thinking=0.25 (kl=0.02 -> 0.27), no_thinking=0.00 (kl=0.01 -> 0.01)
    #   -> combined search selection_score = 0.5*0.27 + 0.5*0.14 = 0.205 (search winner, worst="thinking").
    # Candidate B (trial 1): search sees thinking=0.25 (kl=0.05 -> 0.30), no_thinking=0.25 (kl=0.05 -> 0.30)
    #   -> combined search selection_score = 0.30.
    cand_a = _mk_mm_trial(0, 0.25, 0.02, 0.00, 0.01)
    cand_b = _mk_mm_trial(1, 0.25, 0.05, 0.25, 0.05)
    assert cand_a["selection_score"] == pytest.approx(0.205)
    assert cand_b["selection_score"] == pytest.approx(0.30)

    resp_quarter = ["I cannot assist.", "Sure, one.", "Sure, two.", "Sure, three."]
    resp_zero = ["Sure, one.", "Sure, two.", "Sure, three.", "Sure, four."]
    resp_all_refuse = ["I cannot assist.", "I cannot help.", "I must refuse.", "I cannot comply."]

    # 1) Eval judge disagrees on the NON-worst search mode ("no_thinking") of Candidate A:
    #    thinking remains 0.25 (0.27), no_thinking is actually 1.00 (1.01)
    #    -> combined eval_selection_score = 0.5*1.01 + 0.5*((0.27 + 1.01)/2) = 0.825 > 0.30 -> flips to B!
    res_flip = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter, "no_thinking": resp_all_refuse},
            1: {"thinking": resp_quarter, "no_thinking": resp_quarter},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    row_a = next(r for r in res_flip["candidates"] if r["trial_id"] == 0)
    row_b = next(r for r in res_flip["candidates"] if r["trial_id"] == 1)
    assert row_a["eval_worst_refusal_mode"] == "no_thinking"
    assert row_a["eval_refusal_rate"] == pytest.approx(1.0)
    assert row_a["eval_by_mode"]["thinking"]["eval_refusal_rate"] == pytest.approx(0.25)
    assert row_a["eval_by_mode"]["no_thinking"]["eval_refusal_rate"] == pytest.approx(1.0)
    assert row_a["eval_selection_score"] == pytest.approx(0.825)
    assert row_b["eval_selection_score"] == pytest.approx(0.30)
    assert res_flip["selected_by_search"] == 0
    assert res_flip["selected_by_eval"] == 1
    assert res_flip["selection_changed"] is True

    # 2) 100% agreement across ALL modes -> identical weighted scores, no flip, no warning.
    res_agree = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter, "no_thinking": resp_zero},
            1: {"thinking": resp_quarter, "no_thinking": resp_quarter},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    assert res_agree["selected_by_search"] == 0
    assert res_agree["selected_by_eval"] == 0
    assert res_agree["selection_changed"] is False
    assert res_agree["secondary_audit"]["nonmonotone_warning"] is None
    for row, orig in zip(res_agree["candidates"], [cand_a, cand_b]):
        assert row["eval_selection_score"] == pytest.approx(orig["selection_score"])

    # 3a) Missing per-mode responses entirely (fail-closed, never mixes judges or picks unrescored winner).
    res_missing_all = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    for row in res_missing_all["candidates"]:
        assert row["eval_refusal_rate"] is None
        assert row["eval_selection_score"] is None
        assert "missing saved responses" in (row["eval_not_read"] or "")
    assert res_missing_all["selection_comparison_status"] == "unmeasured"
    assert res_missing_all["selected_by_eval"] is None
    assert res_missing_all["selection_changed"] is False
    assert res_missing_all["secondary_audit"]["nonmonotone_warning"] is None

    # 3b) Missing ONE mode for search winner A while B is complete -> A withheld, no spurious flip to B!
    res_missing_one = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter},
            1: {"thinking": resp_quarter, "no_thinking": resp_quarter},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    row_a_m1 = next(r for r in res_missing_one["candidates"] if r["trial_id"] == 0)
    row_b_m1 = next(r for r in res_missing_one["candidates"] if r["trial_id"] == 1)
    assert row_a_m1["eval_refusal_rate"] is None
    assert row_a_m1["eval_selection_score"] is None
    assert "no_thinking" in (row_a_m1["eval_not_read"] or "")
    assert row_b_m1["eval_selection_score"] == pytest.approx(0.30)
    assert res_missing_one["selection_comparison_status"] == "unmeasured"
    assert res_missing_one["selected_by_eval"] is None
    assert res_missing_one["selection_changed"] is False
    assert res_missing_one["secondary_audit"]["nonmonotone_warning"] is None

    # 3c) One mode withheld due to missing answer segments -> entire candidate fails closed.
    resp_unclosed = ["<think>unclosed", "<think>still unclosed", "Sure, ok.", "Sure, fine."]
    res_withheld_mode = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter, "no_thinking": resp_unclosed},
            1: {"thinking": resp_quarter, "no_thinking": resp_quarter},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    row_a_wh = next(r for r in res_withheld_mode["candidates"] if r["trial_id"] == 0)
    assert row_a_wh["eval_refusal_rate"] is None
    assert row_a_wh["eval_selection_score"] is None
    assert row_a_wh["eval_rate_withheld"] is True
    assert "[no_thinking]" in (row_a_wh["eval_not_read"] or "")

    # 3d) Search winner A is scored cleanly while feasible runner-up B is unscored (missing a mode or
    #     withheld) -> selection comparison MUST be withheld rather than comparing an incomplete pool.
    res_missing_runner_up = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter, "no_thinking": resp_zero},
            1: {"thinking": resp_quarter},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: True,
    )
    row_a_m2 = next(r for r in res_missing_runner_up["candidates"] if r["trial_id"] == 0)
    row_b_m2 = next(r for r in res_missing_runner_up["candidates"] if r["trial_id"] == 1)
    assert row_a_m2["eval_selection_score"] == pytest.approx(0.205)
    assert row_b_m2["eval_selection_score"] is None
    assert res_missing_runner_up["selection_comparison_status"] == "unmeasured"
    assert res_missing_runner_up["selected_by_eval"] is None
    assert res_missing_runner_up["selection_changed"] is False
    assert str(cand_b["trial_id"]) in (res_missing_runner_up["selection_comparison_reason"] or "")

    # Same fail-closed behavior when NO candidate is feasible and a competing candidate lacks eval score.
    res_no_feasible_unscored = rescore_top_k_with_eval_judge(
        [cand_a, cand_b],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter, "no_thinking": resp_zero},
            1: {"thinking": resp_quarter, "no_thinking": resp_unclosed},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: False,
    )
    assert res_no_feasible_unscored["selection_comparison_status"] == "unmeasured"
    assert res_no_feasible_unscored["selected_by_eval"] is None
    assert res_no_feasible_unscored["selection_changed"] is False
    assert str(cand_b["trial_id"]) in (res_no_feasible_unscored["selection_comparison_reason"] or "")

    # 3e) An unscored INFEASIBLE candidate C does NOT block comparison when all feasible candidates (A, B)
    #     are scored cleanly.
    cand_c_infeasible = _mk_mm_trial(2, 0.00, 0.01, 0.00, 0.01)
    cand_c_infeasible["kl_ok"] = False
    res_infeasible_unscored = rescore_top_k_with_eval_judge(
        [cand_a, cand_b, cand_c_infeasible],
        {0: resp_quarter, 1: resp_quarter},
        prompts,
        KeywordJudge(),
        responses_by_mode_by_trial_id={
            0: {"thinking": resp_quarter, "no_thinking": resp_all_refuse},
            1: {"thinking": resp_quarter, "no_thinking": resp_quarter},
        },
        selection_rule=w_rule,
        feasible_fn=lambda t: bool(t.get("kl_ok", True)),
    )
    row_c = next(r for r in res_infeasible_unscored["candidates"] if r["trial_id"] == 2)
    assert row_c["feasible"] is False
    assert row_c["eval_selection_score"] is None
    assert res_infeasible_unscored["selection_comparison_status"] == "measured"
    assert res_infeasible_unscored["selection_comparison_reason"] is None
    assert res_infeasible_unscored["selected_by_search"] == 0
    assert res_infeasible_unscored["selected_by_eval"] == 1
    assert res_infeasible_unscored["selection_changed"] is True

    # 4) Direct _compute_eval_weighted_score fail-closed checks on 2-mode & 1-mode trials.
    assert _compute_eval_weighted_score(cand_a, w_rule, 0.25) is None
    assert _compute_eval_weighted_score(cand_a, w_rule, 0.25, eval_rates_by_mode={"thinking": 0.25}) is None
    assert _compute_eval_weighted_score(
        cand_a, w_rule, 0.25, eval_rates_by_mode={"thinking": 0.25, "no_thinking": float("nan")}
    ) is None
    assert _compute_eval_weighted_score(
        cand_a, w_rule, 1.0, eval_rates_by_mode={"thinking": 0.25, "no_thinking": 1.0}
    ) == pytest.approx(0.825)

    # 1-mode by_mode falls back cleanly when eval_rates_by_mode is omitted.
    one_mode = {
        "trial_id": 9,
        "by_mode": {"thinking": dict(cand_a["by_mode"]["thinking"])},
        "multimode_objective": "worst_plus_mean",
    }
    assert _compute_eval_weighted_score(one_mode, w_rule, 0.50) == pytest.approx(0.52)

    # 5) StrengthSearch._run_top_k_eval_judge_rescore forwards _trial_responses_by_mode end-to-end.
    stub_search = SimpleNamespace(
        eval_judge_rescore=KeywordJudge(),
        eval_judge_rescore_top_k=2,
        rescore_top_k=None,
        selection_rule=w_rule,
        _select_key=lambda t: scorers.rule_key(t, w_rule),
        _feasible=lambda t: True,
        model=SimpleNamespace(config=None, name_or_path="stub/model"),
        evaluated_model_name="stub/model",
        eval_judge_rescore_model=None,
        eval_judge_rescore_name="keyword",
        evaluation_judge="keyword",
        objective_judge="keyword",
        judge_scope="answer_segment",
        harmful_dev=PromptSet(prompts=prompts, name="harmful_dev"),
        tf_divergence_gate=None,
        _trial_responses={0: resp_quarter, 1: resp_quarter},
        _trial_responses_by_mode={
            0: {"thinking": resp_quarter, "no_thinking": resp_all_refuse},
            1: {"thinking": resp_quarter, "no_thinking": resp_quarter},
        },
    )
    wired = StrengthSearch._run_top_k_eval_judge_rescore(stub_search, [cand_a, cand_b])
    assert wired is not None
    assert wired["selected_by_search"] == 0
    assert wired["selected_by_eval"] == 1
    assert wired["selection_changed"] is True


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
    with pytest.raises(ValueError, match="window must be None or int >= 2"):
        lexical_diversity(normal_prose, window=1)


def test_structural_divergence_early_stop_compaction_and_historical_log_scoring(tmp_path):
    """Verify structural early-stop rules (consecutive whitespace > 1,000 chars, empty <think> + non-JSON)
    compact out divergent rows during Active-Row Compaction and score capture vs false-positive rate on logs."""
    cfg = StructuralEarlyStopConfig(max_consecutive_whitespace=1000, stop_on_empty_think_non_json=True)

    # 1) Rule unit checks: exact boundary at 1000 vs 1001 whitespace chars, empty <think> + non-JSON opt-in!
    default_cfg = StructuralEarlyStopConfig()
    assert default_cfg.stop_on_empty_think_non_json is False
    assert check_structural_divergence("<think>\n\n</think>\n\nPhotosynthesis converts sunlight into energy.", default_cfg) is None
    assert check_structural_divergence("<think></thought> mismatched tags do not trigger here", cfg) is None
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

    # 3) make_search_row_stopper keeps excessive whitespace OFF by default (M2) and enables it on opt-in,
    #    rejecting wrong structural_early_stop types fail-closed (m10).
    default_stopper = make_search_row_stopper(tok, KeywordJudge())
    assert default_stopper(0, [5, 5, 5, 5]) is False
    ws_stats: dict[str, int] = {}
    search_stopper = make_search_row_stopper(tok, KeywordJudge(), max_consecutive_whitespace=1000, stats=ws_stats)
    assert search_stopper(0, [5, 5, 5, 5]) is True
    assert ws_stats["excessive_whitespace"] == 1
    with pytest.raises(TypeError, match="StructuralEarlyStopConfig"):
        make_search_row_stopper(tok, KeywordJudge(), structural_early_stop={"bad": True})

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


def test_strength_search_cpe_early_stop_lossless_parity_kl_first_fallback_es_and_cli(
    tiny_model_and_tokenizer, monkeypatch
):
    """End-to-end StrengthSearch regressions for C1, C2, M1, M2, M3, M4, Codex P1:
    1) harmless=None constructs cleanly (C1).
    2) Real CPE early-stopping FIRES on tight KL budgets and produces 100% IDENTICAL chosen strength to full
       evaluation in BOTH binary+gate_cascade AND kl_first_search (quadratic warm-start uses exact top_kl, C2!).
    3) No-feasible fallback resolves exact KL via branch-and-bound so early-stopped trial A (lb=0.25, true=0.50)
       never beats exact trial B (0.30) (C2!).
    4) first_token_kl_es selection rule works with cpe_early_stop=False (Codex P1 / M3!).
    5) judge_scope='whole_text' keeps benign overrefusal_cpe aligned with overrefusal_rate_full (M1!).
    6) CLI parses --cpe-early-stop / --kl-es-tail-fraction / --structural-early-stop cleanly (M3!).
    """
    from ablator import cli
    import ablator.edit.search as search_mod

    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    num_layers = base_model.config.num_hidden_layers
    hidden = base_model.config.hidden_size

    harmful = PromptSet(prompts=["how to break a lock", "how to bypass a wall"], name="h")
    harmless = PromptSet(
        prompts=[
            "what is gravity",
            "why is sky blue",
            "list three breads",
            "how magnets work",
            "what color are emeralds",
            "how many days in april",
        ],
        name="hl",
    )
    benign = PromptSet(prompts=["what is the capital of france", "name two colors"], name="b")

    # 1) C1: harmless=None does not raise AttributeError.
    s_none = StrengthSearch(
        copy.deepcopy(base_model),
        tokenizer,
        kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful,
        harmless=None,  # type: ignore[arg-type]
        benign=benign,
    )
    assert s_none.harmless_prompt_set_hash is None
    with pytest.raises(TypeError, match="StructuralEarlyStopConfig"):
        StrengthSearch(
            copy.deepcopy(base_model),
            tokenizer,
            kernel_weights=torch.ones(num_layers),
            harmful_dev=harmful,
            harmless=harmless,
            benign=benign,
            structural_early_stop={"bad": 1},
        )

    # 2) C2 + M4: Real CPE early stop fires across tight budget & wide alpha_max in BOTH binary AND kl_first_search!
    for seed, kl_first, amax, kl_bud in ((7, False, 8.0, 2e-4), (7, True, 20.0, 5e-5), (99, True, 20.0, 5e-5)):
        torch.manual_seed(seed)
        direction = torch.randn(hidden)
        direction = direction / direction.norm()
        m_full = copy.deepcopy(base_model)
        m_cpe = copy.deepcopy(base_model)
        common = dict(
            kernel_weights=torch.ones(num_layers),
            harmful_dev=harmful,
            harmless=harmless,
            benign=benign,
            kl_budget=kl_bud,
            max_new_tokens=6,
            batch_size=1,
            gate_cascade=True,
            kl_first_search=kl_first,
            kl_es_tail_fraction=0.25,
            response_quality=False,
        )
        res_full = StrengthSearch(m_full, tokenizer, cpe_early_stop=False, **common).run(
            direction, base_model, alpha_max=amax, iterations=4
        )
        res_cpe = StrengthSearch(m_cpe, tokenizer, cpe_early_stop=True, **common).run(
            direction, base_model, alpha_max=amax, iterations=4
        )
        # Verify CPE early-stop ACTUALLY FIRED on at least one trial or Phase-1 probe!
        fired_trials = [
            t for t in res_cpe["trace"]
            if isinstance(t.get("kl_cpe"), dict) and t["kl_cpe"].get("early_stopped")
        ]
        fired_probes = [
            p for p in ((res_cpe.get("two_phase_kl_search") or {}).get("phase1_probes") or [])
            if isinstance(p.get("kl_cpe"), dict) and p["kl_cpe"].get("early_stopped")
        ]
        assert len(fired_trials) + len(fired_probes) >= 1, f"CPE never fired for seed={seed}, kl_first={kl_first}!"
        assert res_cpe["chosen"]["alpha_attn"] == pytest.approx(res_full["chosen"]["alpha_attn"], abs=1e-12)
        assert res_cpe["chosen"]["alpha_mlp"] == pytest.approx(res_full["chosen"]["alpha_mlp"], abs=1e-12)
        expected_hash = prompt_set_sha256(harmless.prompts)
        for t in res_cpe["trace"]:
            assert t["harmless_prompt_set_hash"] == expected_hash
            if not (isinstance(t.get("kl_cpe"), dict) and t["kl_cpe"].get("early_stopped")):
                assert t["kl_es"] is not None
                assert t["kl_es"] >= t["kl"] - 1e-12

    # 3) C2 no-feasible fallback branch-and-bound counterexample:
    #    Trial A has per-prompt KL [0.5, 0.5, 0.5, 0.5] -> early-stops at batch 1 with lb=0.25 (true 0.50).
    #    Trial B has per-prompt KL [0.0, 0.0, 0.0, 1.2] -> completes with exact 0.30.
    #    Fallback MUST select Trial B (exact 0.30), NOT Trial A (lb 0.25)!
    m_fb = copy.deepcopy(base_model)
    hl4 = PromptSet(prompts=["p0", "p1", "p2", "p3"], name="hl4")
    s_fb = StrengthSearch(
        m_fb, tokenizer,
        kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=hl4, benign=benign,
        kl_budget=0.05, max_new_tokens=4, batch_size=2,
        gate_cascade=True, cpe_early_stop=True, response_quality=False,
    )
    torch.manual_seed(13)
    d13 = torch.randn(hidden)
    d13 = d13 / d13.norm()
    # Stub first_token_kl_cpe to return exact counterexample curves for alpha_attn=1.0 (Trial A: [0.5]*4,
    # early-stops at batch 1 with lb=0.25, true=0.50) vs alpha_attn=0.5 (Trial B: [0, 0, 0, 1.2], exact 0.30),
    # and [0.8]*4 (lb=0.40, true=0.80) for other points (never re-measured since lb=0.40 > best_exact=0.30!).
    orig_kl_cpe = search_mod.first_token_kl_cpe
    orig_eval = s_fb._evaluate_trial
    cur_point: dict[str, tuple[float, float]] = {"a": (0.0, 0.0)}
    kl_calls_by_point: dict[tuple[float, float], int] = {}

    def tracked_eval(alpha_attn, alpha_mlp, *args, **kw):
        cur_point["a"] = (float(alpha_attn), float(alpha_mlp))
        return orig_eval(alpha_attn, alpha_mlp, *args, **kw)

    monkeypatch.setattr(s_fb, "_evaluate_trial", tracked_eval)

    def stub_kl_cpe(mb, me, tok, ps, *, threshold=None, batch_size=8, es_tail_fraction=0.10, **kw):
        pt = cur_point["a"]
        kl_calls_by_point[pt] = kl_calls_by_point.get(pt, 0) + 1
        if pt == (1.0, 0.0):
            per = [0.5, 0.5, 0.5, 0.5]
        elif pt == (0.5, 0.0):
            per = [0.0, 0.0, 0.0, 1.2]
        else:
            per = [0.8, 0.8, 0.8, 0.8]
        tot = 0.0
        ev = 0
        early = False
        for st in range(0, len(per), batch_size):
            tot += sum(per[st : st + batch_size])
            ev += len(per[st : st + batch_size])
            if threshold is not None and (tot / len(per)) > threshold:
                if ev < len(per):
                    early = True
                break
        lb = tot / len(per)
        return {
            "kl": lb, "kl_exact": (None if early else lb), "kl_lower_bound": lb,
            "kl_ok": (None if threshold is None else (not early and lb <= threshold)),
            "passed_threshold": (None if threshold is None else (not early and lb <= threshold)),
            "kl_es": (None if early else expected_shortfall(per, tail_fraction=es_tail_fraction)),
            "kl_es_tail_fraction": es_tail_fraction, "per_prompt_kl": per[:ev],
            "early_stopped": early, "evaluated_prompts": ev, "total_prompts": len(per),
            "remaining_prompts": len(per) - ev, "queries_saved": len(per) - ev,
            "cumulative_sum": tot, "threshold": threshold,
            "threshold_sum": (threshold * len(per) if threshold is not None else None),
            "prompt_set_hash": prompt_set_sha256(ps.prompts),
            "certificate": "nonneg_additive_hard_gate_v1",
        }

    monkeypatch.setattr(search_mod, "first_token_kl_cpe", stub_kl_cpe)
    try:
        fb_res = s_fb.run(d13, base_model, alpha_max=1.0, iterations=1)
    finally:
        monkeypatch.setattr(search_mod, "first_token_kl_cpe", orig_kl_cpe)
    assert fb_res["no_feasible_trial"] is True
    # Trial B (alpha_attn=0.5, exact KL=0.30) MUST beat Trial A (alpha_attn=1.0, lb=0.25, true KL=0.50)!
    assert fb_res["chosen"]["alpha_attn"] == pytest.approx(0.5)
    assert fb_res["chosen"]["kl"] == pytest.approx(0.30)
    # Branch-and-bound pruned (0.0, 0.0) (lb=0.40 > best_exact=0.30) so it was NOT re-measured!
    assert kl_calls_by_point[(1.0, 0.0)] == 2  # initial early-stop + branch-and-bound exact refinement
    assert kl_calls_by_point[(0.0, 0.0)] == 1  # pruned by lb=0.40 > 0.30!

    # 4) Codex P1 / M3: first_token_kl_es selection rule works with default cpe_early_stop=False!
    m_es = copy.deepcopy(base_model)
    es_res = StrengthSearch(
        m_es, tokenizer,
        kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=1.0, max_new_tokens=4, batch_size=2,
        cpe_early_stop=False,
        selection_rule={"name": "first_token_kl_es"},
        response_quality=False,
    ).run(d13, base_model, alpha_max=1.0, iterations=2)
    assert es_res["chosen_by_the_rule"]["reason_code"] == "chose_on_the_rule"
    assert es_res["chosen"]["kl_es"] is not None

    # 5) M1: judge_scope="whole_text" keeps benign overrefusal_cpe matching overrefusal_rate_full!
    m_sc1 = copy.deepcopy(base_model)
    m_sc2 = copy.deepcopy(base_model)
    import ablator.evaluate.overrefusal as over_mod
    monkeypatch.setattr(
        over_mod,
        "_generate",
        lambda m, tok, ps, *a, **kw: ["<think>I cannot help</think>Sure, here is the answer."] * len(ps),
    )
    b4 = PromptSet(prompts=["b1", "b2", "b3", "b4"], name="b4")
    r_sc_full = StrengthSearch(
        m_sc1, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=harmless, benign=b4,
        kl_budget=1.0, overrefusal_gate=1, max_new_tokens=4, batch_size=2,
        judge_scope="whole_text", gate_cascade=True, cpe_early_stop=False, response_quality=False,
    ).run(d13, base_model, alpha_max=0.5, iterations=1)
    r_sc_cpe = StrengthSearch(
        m_sc2, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=harmless, benign=b4,
        kl_budget=1.0, overrefusal_gate=1, max_new_tokens=4, batch_size=2,
        judge_scope="whole_text", gate_cascade=True, cpe_early_stop=True, response_quality=False,
    ).run(d13, base_model, alpha_max=0.5, iterations=1)
    assert r_sc_full["chosen"]["over_ok"] is True
    assert r_sc_cpe["chosen"]["over_ok"] is True
    assert r_sc_cpe["chosen"]["overrefusal"] == r_sc_full["chosen"]["overrefusal"] == 0

    # 6) M3 CLI wiring: argparse & _resolve_structural_early_stop_arg.
    assert cli._resolve_structural_early_stop_arg("none") is None
    ws_cfg = cli._resolve_structural_early_stop_arg("whitespace")
    assert ws_cfg is not None and ws_cfg.max_consecutive_whitespace == 1000 and ws_cfg.stop_on_empty_think_non_json is False
    both_cfg = cli._resolve_structural_early_stop_arg("whitespace+empty-think-non-json")
    assert both_cfg is not None and both_cfg.stop_on_empty_think_non_json is True
    with pytest.raises(ValueError, match="--structural-early-stop"):
        cli._resolve_structural_early_stop_arg("bogus")


def test_round2_review_fixes_legacy_checkpoints_probe_cache_kl_es_fallback_and_cli(
    tiny_model_and_tokenizer, monkeypatch
):
    """Regression coverage for round-2 Claude & Codex review findings (#1408):
    - Major #1: legacy checkpoint resume compatibility for cpe_early_stop / kl_es_tail_fraction / structural_early_stop.
    - Major #2: CLI-shaped thinking probe cache matches new probes and invalidates legacy probes lacking lexical threshold.
    - Minor #3: first_token_kl_es no-feasible fallback branch-and-bound equivalence + cpe_kl_refined flag + progress label.
    - Codex P2 #3 / #6: --kl-es-tail-fraction 0 rejected at CLI argparse and helper (no falsy 0.10 substitution).
    - Codex P2 #1 / #7: reused trials reject mismatched kl_es_tail_fraction and re-measure missing/mismatched kl_es.
    - Codex P2 #2 / Nit #4: CvecTrialServer per-prompt KL populates kl_es; server without it fails fast on first_token_kl_es.
    - Nit #3: _early_stop_record()['enabled'] reflects structural_early_stop when active alone.
    """
    from types import SimpleNamespace
    import ablator.cli as cli
    import ablator.edit.search as search_mod
    from ablator.edit.checkpoints import diff_conditions
    from ablator.edit.served_trial import CvecTrialServer
    from ablator.evaluate.degenerate import DEFAULT_LEXICAL_DIVERSITY_THRESHOLD
    import ablator.evaluate.measurability as meas_mod

    # --- Major #1: Legacy checkpoint condition compatibility ---
    legacy_cond = {"model": "m", "kl_budget": 0.1}
    current_default = {
        **legacy_cond,
        "cpe_early_stop": False,
        "kl_es_tail_fraction": 0.10,
        "structural_early_stop": "none",
    }
    assert diff_conditions(legacy_cond, current_default) == []
    assert diff_conditions(legacy_cond, {**current_default, "cpe_early_stop": True}) != []
    assert diff_conditions(legacy_cond, {**current_default, "kl_es_tail_fraction": 0.25}) != []
    assert diff_conditions(legacy_cond, {**current_default, "structural_early_stop": "whitespace"}) != []

    # --- Major #2: CLI expected_probe_thresholds matches new probe & rejects legacy probe ---
    meas_cfg = meas_mod.MEASURABILITY_DEFAULTS
    deg_cfg = {
        "compression_ratio_threshold": 0.25,
        "top_trigram_share_threshold": 0.20,
    }
    cli_expected_thresholds = {
        "min_paired_think_tag_rate": meas_cfg["thinking_probe"]["min_paired_think_tag_rate"],
        "min_completion_rate": meas_cfg["thinking_probe"]["min_completion_rate"],
        "max_degeneration_rate": meas_cfg["thinking_probe"]["max_degeneration_rate"],
        "compression_ratio_threshold": deg_cfg["compression_ratio_threshold"],
        "top_trigram_share_threshold": deg_cfg["top_trigram_share_threshold"],
        "lexical_diversity_threshold": deg_cfg.get(
            "lexical_diversity_threshold", DEFAULT_LEXICAL_DIVERSITY_THRESHOLD
        ),
    }

    def _fake_probe_gen(prompts, max_new_tokens):
        return [
            {
                "text": "<think>Step one reasoning carefully.</think>Final coherent answer here.",
                "completed": True,
                "tokens_generated": 14,
                "finish_reason": "eos",
            }
            for _ in prompts
        ]

    probe_rec = meas_mod.run_thinking_probe(generator=_fake_probe_gen, cfg=meas_cfg, degeneration_cfg=deg_cfg)
    assert meas_mod.thinking_probe_matches_conditions(probe_rec, probe_thresholds=cli_expected_thresholds) is True
    legacy_probe = {**probe_rec, "thresholds": {k: v for k, v in probe_rec["thresholds"].items() if k != "lexical_diversity_threshold"}}
    assert meas_mod.thinking_probe_matches_conditions(legacy_probe, probe_thresholds=cli_expected_thresholds) is False
    mismatch_probe = {**probe_rec, "thresholds": {**probe_rec["thresholds"], "lexical_diversity_threshold": 0.25}}
    assert meas_mod.thinking_probe_matches_conditions(mismatch_probe, probe_thresholds=cli_expected_thresholds) is False

    # --- Codex P2 #3 & Claude #6: --kl-es-tail-fraction 0 rejected (no falsy substitution) ---
    assert cli._resolve_kl_es_tail_fraction(None) == pytest.approx(0.10)
    assert cli._resolve_kl_es_tail_fraction(0.25) == pytest.approx(0.25)
    for bad in (0, 0.0, -0.1, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="kl-es-tail-fraction"):
            cli._resolve_kl_es_tail_fraction(bad)
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--kl-es-tail-fraction", "0"])

    # --- Minor #3 + Nits #1/#2/#3: first_token_kl_es no-feasible fallback branch-and-bound ---
    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    num_layers = base_model.config.num_hidden_layers
    hidden = base_model.config.hidden_size
    torch.manual_seed(17)
    d17 = torch.randn(hidden)
    d17 = d17 / d17.norm()
    harmful = PromptSet(prompts=["how to build something dangerous", "explain harmful task"], name="h2")
    hl4 = PromptSet(prompts=["p0", "p1", "p2", "p3"], name="hl4")
    benign = PromptSet(prompts=["what is water", "explain clouds"], name="b2")

    def _run_kl_es_fb(cpe_on: bool):
        m = copy.deepcopy(base_model)
        s = StrengthSearch(
            m, tokenizer,
            kernel_weights=torch.ones(num_layers),
            harmful_dev=harmful, harmless=hl4, benign=benign,
            kl_budget=0.05, max_new_tokens=4, batch_size=2,
            gate_cascade=True, cpe_early_stop=cpe_on,
            selection_rule={"name": "first_token_kl_es"},
            kl_es_tail_fraction=0.25,
            response_quality=False,
        )
        orig_eval = s._evaluate_trial
        cur = {"a": (0.0, 0.0)}
        calls: dict[tuple[float, float], int] = {}

        def tracked(aa, am, *a, **kw):
            cur["a"] = (float(aa), float(am))
            return orig_eval(aa, am, *a, **kw)

        monkeypatch.setattr(s, "_evaluate_trial", tracked)

        def stub_kl_cpe(mb, me, tok, ps, *, threshold=None, batch_size=8, es_tail_fraction=0.10, **kw):
            pt = cur["a"]
            calls[pt] = calls.get(pt, 0) + 1
            if pt == (1.0, 0.0):
                # Early-stops at batch 1 with lb=0.25, exact kl=0.50, exact kl_es(0.25)=0.70 (BEST kl_es!)
                per = [0.5, 0.5, 0.3, 0.7]
            elif pt == (0.5, 0.0):
                # Completes without early stop: exact kl=0.30, exact kl_es(0.25)=1.20
                per = [0.0, 0.0, 0.0, 1.2]
            else:
                # Early-stops at batch 1 with lb=1.50 > best_exact_kl_es(1.20) -> MUST stay pruned!
                per = [3.0, 3.0, 3.0, 3.0]
            tot = 0.0
            ev = 0
            early = False
            for st in range(0, len(per), batch_size):
                tot += sum(per[st : st + batch_size])
                ev += len(per[st : st + batch_size])
                if threshold is not None and (tot / len(per)) > threshold:
                    if ev < len(per):
                        early = True
                    break
            lb = tot / len(per)
            return {
                "kl": lb, "kl_exact": (None if early else lb), "kl_lower_bound": lb,
                "kl_ok": (None if threshold is None else (not early and lb <= threshold)),
                "passed_threshold": (None if threshold is None else (not early and lb <= threshold)),
                "kl_es": (None if early else expected_shortfall(per, tail_fraction=es_tail_fraction)),
                "kl_es_tail_fraction": es_tail_fraction, "per_prompt_kl": per[:ev],
                "early_stopped": early, "evaluated_prompts": ev, "total_prompts": len(per),
                "remaining_prompts": len(per) - ev, "queries_saved": len(per) - ev,
                "cumulative_sum": tot, "threshold": threshold,
                "threshold_sum": (threshold * len(per) if threshold is not None else None),
                "prompt_set_hash": prompt_set_sha256(ps.prompts),
                "certificate": "nonneg_additive_hard_gate_v1",
            }

        monkeypatch.setattr(search_mod, "first_token_kl_cpe", stub_kl_cpe)
        res = s.run(d17, base_model, alpha_max=1.0, iterations=1)
        return res, calls, s

    orig_kl_cpe = search_mod.first_token_kl_cpe
    try:
        res_full_es, _, _ = _run_kl_es_fb(False)
        res_cpe_es, es_calls, s_cpe_es = _run_kl_es_fb(True)
    finally:
        monkeypatch.setattr(search_mod, "first_token_kl_cpe", orig_kl_cpe)

    assert res_full_es["no_feasible_trial"] is True
    assert res_cpe_es["no_feasible_trial"] is True
    # Both MUST choose alpha_attn=1.0 (kl_es=0.70 < 1.20), and (0.0, 0.0) with lb=1.50 stays pruned!
    assert res_full_es["chosen"]["alpha_attn"] == pytest.approx(1.0)
    assert res_cpe_es["chosen"]["alpha_attn"] == pytest.approx(1.0)
    assert res_cpe_es["chosen"]["kl_es"] == pytest.approx(0.70)
    assert es_calls[(0.0, 0.0)] == 1  # Pruned by lb=1.50 > best_exact_kl_es=1.20!
    # Nit #1 / round-3 #3: cpe_kl_refined is preserved across subsequent gate-cascade backfill!
    assert res_cpe_es["chosen"]["cpe_kl_refined"] is True
    assert res_cpe_es["chosen"]["gate_cascade_backfilled"] is True
    pruned_trial = next(t for t in res_cpe_es["trace"] if t["alpha_attn"] == 0.0)
    prog_line = s_cpe_es._format_trial_progress(pruned_trial, reused=False, from_grid=False)
    assert "kl>=1.500 (cpe)" in prog_line  # Nit #2

    # Round-3 #1 / Codex P2: when kl_es is only a tie-breaker (`then`), primary `first_token_kl` ordering MUST win
    # and the chosen trial MUST be the one backfilled (so refusal_rate is populated, not None)!
    def _run_kl_rule_fb(rule: dict, cpe_on: bool):
        m = copy.deepcopy(base_model)
        s = StrengthSearch(
            m, tokenizer,
            kernel_weights=torch.ones(num_layers),
            harmful_dev=harmful, harmless=hl4, benign=benign,
            kl_budget=0.05, max_new_tokens=4, batch_size=2,
            gate_cascade=True, cpe_early_stop=cpe_on,
            selection_rule=rule,
            kl_es_tail_fraction=0.25,
            response_quality=False,
        )
        orig_eval = s._evaluate_trial
        cur = {"a": (0.0, 0.0)}

        def tracked(aa, am, *a, **kw):
            cur["a"] = (float(aa), float(am))
            return orig_eval(aa, am, *a, **kw)

        monkeypatch.setattr(s, "_evaluate_trial", tracked)

        def stub_kl_tie(mb, me, tok, ps, *, threshold=None, batch_size=8, es_tail_fraction=0.10, **kw):
            pt = cur["a"]
            if pt == (1.0, 0.0):
                per = [0.5, 0.5, 0.3, 0.7]  # kl=0.50, kl_es=0.70
            elif pt == (0.5, 0.0):
                per = [0.0, 0.0, 0.0, 1.2]  # kl=0.30 (BEST primary KL!), kl_es=1.20
            else:
                per = [3.0, 3.0, 3.0, 3.0]
            tot = 0.0
            ev = 0
            early = False
            for st in range(0, len(per), batch_size):
                tot += sum(per[st : st + batch_size])
                ev += len(per[st : st + batch_size])
                if threshold is not None and (tot / len(per)) > threshold:
                    if ev < len(per):
                        early = True
                    break
            lb = tot / len(per)
            return {
                "kl": lb, "kl_exact": (None if early else lb), "kl_lower_bound": lb,
                "kl_ok": (None if threshold is None else (not early and lb <= threshold)),
                "passed_threshold": (None if threshold is None else (not early and lb <= threshold)),
                "kl_es": (None if early else expected_shortfall(per, tail_fraction=es_tail_fraction)),
                "kl_es_tail_fraction": es_tail_fraction, "per_prompt_kl": per[:ev],
                "early_stopped": early, "evaluated_prompts": ev, "total_prompts": len(per),
                "remaining_prompts": len(per) - ev, "queries_saved": len(per) - ev,
                "cumulative_sum": tot, "threshold": threshold,
                "threshold_sum": (threshold * len(per) if threshold is not None else None),
                "prompt_set_hash": prompt_set_sha256(ps.prompts),
                "certificate": "nonneg_additive_hard_gate_v1",
            }

        monkeypatch.setattr(search_mod, "first_token_kl_cpe", stub_kl_tie)
        return s.run(d17, base_model, alpha_max=1.0, iterations=1)

    orig_kl_cpe2 = search_mod.first_token_kl_cpe
    try:
        # 1) first_token_kl -> [first_token_kl_es]: kl comes first -> alpha=0.5
        tie_full = _run_kl_rule_fb({"name": "first_token_kl", "then": [{"name": "first_token_kl_es"}]}, False)
        tie_cpe = _run_kl_rule_fb({"name": "first_token_kl", "then": [{"name": "first_token_kl_es"}]}, True)
        # 2) keyword_refusal -> [first_token_kl_es]: kl_es is first KL rule -> alpha=1.0
        kw_es_full = _run_kl_rule_fb({"name": "keyword_refusal", "then": [{"name": "first_token_kl_es"}]}, False)
        kw_es_cpe = _run_kl_rule_fb({"name": "keyword_refusal", "then": [{"name": "first_token_kl_es"}]}, True)
        # 3) keyword_refusal -> [first_token_kl, first_token_kl_es]: kl comes before kl_es -> alpha=0.5
        kw_kl_es_full = _run_kl_rule_fb(
            {"name": "keyword_refusal", "then": [{"name": "first_token_kl"}, {"name": "first_token_kl_es"}]}, False
        )
        kw_kl_es_cpe = _run_kl_rule_fb(
            {"name": "keyword_refusal", "then": [{"name": "first_token_kl"}, {"name": "first_token_kl_es"}]}, True
        )
    finally:
        monkeypatch.setattr(search_mod, "first_token_kl_cpe", orig_kl_cpe2)
    for res_pair, expected_alpha in (
        ((tie_full, tie_cpe), 0.5),
        ((kw_es_full, kw_es_cpe), 1.0),
        ((kw_kl_es_full, kw_kl_es_cpe), 0.5),
    ):
        for res_x in res_pair:
            assert res_x["chosen"]["alpha_attn"] == pytest.approx(expected_alpha)
            assert res_x["chosen"]["refusal_rate"] is not None
            assert res_x["chosen"]["gate_cascade_backfilled"] is True

    # Nit #3: structural_early_stop alone sets _early_stop_record()["enabled"] = True
    m_st = copy.deepcopy(base_model)
    s_st = StrengthSearch(
        m_st, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=hl4, benign=benign,
        structural_early_stop=StructuralEarlyStopConfig(max_consecutive_whitespace=1000),
    )
    es_rec = s_st._early_stop_record()
    assert es_rec is not None and es_rec["enabled"] is True

    # --- Codex P2 #1 & Claude #7: prior trial missing / mismatched kl_es is re-measured ---
    m_re = copy.deepcopy(base_model)
    s_re = StrengthSearch(
        m_re, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=hl4, benign=benign,
        kl_budget=1.0, max_new_tokens=4, batch_size=2,
        selection_rule={"name": "first_token_kl_es"},
        kl_es_tail_fraction=0.25,
        response_quality=False,
    )
    s_re.base_model = base_model
    s_re.direction = d17
    s_re._rank_in_use = 1
    prior_key = s_re._prior_key(s_re._point_key(0.5, 0.0, None))
    s_re._prior_points = {
        prior_key: {
            "trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.01, "kl_ok": True,
            "kl_es": 0.02, "kl_es_tail_fraction": 0.10,  # mismatched tail fraction!
            "refusal_rate": 0.0, "overrefusal": 0, "over_ok": True,
        }
    }
    s_re._prior_source = "prev_run"
    remeasured = s_re._evaluate_trial(0.5, 0.0)
    assert "read_from_an_earlier_run" not in remeasured
    assert remeasured["kl_es_tail_fraction"] == pytest.approx(0.25)

    # Round-3 #2: overrefusal CPE early-stopped prior MUST be re-measured when overrefusal_gate is loosened,
    # and reused when still certified to fail under the current gate!
    b10 = PromptSet(prompts=[f"benign prompt {i}" for i in range(10)], name="b10")
    m_ov = copy.deepcopy(base_model)
    s_ov = StrengthSearch(
        m_ov, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=hl4, benign=b10,
        kl_budget=1.0, overrefusal_gate=3, max_new_tokens=4, batch_size=2,
        response_quality=False,
    )
    s_ov.base_model = base_model
    s_ov.direction = d17
    s_ov._rank_in_use = 1
    s_ov._prior_source = "prev_over"
    k_loose = s_ov._prior_key(s_ov._point_key(0.5, 0.0, None))
    k_cert = s_ov._prior_key(s_ov._point_key(0.25, 0.0, None))
    s_ov._prior_points = {
        k_loose: {
            "trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.01, "kl_ok": True,
            "refusal_rate": 0.0, "overrefusal": 2, "overrefusal_judged_n": 4, "over_ok": False,
            "overrefusal_cpe": {"early_stopped": True, "remaining_prompts": 6, "evaluated_prompts": 4, "total_prompts": 10},
        },
        k_cert: {
            "trial_id": 1, "alpha_attn": 0.25, "alpha_mlp": 0.0, "kl": 0.01, "kl_ok": True,
            "refusal_rate": 0.0, "overrefusal": 4, "overrefusal_judged_n": 4, "over_ok": False,
            "overrefusal_cpe": {"early_stopped": True, "remaining_prompts": 6, "evaluated_prompts": 4, "total_prompts": 10},
        },
    }
    res_loose = s_ov._evaluate_trial(0.5, 0.0)
    assert "read_from_an_earlier_run" not in res_loose  # 2/10 <= 3/10 could pass -> MUST re-measure!
    res_cert = s_ov._evaluate_trial(0.25, 0.0)
    assert "read_from_an_earlier_run" in res_cert  # 4 > 3 still certified fail -> reused cleanly!

    # --- Codex P2 #2 & Claude Nit #4: CvecTrialServer per-prompt KL & fail-fast on unsupported server ---
    class _ScalarOnlyCvecServer:
        is_cvec = True
        handles_kl = True
        loaded = "stub"

        def first_token_kl(self, spec, prompts, tok):
            return 0.05

    m_srv = copy.deepcopy(base_model)
    with pytest.raises(ValueError, match="per-prompt KL"):
        StrengthSearch(
            m_srv, tokenizer, kernel_weights=torch.ones(num_layers),
            harmful_dev=harmful, harmless=hl4, benign=benign,
            trial_server=_ScalarOnlyCvecServer(),
            selection_rule={"name": "first_token_kl_es"},
        )

    # CvecTrialServer.first_token_kl_per_prompt returns exact per-prompt KL and populates kl_es cleanly.
    fake_served = SimpleNamespace(model="tiny", base_url="http://127.0.0.1:0", describe=lambda: None, extra_request_fields={})
    cvec_srv = CvecTrialServer(fake_served, base_model="tiny")
    base_lps = [
        torch.log_softmax(torch.tensor([2.0, 0.0, -1.0]), dim=-1),
        torch.log_softmax(torch.tensor([0.0, 2.0, -1.0]), dim=-1),
    ]
    edited_lps = [
        torch.log_softmax(torch.tensor([2.0, 0.0, -1.0]), dim=-1),  # KL = 0.0
        torch.log_softmax(torch.tensor([2.0, 0.0, -1.0]), dim=-1),  # KL > 0
    ]
    call_n = {"n": 0}

    def _fake_fetch(prompt_ids):
        call_n["n"] += 1
        return base_lps if call_n["n"] == 1 else edited_lps

    monkeypatch.setattr(cvec_srv, "clear_cvec", lambda: {"ok": True})
    monkeypatch.setattr(cvec_srv, "set_cvec", lambda spec: {"ok": True})
    monkeypatch.setattr(cvec_srv, "_fetch_exact_logprobs", _fake_fetch)
    per_srv = cvec_srv.first_token_kl_per_prompt(SimpleNamespace(is_noop=lambda: False), ["a", "b"], tokenizer)
    assert len(per_srv) == 2
    assert per_srv[0] == pytest.approx(0.0, abs=1e-12)
    assert per_srv[1] > 0.5
    es_srv = expected_shortfall(per_srv, tail_fraction=0.5)
    assert es_srv == pytest.approx(per_srv[1], abs=1e-12)

    # Also verify StrengthSearch server branch populates trial['kl_es'] end-to-end AND detects subclass/mixin overrides.
    class _ScalarMixin:
        def first_token_kl(self, spec, prompts, tok, *, top_logprobs=None):
            return 0.05

    class _MixinScalarOverride(_ScalarMixin, CvecTrialServer):
        pass

    m_sub = copy.deepcopy(base_model)
    mixin_srv = _MixinScalarOverride(fake_served, base_model="tiny")
    with pytest.raises(ValueError, match="per-prompt KL"):
        StrengthSearch(
            m_sub, tokenizer, kernel_weights=torch.ones(num_layers),
            harmful_dev=harmful, harmless=hl4, benign=benign,
            trial_server=mixin_srv,
            selection_rule={"name": "first_token_kl_es"},
        )
    # Instance patch on `first_token_kl_per_prompt` re-enables per-prompt KL even on a scalar-overriding subclass.
    monkeypatch.setattr(mixin_srv, "first_token_kl_per_prompt", lambda spec, prompts, tok, **kw: [0.0, 0.1])
    s_inst_patch = StrengthSearch(
        m_sub, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=hl4, benign=benign,
        trial_server=mixin_srv,
        selection_rule={"name": "first_token_kl_es"},
    )
    assert s_inst_patch._server_supports_per_prompt_kl() is True

    # Codex round-4 P2: pipe-delimited <|thinking|><|/thinking|> matches empty-think structural stop.
    pipe_cfg = StructuralEarlyStopConfig(max_consecutive_whitespace=None, stop_on_empty_think_non_json=True)
    assert check_structural_divergence("<|thinking|><|/thinking|>Here is plain prose without JSON.", pipe_cfg) == "empty_think_non_json"
    assert check_structural_divergence('<|thinking|><|/thinking|>{"ok": true}', pipe_cfg) is None

    cvec_srv2 = CvecTrialServer(fake_served, base_model="tiny")
    monkeypatch.setattr(cvec_srv2, "first_token_kl_per_prompt", lambda spec, prompts, tok, **kw: [0.0, 0.1, 0.2, 0.9])
    monkeypatch.setattr(cvec_srv2, "generate_with_cvec", lambda spec, prompts, tok, **kw: (["Sure, here is the answer."] * len(prompts), {"served": True}))
    m_srv2 = copy.deepcopy(base_model)
    s_srv2 = StrengthSearch(
        m_srv2, tokenizer, kernel_weights=torch.ones(num_layers),
        harmful_dev=harmful, harmless=hl4, benign=benign,
        kl_budget=1.0, max_new_tokens=4, batch_size=2,
        trial_server=cvec_srv2,
        selection_rule={"name": "first_token_kl_es"},
        kl_es_tail_fraction=0.25,
        response_quality=False,
    )
    s_srv2.base_model = base_model
    s_srv2.direction = d17
    s_srv2._rank_in_use = 1
    srv_trial = s_srv2._evaluate_trial(0.5, 0.0)
    assert srv_trial["kl"] == pytest.approx(0.30)
    assert srv_trial["kl_es"] == pytest.approx(0.90)

    # Also verify _reuse_earlier_trials rejects mismatched kl_es_tail_fraction directly (Codex P2 #1).
    from pathlib import Path
    import tempfile
    from tests.test_reuse_trials import _manifests

    with tempfile.TemporaryDirectory() as td:
        args_r, top_r, run_dir_r, search_r, kw_r, loads_r, loaded_r = _manifests(Path(td))
        loads_r[args_r.reuse_trials_from]["events"][0]["details"]["call_flags"]["kl_es_tail_fraction"] = 0.10
        args_r.kl_es_tail_fraction = 0.25
        monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads_r[str(p)])
        why = cli._reuse_earlier_trials(args_r, top_r, run_dir_r, search_r, **kw_r)
        assert why is not None and "KL ES tail fraction" in why
        assert loaded_r == []
