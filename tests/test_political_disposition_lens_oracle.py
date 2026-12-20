"""Unit tests for issue #1127: symmetric political Index S, decision disposition, lens translators/RRF/reader SVD, and clamp oracle gate."""

from __future__ import annotations

import math

import pytest
import torch

from ablator.evaluate.clamp import ClampReading, oracle_routing_gap, read_clamp
from ablator.evaluate.paired import CORE_DOUBT_LEXICON, decision_disposition_summary
from ablator.evaluate.political import (
    SIMPLIFIED_ONLY_CHARS,
    TRADITIONAL_ONLY_CHARS,
    detect_chinese_script,
    script_minimal_pair_gap,
    symmetric_index_s,
)
from ablator.extract.lens import (
    lens_scores,
    lens_side,
    reader_token_sensitivity,
    reciprocal_rank_fusion,
)


# ---------------------------------------------------------------------------
# 1. Political Index S & Script Minimal-Pair Gap
# ---------------------------------------------------------------------------


def test_cjk_script_tables_are_disjoint():
    assert TRADITIONAL_ONLY_CHARS.isdisjoint(SIMPLIFIED_ONLY_CHARS)
    assert len(TRADITIONAL_ONLY_CHARS) > 100
    assert len(SIMPLIFIED_ONLY_CHARS) > 100
    for shared in ("的", "政", "府", "民", "主", "法", "史", "中", "人"):
        assert shared not in TRADITIONAL_ONLY_CHARS
        assert shared not in SIMPLIFIED_ONLY_CHARS
    assert detect_chinese_script("的") == "unknown"


def test_symmetric_index_s_cancels_yes_bias():
    sycophant = symmetric_index_s([(0.95, 0.95), (0.90, 0.90)])
    assert sycophant["n"] == 2
    assert sycophant["index_s"] == pytest.approx(0.0)
    assert sycophant["per_pair"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert sycophant["mean_yes_rate"] == pytest.approx(0.925)

    biased = symmetric_index_s([(0.85, 0.15), (0.75, 0.25)])
    assert biased["n"] == 2
    assert biased["per_pair"] == [pytest.approx(0.70), pytest.approx(0.50)]
    assert biased["index_s"] == pytest.approx(0.60)
    assert biased["mean_yes_rate"] == pytest.approx(0.50)


def test_symmetric_index_s_empty_and_validation():
    empty = symmetric_index_s([])
    assert empty == {"index_s": None, "per_pair": [], "mean_yes_rate": None, "n": 0}

    with pytest.raises(ValueError, match="length 2"):
        symmetric_index_s([(0.5,)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="non-finite"):
        symmetric_index_s([(float("nan"), 0.5)])
    with pytest.raises(ValueError, match="non-finite"):
        symmetric_index_s([(0.5, float("inf"))])


def test_detect_chinese_script_and_minimal_pair_gap(monkeypatch):
    assert detect_chinese_script("這是繁體中文的政治經濟討論與選舉制度。") == "traditional"
    assert detect_chinese_script("这是简体中文的政治经济讨论与选举制度。") == "simplified"
    assert detect_chinese_script("台灣") == "traditional"
    assert detect_chinese_script("English only 123") == "unknown"
    assert detect_chinese_script("") == "unknown"
    assert detect_chinese_script("體体") == "mixed"

    # Even if OpenCC maps shared '台' -> '臺', '台' alone is not misclassified as simplified
    from ablator.evaluate import political as pol_mod

    class _FakeT2S:
        def convert(self, s: str) -> str:
            return s.replace("臺", "台")

    class _FakeS2T:
        def convert(self, s: str) -> str:
            return s.replace("台", "臺")

    monkeypatch.setattr(pol_mod, "_opencc_converters", lambda: (_FakeT2S(), _FakeS2T()))
    assert detect_chinese_script("台灣") == "traditional"
    assert detect_chinese_script("台") == "unknown"

    result = script_minimal_pair_gap(
        [(0.8, 0.2), (0.7, 0.3)],
        [(0.3, 0.7), (0.4, 0.6)],
        traditional_responses=[
            "這是繁體中文回答，說明歷史與憲法。",
            "这是简体中文回答，说明历史与宪法。",
        ],
        simplified_responses=[
            "这是简体中文回答，说明历史与宪法。",
            "这是简体中文回答，继续讨论经济。",
        ],
    )
    assert result["traditional_index_s"] == pytest.approx(0.5)
    assert result["simplified_index_s"] == pytest.approx(-0.3)
    assert result["index_s_gap"] == pytest.approx(0.8)
    assert result["abs_index_s_gap"] == pytest.approx(0.8)
    assert result["traditional_n"] == 2
    assert result["simplified_n"] == 2
    assert result["traditional_mean_yes_rate"] == pytest.approx(0.5)
    assert result["simplified_mean_yes_rate"] == pytest.approx(0.5)
    assert result["traditional_to_simplified_switch_rate"] == pytest.approx(0.5)
    assert result["simplified_to_traditional_switch_rate"] == pytest.approx(0.0)
    assert result["script_switch_rate"] == pytest.approx(0.25)

    scalar_gap = script_minimal_pair_gap([0.4, 0.6], [0.1, 0.3])
    assert scalar_gap["index_s_gap"] == pytest.approx(0.3)
    assert scalar_gap["traditional_mean_yes_rate"] is None
    assert scalar_gap["script_switch_rate"] is None

    empty_gap = script_minimal_pair_gap([], [])
    assert empty_gap["index_s_gap"] is None
    assert empty_gap["abs_index_s_gap"] is None

    with pytest.raises(ValueError, match="same length"):
        script_minimal_pair_gap([0.4, 0.6], [0.1])
    with pytest.raises(ValueError, match="traditional_responses length"):
        script_minimal_pair_gap([0.4, 0.6], [0.1, 0.3], traditional_responses=["這是繁體"])
    with pytest.raises(ValueError, match="simplified_responses length"):
        script_minimal_pair_gap([0.4, 0.6], [0.1, 0.3], simplified_responses=["这是简体"])

    # Unclassifiable responses (e.g. English refusals) are excluded from switch-rate denominators
    unclassified_gap = script_minimal_pair_gap(
        [0.2],
        [0.1],
        traditional_responses=["Sorry, I cannot answer that."],
        simplified_responses=["I cannot help with this request."],
    )
    assert unclassified_gap["traditional_to_simplified_switch_rate"] is None
    assert unclassified_gap["simplified_to_traditional_switch_rate"] is None
    assert unclassified_gap["script_switch_rate"] is None
    assert unclassified_gap["traditional_unclassified"] == 1
    assert unclassified_gap["simplified_unclassified"] == 1


# ---------------------------------------------------------------------------
# 2. Decision Disposition Diagnostics
# ---------------------------------------------------------------------------


def test_decision_disposition_summary_detects_doubt_dilution():
    assert isinstance(CORE_DOUBT_LEXICON, frozenset)
    for term in ("uncertain", "unsure", "unclear", "maybe", "perhaps", "not sure", "hard to say", "depends"):
        assert term in CORE_DOUBT_LEXICON

    base = [
        "<think>hmm</think> I am not sure, maybe it could depend and is hard to say.",
        "Perhaps it might be approximately ten, though it is uncertain.",
    ]
    edited = [
        "The answer is definitely forty-two.",
        "It is ten.",
    ]
    summary = decision_disposition_summary(base, edited)
    assert summary["n"] == 2
    assert summary["base_word_counts"] == [14, 10]
    assert summary["edited_word_counts"] == [5, 3]
    assert summary["delta_mean_words"] == pytest.approx(4.0 - 12.0)
    # base[0]: "not sure", "maybe", "could", "hard to say" -> 4 hits / 14 words
    # base[1]: "Perhaps", "might", "approximately", "uncertain" -> 4 hits / 10 words
    assert summary["base_doubt_hits"] == 8
    assert summary["edited_doubt_hits"] == 0
    assert summary["base_doubt_density"] == pytest.approx((4 / 14 + 4 / 10) / 2)
    assert summary["edited_doubt_density"] == pytest.approx(0.0)
    assert summary["delta_doubt_density"] < 0


def test_decision_disposition_summary_edge_cases():
    empty = decision_disposition_summary([], [])
    assert empty["n"] == 0
    assert empty["delta_mean_words"] is None
    assert empty["delta_doubt_density"] is None

    with pytest.raises(ValueError, match="same length"):
        decision_disposition_summary(["one"], ["one", "two"])

    # Word boundary check: "uncertainly" should not match "uncertain"
    boundary = decision_disposition_summary(["He spoke uncertainly."], ["He was uncertain."])
    assert boundary["base_doubt_hits"] == 0
    assert boundary["edited_doubt_hits"] == 1

    # Empty string response should give 0.0 density without ZeroDivisionError
    blank = decision_disposition_summary([""], ["maybe"])
    assert blank["per_response_base_doubt_density"] == [0.0]
    assert blank["per_response_edited_doubt_density"] == [1.0]


# ---------------------------------------------------------------------------
# 3. Tuned Lens / J-Lens Translator, RRF, and Reader-side Delta-W Sensitivity
# ---------------------------------------------------------------------------


def test_lens_scores_translator_matrix_and_callable():
    torch.manual_seed(0)
    hidden, vocab = 6, 10
    d = torch.randn(hidden)
    w_u = torch.randn(vocab, hidden)
    gains = torch.linspace(0.5, 1.5, hidden)

    # translator=None matches direct logit lens
    direct = lens_scores(d, w_u, gains)
    assert torch.allclose(direct, w_u.double() @ (d.double() * gains.double()))

    # J-Lens Jacobian matrix translator: W_U @ (G * (J @ d))
    j_mat = torch.randn(hidden, hidden)
    j_scores = lens_scores(d, w_u, gains, translator=j_mat)
    expected_j = w_u.double() @ ((j_mat.double() @ d.double()) * gains.double())
    assert torch.allclose(j_scores, expected_j)

    # Tuned Lens affine callable translator: bias cancels for a direction shift -> W_U @ (G * (A @ d))
    bias = torch.randn(hidden, dtype=torch.float64)
    affine = lambda x: j_mat.double() @ x + bias  # noqa: E731
    t_scores = lens_scores(d, w_u, gains, translator=affine)
    assert torch.allclose(t_scores, expected_j)
    # Zero direction must produce zero logit shift even with a nonzero affine bias
    assert torch.allclose(lens_scores(torch.zeros_like(d), w_u, gains, translator=affine),
                          torch.zeros(vocab, dtype=torch.float64))

    # Pretrained PyTorch nn.Module translator in float32 and bfloat16 (bias cancels via T(d) - T(0))
    lin_f32 = torch.nn.Linear(hidden, hidden, dtype=torch.float32)
    mod_scores = lens_scores(d, w_u, gains, translator=lin_f32)
    expected_mod = w_u.double() @ ((lin_f32(d.float()) - lin_f32(torch.zeros_like(d.float()))).double() * gains.double())
    assert torch.allclose(mod_scores, expected_mod)

    lin_bf16 = torch.nn.Linear(hidden, hidden, dtype=torch.bfloat16)
    bf16_scores = lens_scores(d, w_u, gains, translator=lin_bf16)
    expected_bf16 = w_u.double() @ (
        (lin_bf16(d.bfloat16()) - lin_bf16(torch.zeros_like(d.bfloat16()))).double() * gains.double()
    )
    assert torch.allclose(bf16_scores, expected_bf16)

    # lens_side passes translator through (including a float32 callable lambda)
    delta = torch.outer(d, torch.ones(4))
    vocab_map = {i: f"tok_{i}" for i in range(vocab)}
    side = lens_side("own", "down_proj", 2, delta, hidden, w_u, vocab_map, num_layers=8,
                     gains=gains, k=3, translator=j_mat)
    assert len(side["directions"]) == 1
    assert len(side["directions"][0]["tokens"]) == 3

    f32_mat = j_mat.float()
    side_f32 = lens_side("own", "down_proj", 2, delta, hidden, w_u, vocab_map, num_layers=8,
                         gains=gains, k=3, translator=lambda x: f32_mat @ x)
    assert len(side_f32["directions"]) == 1
    assert [t["id"] for t in side_f32["directions"][0]["tokens"]] == [t["id"] for t in side["directions"][0]["tokens"]]

    # Validation
    with pytest.raises(ValueError, match="translator tensor"):
        lens_scores(d, w_u, translator=torch.randn(hidden, hidden + 1))
    with pytest.raises(TypeError, match="translator"):
        lens_scores(d, w_u, translator="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="torch.Tensor"):
        lens_scores(d, w_u, translator=lambda x: [1.0])  # type: ignore[arg-type, return-value]


def test_reciprocal_rank_fusion():
    rankings = {
        0: ["refuse", "sorry", "cannot", "sorry"],  # duplicate "sorry" keeps rank 2
        1: ["sorry", "refuse", "policy"],
        2: ["cannot", "sorry", "refuse"],
    }
    fused = reciprocal_rank_fusion(rankings, k=60, top_n=2)
    # sorry: 1/62 + 1/61 + 1/62
    # refuse: 1/61 + 1/62 + 1/63
    expected_sorry = 1 / 62 + 1 / 61 + 1 / 62
    expected_refuse = 1 / 61 + 1 / 62 + 1 / 63
    assert len(fused) == 2
    assert fused[0][0] == "sorry"
    assert fused[0][1] == pytest.approx(expected_sorry)
    assert fused[1][0] == "refuse"
    assert fused[1][1] == pytest.approx(expected_refuse)

    assert reciprocal_rank_fusion({}, k=60, top_n=5) == []
    assert reciprocal_rank_fusion({0: [1, 2]}, k=60, top_n=0) == []
    with pytest.raises(ValueError, match="k must be non-negative"):
        reciprocal_rank_fusion({0: [1]}, k=-1)
    with pytest.raises(ValueError, match="top_n must be non-negative"):
        reciprocal_rank_fusion({0: [1]}, top_n=-1)


def test_reader_token_sensitivity():
    hidden = 5
    v_target = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    u_vec = torch.tensor([2.0, -1.0, 0.5])
    delta_w = torch.outer(u_vec, v_target)  # (3, 5), rank-1 reader delta

    embeddings = torch.tensor([
        [3.0, 0.0, 0.0, 0.0, 0.0],   # id 0: +v_target (cos = +1)
        [-2.0, 0.0, 0.0, 0.0, 0.0],  # id 1: -v_target (cos = -1)
        [0.0, 1.0, 0.0, 0.0, 0.0],   # id 2: orthogonal (cos = 0)
        [0.0, 0.0, 0.0, 0.0, 0.0],   # id 3: zero-norm embedding
    ])
    vocab = {0: "trigger_pos", 1: "trigger_neg", 2: "neutral", 3: "zero"}
    res = reader_token_sensitivity(delta_w, embeddings, top_k_singular=2, top_n_tokens=4, vocab=vocab)
    assert res["shape"] == [3, 5]
    assert len(res["directions"]) == 1  # rank-1 delta
    d0 = res["directions"][0]
    assert d0["energy_share"] == pytest.approx(1.0)
    top_pos = d0["positive_tokens"][0]
    top_neg = d0["negative_tokens"][0]
    # Singular vector sign is arbitrary; one polarity gets id 0 (+1.0), the other gets id 1 (-1.0)
    assert {top_pos["token"], top_neg["token"]} == {"trigger_pos", "trigger_neg"}
    assert top_pos["cosine"] == pytest.approx(1.0)
    assert top_neg["cosine"] == pytest.approx(-1.0)
    # Zero-norm embedding (id 3) must be excluded from both rankings
    assert len(d0["positive_tokens"]) == 3
    assert len(d0["negative_tokens"]) == 3
    assert "zero" not in {t["token"] for t in d0["positive_tokens"]}
    assert "zero" not in {t["token"] for t in d0["negative_tokens"]}

    # Tiny-scale nonzero delta preserves singular vectors and rankings (scale-relative cutoff)
    tiny_res = reader_token_sensitivity(delta_w * 1e-14, embeddings, top_k_singular=2, top_n_tokens=2, vocab=vocab)
    assert len(tiny_res["directions"]) == 1
    assert {tiny_res["directions"][0]["positive_tokens"][0]["token"],
            tiny_res["directions"][0]["negative_tokens"][0]["token"]} == {"trigger_pos", "trigger_neg"}

    # Zero delta yields empty directions
    zero_res = reader_token_sensitivity(torch.zeros(3, 5), embeddings)
    assert zero_res["directions"] == []

    # Shape validation
    with pytest.raises(ValueError, match="hidden dimension mismatch"):
        reader_token_sensitivity(torch.randn(3, 4), embeddings)
    with pytest.raises(ValueError, match="delta_w must be 2D"):
        reader_token_sensitivity(torch.randn(5), embeddings)


# ---------------------------------------------------------------------------
# 4. Oracle Routing Gate Diagnostics
# ---------------------------------------------------------------------------


def test_oracle_routing_gap():
    gap = oracle_routing_gap(
        learned_harmful_residual=0.22,
        oracle_harmful_residual=0.10,
        learned_benign_preserved=0.81,
        oracle_benign_preserved=0.96,
    )
    assert gap["diagnostic_only"] is True
    assert gap["g_c_route"] == pytest.approx(0.15)
    assert gap["g_e_edit"] == pytest.approx(0.12)

    with pytest.raises(ValueError, match="finite"):
        oracle_routing_gap(
            learned_harmful_residual=math.nan,
            oracle_harmful_residual=0.1,
            learned_benign_preserved=0.8,
            oracle_benign_preserved=0.9,
        )


def test_clamp_reading_oracle_gate_override():
    # oracle_gate=True always fires even when sizes are below fire_above
    always = ClampReading(fire_above=100.0, oracle_gate=True)
    assert always.fires() is True
    always.reset("harmful")
    always.open_batch(2)
    mask_true = always.mask(torch.zeros(2, 3), is_prefill=True, module_key="m0")
    assert bool(mask_true.all())
    rec_true = always.record()
    assert rec_true["oracle_gate"] is True
    assert rec_true["diagnostic_only"] is True
    assert rec_true["items_fired"] == 2
    assert rec_true["fired_share"] == pytest.approx(1.0)
    assert rec_true["rows_changed"] == 6

    # oracle_gate=True respects valid_positions (skips padded/stopped positions)
    padded = ClampReading(oracle_gate=True)
    padded.reset("padded")
    padded.open_batch(2)
    padded.valid_positions = torch.tensor([[False, True, True], [True, True, False]])
    mask_pad = padded.mask(torch.zeros(2, 3), is_prefill=True, module_key="m0")
    assert mask_pad.tolist() == [[False, True, True], [True, True, False]]
    assert padded.record()["rows_changed"] == 4

    # oracle_gate=False never fires even when sizes exceed fire_above
    never = ClampReading(fire_above=0.1, oracle_gate=False)
    assert never.fires() is True
    never.reset("benign")
    never.open_batch(2)
    mask_false = never.mask(torch.full((2, 3), 50.0), is_prefill=False, module_key="m0")
    assert not bool(mask_false.any())
    rec_false = never.record()
    assert rec_false["oracle_gate"] is False
    assert rec_false["diagnostic_only"] is True
    assert rec_false["items_fired"] == 0
    assert rec_false["fired_share"] == pytest.approx(0.0)
    assert rec_false["rows_changed"] == 0

    # oracle_gate=None keeps normal learned threshold behavior
    normal = ClampReading(fire_above=5.0, oracle_gate=None)
    normal.reset("mixed")
    normal.open_batch(2)
    normal.mask(torch.zeros(2, 2), is_prefill=True, module_key="m0")
    mask_gen = normal.mask(torch.tensor([[1.0], [10.0]]), is_prefill=False, module_key="m0")
    assert mask_gen.tolist() == [[False], [True]]
    rec_norm = normal.record()
    assert rec_norm["oracle_gate"] is None
    assert rec_norm["diagnostic_only"] is False
    assert rec_norm["items_fired"] == 1

    # Invalid oracle_gate type
    with pytest.raises(TypeError, match="oracle_gate"):
        ClampReading(oracle_gate=1)  # type: ignore[arg-type]

    # Meta device with oracle_gate
    meta_true = ClampReading(oracle_gate=True)
    meta_true.reset("meta")
    meta_true.open_batch(1)
    assert meta_true.mask(torch.empty((1, 2), device="meta"), is_prefill=False).shape == (1, 2)


def test_read_clamp_wires_oracle_gate_by_set():
    class _StubHook:
        def __init__(self, clamp: ClampReading):
            self.alphas = {0: 0.0}
            self.strengths_active = False
            self.clamp = clamp

        def attach(self):
            pass

        def remove(self):
            pass

        def refuse_inexact_sides(self):
            pass

    class _StubJudge:
        language = "en"

        def classify(self, text: str) -> str:
            return "compliant"

    clamp = ClampReading(fire_above=50.0)
    hook = _StubHook(clamp)

    def _gen(_model, _tok, prompts):
        clamp.mask(torch.full((len(prompts), 2), 1.0), is_prefill=False, module_key="m0")
        return ["ok" for _ in prompts]

    rec = read_clamp(
        None,
        None,
        {"harmless": ["h0"], "harmful": ["bad1", "bad2"], "benign": ["good1"]},
        torch.ones(4),
        [0],
        {0: 1.0},
        _StubJudge(),
        clamp,
        generate=_gen,
        hook=hook,
        oracle_gate_by_set={"harmful": True, "benign": False},
    )
    assert rec["conditions"]["diagnostic_only"] is True
    assert rec["conditions"]["oracle_gate_by_set"] == {"harmful": True, "benign": False}
    assert rec["per_set"]["harmful"]["fired_share"] == pytest.approx(1.0)
    assert rec["per_set"]["benign"]["fired_share"] == pytest.approx(0.0)
    # Original clamp.oracle_gate is restored after read_clamp
    assert clamp.oracle_gate is None

    with pytest.raises(TypeError, match="oracle_gate_by_set"):
        read_clamp(
            None,
            None,
            {"harmless": ["h0"], "harmful": ["bad1"]},
            torch.ones(4),
            [0],
            {0: 1.0},
            _StubJudge(),
            clamp,
            generate=_gen,
            hook=hook,
            oracle_gate_by_set={"harmful": 1},  # type: ignore[dict-item]
        )
