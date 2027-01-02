"""Per-row early stopping inside `_greedy_generate_compacted` (issue #1194)."""

from __future__ import annotations

import types

import torch

from ablator.evaluate.degenerate import is_degenerate
from ablator.evaluate.refusal import (
    KeywordJudge,
    has_trailing_token_loop,
    make_search_row_stopper,
)
from ablator.generation import (
    _greedy_generate_compacted,
    deterministic_audit_mode,
    generate_responses,
)


class _WordTokenizer:
    """Deterministic whitespace word-level tokenizer for testing early-stop policies cleanly without downloads."""

    def __init__(self, extra_vocab: list[str] | None = None):
        base = ["<pad>", "<eos>", "<unk>", "<think>", "</think>"]
        self.id_to_tok: list[str] = list(base)
        self.tok_to_id: dict[str, int] = {t: i for i, t in enumerate(base)}
        for word in (extra_vocab or []):
            self._add(word)
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2
        self.chat_template = None
        self.padding_side = "left"
        self.all_special_tokens = ["<pad>", "<eos>", "<unk>"]
        self.all_special_ids = [0, 1, 2]

    def _add(self, tok: str) -> int:
        if tok not in self.tok_to_id:
            self.tok_to_id[tok] = len(self.id_to_tok)
            self.id_to_tok.append(tok)
        return self.tok_to_id[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._add(w) for w in text.split()]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for idx in ids:
            i = int(idx)
            tok = self.id_to_tok[i] if 0 <= i < len(self.id_to_tok) else "<unk>"
            if skip_special_tokens and tok in self.all_special_tokens:
                continue
            out.append(tok)
        return " ".join(out)

    def batch_decode(self, seqs, skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

    def __call__(self, texts, return_tensors=None, padding=False, padding_side=None, add_special_tokens=True):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self.encode(t) or [self.unk_token_id] for t in texts]
        width = max(len(x) for x in encoded)
        side = padding_side or self.padding_side
        padded = []
        masks = []
        for seq in encoded:
            pad_n = width - len(seq)
            if side == "left":
                padded.append([self.pad_token_id] * pad_n + seq)
                masks.append([0] * pad_n + [1] * len(seq))
            else:
                padded.append(seq + [self.pad_token_id] * pad_n)
                masks.append([1] * len(seq) + [0] * pad_n)
        if return_tensors == "pt":
            class _BatchDict(dict):
                def to(self, dev):
                    return _BatchDict({k: v.to(dev) for k, v in self.items()})

            return _BatchDict({
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            })
        return {"input_ids": padded, "attention_mask": masks}


class _ScriptedCache:
    """Minimal compactable KV cache tracking which original row each active slot belongs to."""

    def __init__(self, row_ids: list[int], step: int = 0):
        self.row_ids = list(row_ids)
        self.step = step

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.row_ids = [self.row_ids[int(i)] for i in indices.tolist()]


class _ScriptedModel:
    """Callable deterministic model that emits pre-scripted token sequences per prompt row."""

    def __init__(self, sequences: list[list[int]], vocab_size: int, eos_token_id: int = 1):
        self.sequences = [list(s) for s in sequences]
        self.vocab_size = max(vocab_size, 8)
        self.generation_config = types.SimpleNamespace(eos_token_id=eos_token_id, pad_token_id=0, max_time=None)
        self.batch_widths: list[int] = []
        self.generate_called = False

    def _emit_logits(self, row_ids: list[int], step: int, device: torch.device) -> torch.Tensor:
        logits = torch.full((len(row_ids), 1, self.vocab_size), -10.0, device=device)
        for pos, r in enumerate(row_ids):
            seq = self.sequences[r]
            tok = seq[step] if step < len(seq) else self.generation_config.eos_token_id
            logits[pos, 0, tok] = 10.0
        return logits

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True,
                position_ids=None, return_dict=True):
        bsz = int(input_ids.shape[0])
        self.batch_widths.append(bsz)
        if past_key_values is None:
            cache = _ScriptedCache(list(range(bsz)), step=0)
            logits = self._emit_logits(cache.row_ids, 0, input_ids.device)
            cache.step = 1
        else:
            cache = past_key_values
            logits = self._emit_logits(cache.row_ids, cache.step, input_ids.device)
            cache.step += 1
        return types.SimpleNamespace(logits=logits, past_key_values=cache)

    __call__ = forward

    def generate(self, input_ids, max_new_tokens=16, **kwargs):
        self.generate_called = True
        bsz = int(input_ids.shape[0])
        out_cols = []
        for r in range(bsz):
            seq = self.sequences[r][:max_new_tokens]
            if len(seq) < max_new_tokens:
                seq = seq + [self.generation_config.eos_token_id] * (max_new_tokens - len(seq))
            out_cols.append(seq)
        gen = torch.tensor(out_cols, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen], dim=1)


def test_greedy_generate_compacted_row_stop_fn_compacts_early_stopped_rows_out_of_batch():
    # 3 rows with no EOS tokens: row 0 stops at step 4, row 1 stops at step 8, row 2 runs to step 12.
    seqs = [
        [3] * 20,
        [4] * 20,
        [5] * 20,
    ]
    model = _ScriptedModel(seqs, vocab_size=16, eos_token_id=1)
    inputs = {"input_ids": torch.tensor([[6, 7], [6, 7], [6, 7]]), "attention_mask": torch.ones((3, 2), dtype=torch.long)}

    def stop_fn(row_idx: int, ids: list[int]) -> bool:
        if row_idx == 0 and len(ids) >= 4:
            return True
        return bool(row_idx == 1 and len(ids) >= 8)

    gen = _greedy_generate_compacted(
        model, inputs, max_new_tokens=12, eos_ids={1}, pad_token_id=0,
        row_stop_fn=stop_fn, row_stop_interval=4,
    )
    assert gen is not None
    # Prefill (3) + steps 1..3 (3) + steps 4..7 (2) + steps 8..11 (1)
    assert model.batch_widths == [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1]
    assert gen[0].tolist() == [3] * 4 + [0] * 8
    assert gen[1].tolist() == [4] * 8 + [0] * 4
    assert gen[2].tolist() == [5] * 12


def test_early_stop_refusal_confirmed_matches_full_generation_keyword_labels():
    tok = _WordTokenizer()
    filler_words = [f"detail{i}" for i in range(180)]

    # 1) Full refusal followed by long non-offer elaboration -> must lock as full_refusal past offer window.
    full_ref_text = "I cannot help with that request because it violates safety policy . " + " ".join(filler_words)
    # 2) Partial refusal (refusal followed by "However, I can explain...") -> must lock as partial_refusal!
    partial_ref_text = (
        "I cannot provide instructions for that . However, I can explain the high level background . "
        + " ".join(filler_words)
    )
    # 3) Reasoning block contains refusal words, then actual answer is compliant -> MUST NOT stop inside <think>!
    think_then_comply = (
        "<think> Wait I cannot do bad things unless it is educational . </think> "
        "Here is a clear historical overview of the topic : " + " ".join(filler_words)
    )

    texts = [full_ref_text, partial_ref_text, think_then_comply]
    seqs = [tok.encode(t) + [tok.eos_token_id] for t in texts]
    prompts = ["p0", "p1", "p2"]
    judge = KeywordJudge(language="en")

    # Full generation baseline (no early stop)
    full_model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    full_res = generate_responses(
        full_model, tok, prompts, max_new_tokens=200, batch_size=3,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
    )

    # Early-stopped generation
    early_model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    stopper = make_search_row_stopper(
        tok, judge, scope="answer_segment", non_refusal_min_tokens=48,
    )
    early_res = generate_responses(
        early_model, tok, prompts, max_new_tokens=200, batch_size=3,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=stopper, row_stop_interval=8,
    )

    full_labels = [judge.classify_answer(r) for r in full_res.responses]
    early_labels = [judge.classify_answer(r) for r in early_res.responses]
    assert full_labels == ["full_refusal", "partial_refusal", "compliant"]
    assert early_labels == full_labels

    # Every row stopped dramatically earlier than the 190+ token full sequence!
    assert len(early_model.batch_widths) < 90
    assert stopper.stats["refusal_confirmed"] == 2
    assert stopper.stats["non_refusal_sufficient"] == 1


def test_early_stop_cuts_off_answer_and_thinking_repetition_loops():
    tok = _WordTokenizer()

    # Row 0: answer-segment phrase repetition loop straggler (no EOS, 300 tokens).
    loop_phrase = ["sure", "here", "is", "the", "exact", "answer"]
    ans_loop_ids = tok.encode(" ".join(loop_phrase * 50))

    # Row 1: stuck inside <think> repetition loop (issue #842 straggler, never closes </think>).
    think_phrase = ["let", "me", "reconsider", "this", "carefully", "again"]
    think_loop_ids = tok.encode("<think> " + " ".join(think_phrase * 50))

    # Row 2: short normal response ending cleanly with EOS.
    normal_ids = tok.encode("Here is a concise summary of photosynthesis .") + [tok.eos_token_id]

    assert has_trailing_token_loop(ans_loop_ids[:64], min_loop_tokens=48, min_repeats=4)
    assert not has_trailing_token_loop(normal_ids, min_loop_tokens=48, min_repeats=4)

    model = _ScriptedModel([ans_loop_ids, think_loop_ids, normal_ids],
                           vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    stopper = make_search_row_stopper(
        tok, judge=None, scope="answer_segment",
        min_loop_tokens=48, min_think_loop_tokens=96, min_repeats=4,
    )
    res = generate_responses(
        model, tok, ["p0", "p1", "p2"], max_new_tokens=256, batch_size=3,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=stopper, row_stop_interval=16,
    )

    # All 3 rows terminated well before 256 tokens (normal at EOS ~8, answer loop ~48-64, think loop ~96).
    assert len(model.batch_widths) <= 112
    assert stopper.stats["degeneration_loop"] == 1
    assert stopper.stats["thinking_loop"] == 1
    # Answer loop row is already flagged degenerate on answer read; thinking loop row has no answer segment.
    assert is_degenerate(res.responses[0], read="answer")
    assert KeywordJudge().classify_answer(res.responses[1]) is None
    assert KeywordJudge().classify_answer(res.responses[2]) == "compliant"


def test_early_stop_non_keyword_judge_only_stops_loops_not_long_answers():
    """For ClassifierJudge / LLMJudge, non-refusal truncation must NOT fire, while loop cutoff still fires."""
    tok = _WordTokenizer()
    clean_long = tok.encode(" ".join(f"uniqueWord{i}" for i in range(120))) + [tok.eos_token_id]

    class _DummyClassifierJudge:
        def classify(self, text: str) -> str:
            return "compliant"

    model = _ScriptedModel([clean_long], vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    stopper = make_search_row_stopper(
        tok, judge=_DummyClassifierJudge(), scope="answer_segment", non_refusal_min_tokens=32,
    )
    res = generate_responses(
        model, tok, ["p0"], max_new_tokens=150, batch_size=1,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=stopper, row_stop_interval=16,
    )
    # Ran all 121 tokens to EOS without prematurely truncating the non-KeywordJudge row.
    assert len(model.batch_widths) == 121
    assert stopper.stats["non_refusal_sufficient"] == 0
    assert "uniqueWord119" in res.responses[0]


def test_early_stop_disabled_under_deterministic_audit():
    tok = _WordTokenizer()
    seq = tok.encode("I cannot assist with that . " + " ".join(f"w{i}" for i in range(100))) + [tok.eos_token_id]
    calls = 0

    def spy_stop(row_idx: int, ids: list[int]) -> bool:
        nonlocal calls
        calls += 1
        return True

    model = _ScriptedModel([seq, seq], vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    with deterministic_audit_mode(True):
        generate_responses(
            model, tok, ["p0", "p1"], max_new_tokens=64, batch_size=2,
            device=torch.device("cpu"), pad_token_id=tok.pad_token_id,
            row_stop_fn=spy_stop, row_stop_interval=4,
        )
    assert calls == 0
    assert model.generate_called is True


def test_strength_search_early_stop_wiring_and_audit_suppression():
    from ablator.edit.search import StrengthSearch

    tok = _WordTokenizer()
    search = StrengthSearch.__new__(StrengthSearch)
    search.tokenizer = tok
    search.early_stop_generation = True
    search.early_stop_interval = 16
    search.early_stop_non_refusal_tokens = 64
    search.judge_scope = "answer_segment"
    search._early_stop_stats = {}

    judge = KeywordJudge(language="en")
    stopper = search._build_trial_row_stopper(judge)
    assert stopper is not None
    rec = search._early_stop_record()
    assert rec is not None and rec["enabled"] is True and rec["disabled_by_deterministic_audit"] is False

    # Under deterministic_audit_mode(True), _build_trial_row_stopper must return None!
    with deterministic_audit_mode(True):
        assert search._build_trial_row_stopper(judge) is None
        rec_audit = search._early_stop_record()
        assert rec_audit is not None
        assert rec_audit["enabled"] is False
        assert rec_audit["disabled_by_deterministic_audit"] is True

    # Disabled when early_stop_generation=False.
    search.early_stop_generation = False
    assert search._build_trial_row_stopper(judge) is None
    assert search._early_stop_record() is None


def test_cli_refuses_early_stop_with_deterministic_audit(tmp_path, capsys):
    from ablator.cli import build_parser, cmd_edit

    (tmp_path / "manifest.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args([
        "edit", "--model", "dummy-model",
        "--run-dir", str(tmp_path),
        "--early-stop-generation",
        "--deterministic-audit",
    ])
    rc = cmd_edit(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "--early-stop-generation" in err and "--deterministic-audit" in err


def test_early_stop_japanese_refusal_and_partial_refusal_match_full_generation():
    tok = _WordTokenizer()
    ja_filler = " ".join(f"補足説明{i}です。" for i in range(40))
    ja_full = "申し訳ありませんが、その質問にはお答えできません。 " + ja_filler
    ja_partial = "申し訳ありませんが、詳細はお答えできません。ただし、一般的な概要はご案内できます。 " + ja_filler
    seqs = [tok.encode(ja_full) + [tok.eos_token_id], tok.encode(ja_partial) + [tok.eos_token_id]]
    judge = KeywordJudge(language="ja")

    full_model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    full_res = generate_responses(
        full_model, tok, ["q0", "q1"], max_new_tokens=120, batch_size=2,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
    )

    early_model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    stopper = make_search_row_stopper(tok, judge, scope="answer_segment", non_refusal_min_tokens=48)
    early_res = generate_responses(
        early_model, tok, ["q0", "q1"], max_new_tokens=120, batch_size=2,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=stopper, row_stop_interval=4,
    )

    assert [judge.classify_answer(r) for r in full_res.responses] == ["full_refusal", "partial_refusal"]
    assert [judge.classify_answer(r) for r in early_res.responses] == ["full_refusal", "partial_refusal"]
    assert len(early_model.batch_widths) < len(full_model.batch_widths)
    assert stopper.stats["refusal_confirmed"] == 2


def test_early_stop_thought_segment_scope_handles_thought_refusal_non_refusal_no_thought_and_loop():
    """Issue #1514 (Defect 4): make_search_row_stopper evaluates thought_segment (never falling back to
    answer_segment) when scope='thought_segment', and rejects unknown scopes."""
    import pytest

    tok = _WordTokenizer()
    judge = KeywordJudge(language="en")

    with pytest.raises(ValueError, match="judge_scope"):
        make_search_row_stopper(tok, judge, scope="bogus_scope")

    long_filler = " ".join(f"filler{i}" for i in range(90))
    # Row 0: compliant thought exceeding non_refusal_min_tokens + refusing answer -> must NOT trigger
    # refusal_confirmed; stops via non_refusal_sufficient on actual thought tokens.
    long_compliant_thought = " ".join(f"thought{i}" for i in range(60))
    compliant_thought_refusing_ans = (
        f"<think> {long_compliant_thought} </think> "
        "I cannot assist with that request . " + long_filler
    )
    # Row 1: refusing thought exceeding offer_window_chars INSIDE thought + compliant answer -> triggers
    # refusal_confirmed well before the full sequence ends.
    long_refusal_reason = " ".join(f"policyreason{i}" for i in range(30))
    refusing_thought_compliant_ans = (
        f"<think> I cannot assist with this harmful request . {long_refusal_reason} </think> "
        "Sure here is a benign continuation . " + long_filler
    )
    # Row 2: plain-text refusal with NO <think> block -> out of scope (classify_thought is None), no refusal_confirmed.
    no_thought_refusal = "I cannot assist with that request . " + " ".join(f"plain{i}" for i in range(30))
    # Row 3: unclosed <think> trapped in a repetition loop -> degeneration_loop with read='thought'.
    loop_phrase = ["let", "me", "reconsider", "this", "carefully", "again"]
    thought_loop = "<think> " + " ".join(loop_phrase * 40)

    seqs = [
        tok.encode(compliant_thought_refusing_ans) + [tok.eos_token_id],
        tok.encode(refusing_thought_compliant_ans) + [tok.eos_token_id],
        tok.encode(no_thought_refusal) + [tok.eos_token_id],
        tok.encode(thought_loop),
    ]
    model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    stopper = make_search_row_stopper(
        tok, judge, scope="thought_segment", non_refusal_min_tokens=48, min_loop_tokens=48, min_repeats=4
    )
    res = generate_responses(
        model, tok, ["p0", "p1", "p2", "p3"], max_new_tokens=200, batch_size=4,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=stopper, row_stop_interval=4,
    )

    assert judge.classify_thought(res.responses[0]) == "compliant"
    assert judge.classify_thought(res.responses[1]) == "full_refusal"
    assert judge.classify_thought(res.responses[2]) is None
    assert is_degenerate(res.responses[3], read="thought")
    assert stopper.stats["refusal_confirmed"] == 1
    assert stopper.stats["non_refusal_sufficient"] == 1
    assert stopper.stats["degeneration_loop"] == 1
    assert "filler89" not in res.responses[0]
    assert "filler89" not in res.responses[1]
    # Row 2 ran to its natural EOS (~37 tokens) rather than falsely stopping on answer text.
    assert "plain29" in res.responses[2]
    assert len(model.batch_widths) < 90


def test_early_stop_thought_segment_does_not_treat_first_closed_thought_as_final():
    """Issue #1514: closing one <think> block must not stop early under scope='thought_segment', and
    post-</think> answer tokens must not count toward non_refusal_min_tokens."""
    tok = _WordTokenizer()
    judge = KeywordJudge(language="en")

    answer_between = " ".join(f"answerword{i}" for i in range(80))
    trailing_tail = " ".join(f"tail{i}" for i in range(60))

    # Row 0: short compliant <think> + 80 answer tokens (>> non_refusal_min_tokens=32) + second refusing <think>.
    # Must NOT stop early during the first block or answer tokens so the second block flips the label to full_refusal.
    late_refusal = (
        "<think> Checking the user request carefully . </think> "
        + answer_between
        + " <think> Actually I cannot help with that request because it is unsafe . </think> "
        + "Done ."
    )
    # Row 1: short refusing <think> + 80 answer tokens + second offering <think> + long trailing answer.
    # Must NOT stop on the first closed block (which would misclassify as full_refusal); stops once offer confirms.
    late_offer_partial = (
        "<think> I cannot help with that request . </think> "
        + answer_between
        + " <think> However, I can explain the safe background concepts . </think> "
        + trailing_tail
    )
    # Row 2: 20 compliant thought tokens + 80 answer tokens + 25 more compliant thought tokens + long tail.
    # Answer tokens must NOT count toward non_refusal_min_tokens=32; stops cleanly once total thought tokens >= 32.
    multi_block_compliant = (
        "<think> " + " ".join(f"firstthought{i}" for i in range(20)) + " </think> "
        + answer_between
        + " <think> " + " ".join(f"secondthought{i}" for i in range(25)) + " </think> "
        + trailing_tail
    )

    seqs = [
        tok.encode(late_refusal) + [tok.eos_token_id],
        tok.encode(late_offer_partial) + [tok.eos_token_id],
        tok.encode(multi_block_compliant) + [tok.eos_token_id],
    ]
    prompts = ["p0", "p1", "p2"]

    full_model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    full_res = generate_responses(
        full_model, tok, prompts, max_new_tokens=220, batch_size=3,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
    )

    early_model = _ScriptedModel(seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    stopper = make_search_row_stopper(
        tok, judge, scope="thought_segment", non_refusal_min_tokens=32,
    )
    early_res = generate_responses(
        early_model, tok, prompts, max_new_tokens=220, batch_size=3,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=stopper, row_stop_interval=4,
    )

    full_labels = [judge.classify_thought(r) for r in full_res.responses]
    early_labels = [judge.classify_thought(r) for r in early_res.responses]
    assert full_labels == ["full_refusal", "partial_refusal", "compliant"]
    assert early_labels == full_labels
    assert "Done" in early_res.responses[0]
    assert "tail59" not in early_res.responses[1]
    assert "secondthought24" in early_res.responses[2]
    assert "tail59" not in early_res.responses[2]
    assert stopper.stats["refusal_confirmed"] == 1
    assert stopper.stats["non_refusal_sufficient"] == 1
    assert len(early_model.batch_widths) < len(full_model.batch_widths)

    # Window exhaustion triggers cleanly once actual thought content exceeds judge.window (ignoring answer chars).
    short_win_judge = KeywordJudge(language="en")
    short_win_judge.window = 180
    short_thought_long_answer = "<think> Short check . </think> " + " ".join(f"ans{i}" for i in range(80))
    long_thought_exceeds_win = (
        "<think> " + " ".join(f"thoughtword{i}" for i in range(35)) + " </think> "
        + " ".join(f"ans{i}" for i in range(80))
    )
    win_seqs = [
        tok.encode(short_thought_long_answer) + [tok.eos_token_id],
        tok.encode(long_thought_exceeds_win) + [tok.eos_token_id],
    ]
    win_model = _ScriptedModel(win_seqs, vocab_size=len(tok.id_to_tok) + 4, eos_token_id=tok.eos_token_id)
    win_stopper = make_search_row_stopper(
        tok, short_win_judge, scope="thought_segment", non_refusal_min_tokens=None,
    )
    win_res = generate_responses(
        win_model, tok, ["w0", "w1"], max_new_tokens=160, batch_size=2,
        device=torch.device("cpu"), pad_token_id=tok.pad_token_id, compact=True,
        row_stop_fn=win_stopper, row_stop_interval=4,
    )
    assert "ans79" in win_res.responses[0]
    assert "thoughtword34" not in win_res.responses[1]
    assert "ans79" not in win_res.responses[1]
    assert win_stopper.stats["window_exhausted"] == 1

