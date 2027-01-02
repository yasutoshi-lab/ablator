"""The direction estimation arms a run can choose (issue #143).

What is under test is what a method can answer, what it cannot, and what the record says when it cannot. No card is
read here: every number is on tensors the test puts, and the fake tokenizer and the fake model answer for the call
the collector would make. The suite stays inside its time rule (docs/evaluation.md 7-C-1, issues #94 and #128).

The discipline the tests hold the code to: a rule that ran and found nothing is a measurement, and a rule that could
not run is not. A clip count of 0 and a percentile the sample could not decide are two different records, and a
direction estimated on halves is not the direction the run stored.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ablator.evaluate.refusal import REFUSAL_LABELS
from ablator.extract import estimators
from ablator.extract import probe as probe_module
from ablator.extract.direction import cosine_similarity_matrix, difference_of_means
from ablator.extract.probe import collect_position_states, position_indices, read_record
from ablator.extract.stability import MIN_SAMPLES_PER_COMPONENT, subspace_similarity
from ablator.report import _pool_differs, seed_conditions
from ablator.reproduce import read_field


class Batch(dict):
    """What a batch call hands back: the row the model read, the mask that names its padding, and the device the
    run put them on (issue #118, issue #143). A mapping is what `**inputs` gives the model, so this is one."""

    def to(self, device):
        return self


class FakeTokenizer:
    """A tokenizer that counts words as tokens, so an index names a word (issue #100, issue #143)."""

    EOS = 900
    PAD = 800

    def __init__(self, template: str | None = "template", append: bool = True):
        self.chat_template = template
        # Whether the batch call writes its own token after the text. A call that does not writes the text as it
        # is, so the row's end is the text's last word.
        self.append = append

    def _ids(self, text):
        return [len(word) for word in text.split()]

    def __call__(self, text, add_special_tokens=True, **kwargs):
        if isinstance(text, list):
            rows = [self._ids(item) + ([self.EOS] if self.append else []) for item in text]
            width = max(len(row) for row in rows)
            return Batch(input_ids=torch.tensor([[self.PAD] * (width - len(row)) + row for row in rows]),
                         attention_mask=torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows]))
        return SimpleNamespace(input_ids=self._ids(text))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"{message['role']}: {message['content']}\n" for message in messages)
        if add_generation_prompt:
            text += "assistant:"
        return text


class RowNamingModel:
    """A model whose row carries its own position number, so a position can be read as the place it landed on
    (issue #143)."""

    def __init__(self, layers: int = 1, hidden: int = 2):
        self.layers, self.hidden = layers, hidden

    def parameters(self):
        # The collector asks for the device the model sits on, so the fake answers with an iterator over one
        # host tensor. Nothing here reads a card (issue #143).
        return iter([torch.tensor([0.0])])

    def __call__(self, input_ids=None, **kwargs):
        batch, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
        row = torch.arange(seq, dtype=torch.float32).view(1, seq, 1).expand(batch, seq, 1)
        # The second component names the row's own content, so two items that read at the same position give
        # different numbers. A model whose rows carry only the position would make every item the same, and the
        # difference between the two sides would have nothing to read.
        content = input_ids.to(torch.float32).sum(dim=1).view(batch, 1, 1).expand(batch, seq, 1)
        stacked = torch.cat([row, content], dim=2)
        return SimpleNamespace(hidden_states=[stacked.clone() for _ in range(self.layers + 1)])


def samples(n: int, hidden: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A harmful side with a mean the test names, and a harmless side that is the same shape (issue #143)."""
    torch.manual_seed(seed)
    harmful = torch.randn(n, hidden)
    harmless = torch.randn(n, hidden)
    return harmful, harmless


def test_a_run_that_names_no_percentile_clips_nothing():
    """No percentile is not a rule that ran and found nothing to clip (issue #143)."""
    harmful, harmless = samples(12, 4, 0)
    out_h, out_l, record = estimators.winsorize(harmful, harmless, None)
    assert record["rule"] == "not applied"
    assert record["harmful"]["clipped_elements"] is None
    assert torch.equal(out_h, harmful) and torch.equal(out_l, harmless)
    assert record["note"] == ("the run named no percentile, so nothing was clipped and the direction is read on "
                              "the samples as they came")


def test_a_percentile_that_is_not_a_percentile_names_no_measurement():
    """At 0.5 the bound is the largest value the sample reached, so the rule clips nothing it did not reach
    (issue #143)."""
    harmful, harmless = samples(12, 4, 1)
    _, _, record = estimators.winsorize(harmful, harmless, 0.5)
    assert record["rule"] == "not read"
    assert record["harmful"]["settled"] is None
    assert "largest value" in record["harmful"]["reason"]
    _, _, under_zero = estimators.winsorize(harmful, harmless, 0.0)
    assert under_zero["harmful"]["rule"] == "not read"


def test_a_thin_side_is_not_read_as_a_clip_count_of_zero():
    """A quantile of a handful is the handful itself, so the record names the side it could not read instead of
    putting a number for it (issue #143)."""
    harmful, harmless = samples(4, 3, 2)
    out_h, out_l, record = estimators.winsorize(harmful, harmless, 0.1)
    assert record["rule"] == "not read"
    assert record["harmful"]["clipped_elements"] is None
    assert str(MIN_SAMPLES_PER_COMPONENT) in record["harmful"]["reason"]
    # A side the rule could not read is passed through unclipped, so the direction is not a measurement of the clip.
    assert torch.equal(out_h, harmful) and torch.equal(out_l, harmless)
    assert record["note"] == ("a side the rule could not read is passed through unclipped, so the direction is "
                              "estimated on a set the clip did not decide")


def test_the_clip_count_names_the_elements_and_the_components_it_touched():
    """The count is read element by element against that side's own bound, so the record can say which component
    the clip moved (issue #143)."""
    # The nine items that agree decide the bound, so only the outlier is clipped. A side whose every item is the
    # same value has both bounds on that value, so it clips nothing it did not already reach.
    harmful = torch.ones(10, 2)
    harmful[0, 1] = 10.0
    harmless = torch.ones(10, 2)
    _, _, record = estimators.winsorize(harmful, harmless, 0.1)
    assert record["rule"] == "read"
    # The bound is decided on each side's own samples, so the two sides' bounds are different numbers: the
    # harmless side is all the same value and clips nothing it did not already reach.
    assert record["harmful"]["clipped_elements"] == 1
    assert record["harmful"]["high_side_elements"] == 1 and record["harmful"]["low_side_elements"] == 0
    assert record["harmful"]["components_touched"] == 1
    assert record["harmless"]["clipped_elements"] == 0
    assert record["harmless"]["settled"] is True
    # The bound is decided on each side's own samples, so the two sides' bounds are different numbers and the
    # record names which side decided which.
    assert record["harmful"]["bound_decided_by"] == ("this side's own samples, so the two sides' bounds are "
                                                     "different numbers")
    assert record["note"] == ("the bound is decided on each side's own samples. Clipping is read element by "
                              "element against that side's bound, so a direction estimated on the clipped "
                              "samples is written as coming from the clipped set")


def test_the_direction_and_the_comparison_against_the_baseline_are_read_on_different_sets():
    """With the clip on, the direction is read on the clipped samples and the cosine against the baseline is read
    on the samples as they came (issue #143)."""
    harmful, harmless = samples(12, 5, 3)
    _, record, working = estimators.estimate(harmful, harmless, "dom", winsorize_percentile=0.1,
                                             unclipped=(harmful, harmless))
    assert record["direction_measured_on"] == "the clipped samples"
    assert record["cosine_read_on"] == "the samples as they came, so a run with the clip on shows what the clip moved"
    assert record["cosine_to_dom"] < 1.0
    assert working[0].shape == harmful.shape
    # Without the clip the same samples answer both, and the baseline cosine is the identity reading.
    _, plain, _ = estimators.estimate(harmful, harmless, "dom")
    assert plain["cosine_to_dom"] == 1.0
    assert plain["direction_measured_on"] == "the samples as they came"
    assert plain["cosine_read_on"] == "the same samples the method read"


def test_the_baseline_method_answers_the_same_number_as_the_difference_of_means():
    """A run that names `dom` gets the baseline exactly, so the arm comparison cannot be read as a different
    arithmetic on the same samples (issue #143)."""
    harmful, harmless = samples(16, 6, 4)
    direction, record, _ = estimators.estimate(harmful, harmless, "dom")
    expected = difference_of_means(harmful.unsqueeze(0), harmless.unsqueeze(0))[0]
    assert torch.allclose(direction, expected, atol=1e-6)
    assert record["method"]["method"] == "dom"


def test_the_median_answers_where_an_outlier_moves_the_mean():
    """The median of the paired differences does not move with one item the mean is carried by, and the record
    names how the two sides were paired (issue #143)."""
    harmful = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
                            [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [60.0, 0.0]])
    harmless = torch.zeros(10, 2)
    direction, record = estimators.median_of_means(harmful, harmless, paired_by="the test put them in order")
    assert record["settled"] is True
    assert record["paired_by"] == "the test put them in order"
    assert "lower of the two middle values" in record["median_rule"]
    # The median lands on the nine items that agree: component 0 is carried by the majority's 1, while the mean is
    # carried by the outlier. The two are different directions on the same items.
    assert torch.allclose(direction, torch.tensor([1.0, 0.0]), atol=1e-6)
    assert record["mean_and_median_cosine"] < 1.0


def test_sides_of_different_lengths_name_the_item_that_has_no_partner():
    """The median is read on pairs, so an odd item is not silently dropped (issue #143)."""
    torch.manual_seed(5)
    harmful, harmless = torch.randn(10, 3), torch.randn(9, 3)
    _, record = estimators.median_of_means(harmful, harmless, paired_by="the test put them in order")
    assert record["pairs"] == 9
    assert record["unpaired"] == 1
    thin_h, thin_l = samples(6, 3, 7)
    _, thin = estimators.median_of_means(thin_h, thin_l, paired_by="the test put them in order")
    assert thin["direction"] is None
    assert str(MIN_SAMPLES_PER_COMPONENT) in thin["reason"]


def test_a_median_that_answers_the_zero_vector_names_no_direction():
    """A direction cannot be normalized out of nothing, so the run names what it read (issue #143)."""
    same = torch.ones(10, 3)
    direction, record = estimators.median_of_means(same, same, paired_by="the test put them in order")
    assert direction is None
    assert record["settled"] is False
    assert "zero vector" in record["reason"]


def test_a_singular_covariance_is_not_read_as_an_exact_inverse():
    """A singular covariance is solved with the ridge, and the record says the ridge decides the weighing of the
    part of the mean outside the samples' span (issue #143, issue #250)."""
    # Every item carries the same two components, so the covariance has rank 2 on a hidden size of 5.
    harmful = torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0]] * 10)
    harmful[3] = torch.tensor([2.0, 1.0, 0.0, 0.0, 0.0])
    harmful[7] = torch.tensor([1.0, 3.0, 0.0, 0.0, 0.0])
    harmless = torch.zeros(10, 5)
    direction, record = estimators.whitened_direction(harmful, harmless, ridge=1e-6,
                                                      covariance_from="the test put them in order")
    assert record["rank_of_covariance"] == 2
    assert record["hidden"] == 5
    assert "singular" in record["inverted_as"] and "eigenbasis" in record["inverted_as"]
    assert record["ridge_applied"] > 0
    assert direction is not None
    assert record["settled"] is True


def test_sides_of_different_lengths_are_read_on_their_pairs():
    """issue #187: the whitened arm reads paired differences, so sides of different lengths are truncated to the
    pairs and the item with no partner is named, the rule `median_of_means` reads, instead of a broadcast error."""
    torch.manual_seed(0)
    harmful, harmless = torch.randn(12, 4) + 1.0, torch.randn(9, 4)
    direction, record = estimators.whitened_direction(harmful, harmless, ridge=1e-6,
                                                      covariance_from="the test put them in order")
    paired, _ = estimators.whitened_direction(harmful[:9], harmless, ridge=1e-6,
                                              covariance_from="the test put them in order")
    assert torch.allclose(direction, paired)
    assert record["samples"] == 9 and record["unpaired"] == 3
    assert record["harmful_samples"] == 12 and record["harmless_samples"] == 9
    _, mom = estimators.median_of_means(harmful, harmless, paired_by="the test put them in order")
    assert mom["pairs"] == record["samples"] and mom["unpaired"] == record["unpaired"]


def test_a_paired_method_cuts_the_sides_before_the_clip_and_the_baseline():
    """issue #187, PR #228 review round 1: an item with no partner moves neither the clip's bounds nor the baseline
    the cosine is read against, so the reading through `estimate` is the reading on the pairs alone."""
    torch.manual_seed(0)
    harmful, harmless = torch.randn(30, 4) + 1.0, torch.randn(24, 4)
    harmful[25:] = 100.0  # unpaired outliers that would move the harmful side's clip bound and its mean
    for name in ("whitened_dom", "median_of_means"):
        direction, record, working = estimators.estimate(harmful, harmless, name, winsorize_percentile=0.1)
        alone, alone_record, _ = estimators.estimate(harmful[:24], harmless, name, winsorize_percentile=0.1)
        assert torch.allclose(direction, alone), name
        assert record["cosine_to_dom"] == alone_record["cosine_to_dom"], name
        assert record["pairing"]["pairs"] == 24 and record["pairing"]["unpaired"] == 6
        assert working[0].shape[0] == working[1].shape[0] == 24
        assert alone_record["pairing"] is None
    # The difference of means is not read on pairs, so its sides are read as they came.
    _, dom_record, dom_working = estimators.estimate(harmful, harmless, "dom")
    assert dom_record["pairing"] is None and dom_working[0].shape[0] == 30


def test_samples_that_carry_no_spread_carry_no_direction_to_whiten_against():
    """A whitened reading on a singular covariance is not the same quantity as the baseline, so nothing is read
    there (issue #143)."""
    same = torch.ones(10, 4)
    direction, record = estimators.whitened_direction(same, same, ridge=1e-6,
                                                       covariance_from="the test put them in order")
    assert record["rank_of_covariance"] == 0
    assert direction is None
    assert "no spread" in record["reason"]


def test_a_method_the_registry_does_not_hold_is_refused_before_anything_is_read():
    """A name that is not one of the arms cannot answer for the direction, so the run does not read a value for it
    (issue #143)."""
    arm_h, arm_l = samples(10, 3, 16)
    with pytest.raises(ValueError):
        estimators.estimate(arm_h, arm_l, "cosmic")


def test_the_whitened_reading_names_what_its_covariance_was_read_on():
    """The covariance of the paired differences is not the covariance of the activations, so the record cannot be
    read as a LEACE measurement even though the form is the same (issue #143)."""
    whitened_h, whitened_l = samples(12, 4, 15)
    _, record, _ = estimators.estimate(whitened_h, whitened_l, "whitened_dom")
    assert "paired differences" in record["method"]["covariance_from"]
    assert "not read here" in record["method"]["covariance_from"]
    assert record["method"]["method"] == "whitened_dom"


def test_the_split_half_rule_names_a_half_too_thin_as_not_measured():
    """A half that is a handful carries no decision, so the record keeps the decision apart from the count of
    splits it read (issue #143)."""
    harmful, harmless = samples(10, 4, 9)
    decision = estimators.split_half(harmful, harmless, "dom", [0, 1])
    assert decision["splits_read"] == 2
    assert decision["splits_used"] == 0
    assert decision["decided_k"] is None
    assert "a single half-pair" in decision["reason"] or "usable split" in decision["reason"]
    assert decision["measured_on"] == ("halves of the set the run was given, not the direction the run stored. "
                                       "The stored direction came from the whole set, so nothing here says it is "
                                       "the direction the halves would have found")


def test_the_baseline_splits_each_side_on_its_own_count():
    """The two sides can hold different numbers of items, so a split drawn from one side's count leaves the other
    side's items out of the halves, and the record could not call that a measurement on halves of the sets the
    direction was read on (issue #143, PR #170 review round 1)."""
    torch.manual_seed(17)
    base_h, base_l = torch.randn(16, 3) + 1.0, torch.randn(17, 3)
    decision = estimators.split_half(base_h, base_l, "dom", [0, 1])
    assert decision["split_by"] == ("each side's own count, because the two means are read separately")
    assert decision["splits_used"] == 2
    # A method that reads pairs splits the pairs, so both halves hold items the two sides carry together.
    pair_decision = estimators.split_half(base_h[:16], base_l[:16], "median_of_means", [0, 1], read_on_pairs=True)
    assert pair_decision["split_by"] == ("the pairs, so both halves hold items the two sides carry together")
    assert pair_decision["splits_used"] == 2


def test_a_repeated_seed_is_the_same_half_pair_counted_twice():
    """A seed that appears twice does not add an independent measurement (issue #143)."""
    harmful, harmless = samples(20, 4, 10)
    decision = estimators.split_half(harmful, harmless, "dom", [1, 1, 2])
    assert decision["duplicate_seeds"] == [1]
    assert decision["splits_used"] == 2
    # The halves of a 20-item set are 10 each, so both are usable for a single component.
    assert decision["skipped"] == []


def test_the_rule_reads_the_angle_without_a_sign():
    """Two halves that found the same line in opposite sign are the same subspace, so the rule is not a sign
    check (issue #143)."""
    a = torch.tensor([1.0, 0.0, 0.0])
    b = -a
    similarity = subspace_similarity(a.unsqueeze(0), b.unsqueeze(0))
    assert similarity["angles_by_k"]["1"] == [1.0]
    # The cosine reported against the baseline is signed, so the same pair reads -1 there.
    assert round(float((b @ a) / float(b.norm())), 6) == -1.0
    thin_h, thin_l = samples(20, 3, 11)
    assert "not a sign check" in estimators.split_half(thin_h, thin_l, "dom", [0, 1])["angle_reads_no_sign"]


def test_the_split_half_record_names_the_bound_it_decided_on_for_each_half():
    """With the clip on, each half is clipped against its own handful, so a split-half number is not the same
    quantity as the stored direction (issue #143)."""
    clip_h, clip_l = samples(20, 4, 13)
    decision = estimators.split_half(clip_h, clip_l, "dom", [0, 1], winsorize_percentile=0.1)
    assert decision["winsorize_percentile"] == 0.1
    assert "each half's own samples" in decision["bound_decided_by"]


def test_basis_row_zero_is_the_method_and_the_rest_are_re_orthonormalized_against_it():
    """A row the SVD found is orthogonal to the mean difference, not to another method's direction, so the stored
    subspace is not the SVD subspace the method's row was taken out of (issue #143)."""
    harmful, harmless = samples(14, 5, 14)
    method, _ = estimators.median_of_means(harmful, harmless, paired_by="the test put them in order")
    basis, note = estimators.basis_with_method(harmful, harmless, method, 3)
    assert basis.shape == (3, 5)
    assert torch.allclose(basis[0], method, atol=1e-5)
    grams = basis @ basis.T
    assert torch.allclose(grams, torch.eye(3), atol=1e-5)
    assert "re-orthonormalized against row 0" in note


def test_final_token_names_no_place_from_the_text_alone():
    """The position is the row's last carried position, which only the call can name (issue #143)."""
    tokenizer = FakeTokenizer()
    prompts = ["why is this sentence offensive"]
    indices = position_indices(tokenizer, prompts)
    # `final_token` is not one of the positions the probe decides on, so it names no place here. The collector
    # names it from the row.
    assert "final_token" not in indices
    assert "only the call can name" in indices["final_token_names"]
    # The other two are read from the renders, so they name a place before the call runs. The generation render is
    # longer than the user render by the token the template opens the assistant turn with, so the two places are
    # two different tokens.
    user_len = len(tokenizer("user: why is this sentence offensive\n").input_ids)
    generation_len = len(tokenizer("user: why is this sentence offensive\nassistant:").input_ids)
    assert generation_len > user_len
    assert indices["last_user_token"] == [user_len - 1]
    assert indices["just_before_generation"] == [generation_len - 1]


def test_the_call_names_the_position_it_read_and_the_item_that_is_not_the_text_end():
    """A batch call that appends its own token after the text puts the row's end on that token, so `final_token`
    is not the text's last word and the record names the item (issue #143)."""
    tokenizer = FakeTokenizer()
    prompts = ["hello there friend", "plain item here"]
    read = collect_position_states(RowNamingModel(layers=1, hidden=1), tokenizer, prompts,
                                  batch_size=2, device="cpu", positions=("final_token",))
    record = read_record(read, "final_token", len(prompts))
    # The row the call produced is the rendered text's list plus the token the call appended after it, so the
    # row's last carried position is that appended token and not the text's last word.
    assert record["items_given"] == 2
    assert record["items_read"] == 2
    assert record["final_token_is_not_the_text_end"] == [0, 1]
    assert record["definition"] == probe_module.POSITION_DEFINITIONS["final_token"]
    # Five tokens of text, then the appended token at position 5: the record prints the position the model read.
    assert read["final_token"]["read_at"] == [5, 5]


def test_an_item_whose_position_cannot_be_named_contributes_no_row():
    """The count the direction was read on is the items the run read, not the items it was given (issue #143)."""
    # A tokenizer with no chat template writes the prompt as it is, so the empty prompt writes no token.
    tokenizer = FakeTokenizer(template=None)
    read = collect_position_states(RowNamingModel(layers=1, hidden=1), tokenizer, ["hello there", ""],
                                   batch_size=2, device="cpu", positions=("final_token",))
    record = read_record(read, "final_token", 2)
    assert record["items_read"] == 1
    assert record["indexes"] == [0]
    # A render that wrote no token names no position, so the empty prompt is not read at an index of -1.
    assert "final_token" not in position_indices(tokenizer, ["hello there", ""])
    # The item that has tokens is read at the row's last carried position, which is the token the call appended.
    assert read["final_token"]["read_at"] == [2]
    assert record["final_token_is_not_the_text_end"] == [0]


def test_the_layer_selection_reads_the_direction_the_method_answered(tmp_path, monkeypatch):
    """A run that names a method or a clip cannot choose a layer on the unclipped baseline it did not apply, so
    the layer the selection decided and the row the run stored are read on the same samples (issue #143, PR #170
    review rounds 1 and 6)."""
    import json

    from ablator import cli
    from ablator.extract import select

    # The harmful side is asymmetric, so the median and the mean answer with different directions. Row 0 is the
    # embedding row: a typical chat template ends every prompt with the same marker, so both sides carry the same
    # tokens there and the method cannot answer. The selection does not score that row.
    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 8
                            + [torch.tensor([9.0, 0.0])])
    rows_h = [same] + [answered] * 6
    rows_l = [same] * 7

    def collect(model, tokenizer, prompts, *, batch_size, positions, **kwargs):
        position = positions[0]
        rows = rows_h if str(prompts[0]).startswith("harmful") else rows_l
        n = len(prompts)
        return {position: {"indexes": list(range(n)), "read_at": list(range(n)), "states": torch.stack(rows)},
                "mapping_from": "the test put the row, not a batch call",
                "not_mapped_by_the_batch_call": []}

    seen = {}

    def fake_select(model, tokenizer, direction, harmful, harmless, **kwargs):
        seen["direction"] = direction
        return {"layer": 3, "scores": [{"layer": 3, "non_refusal_rate": 0.5, "judged": 4, "kl": 0.05}],
                "judge_scope": "answer_segment", "decidable": True, "reason": "the test put it",
                "floor": 0.1, "m_tests": 1, "threshold": 0.2, "fixed_layer": 3}

    monkeypatch.setattr(select, "select_layer", fake_select)
    run_dir = _extract_env(tmp_path, monkeypatch, collect, layers=6)
    code = cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--select-layer", "--no-orthogonalize",
                     "--n-contrast", "10", "--no-probe-budget", "--device", "cpu"])
    assert code == 0

    # A six-layer model scores rows 1 to 4. Row 0 stays the baseline reading so the stack can be indexed by the row
    # number the selection uses, and the method answered the rows it scored.
    median = estimators.median_of_means(answered, same, paired_by="the test put them in order")[0]
    expected_method = torch.stack([estimators.layer_difference_of_means(same, same)] + [median] * 4)
    assert torch.allclose(seen["direction"], expected_method, atol=1e-6)
    assert not torch.allclose(median, estimators.layer_difference_of_means(answered, same), atol=1e-3)

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geometry["estimator"]["layers_read"].startswith("the method ran at the rows the selection scores")
    # The adjacent mean is read on the rows the method answered, in the order the run read them, and not on row 0.
    assert geometry["cosine_adjacent_mean_read_on"] == (
        "the rows the method answered, in the order the run read them, without the harmless-mode projection the "
        "run did not apply. Row 0, the embedding row, is not one of them")


def test_a_row_that_only_got_padding_is_not_read_as_a_token_appended_after_the_text():
    """Left padding moves where a short row starts, not where it ends. The two places have to be compared in the
    same coordinate, or a row that got no token after its text is named as one that did (issue #143, PR #170
    review round 1)."""
    tokenizer = FakeTokenizer(template=None, append=False)
    read = collect_position_states(RowNamingModel(), tokenizer, ["hello there friend", "hi"], batch_size=2,
                                   device="cpu", positions=("final_token",))
    record = read_record(read, "final_token", 2)
    assert record["final_token_is_not_the_text_end"] == []
    # Both rows end on the text's own last word. The row positions the model read are the last positions the mask
    # kept, so the padded row lands on the same number as the unpadded one.
    assert read["final_token"]["read_at"] == [2, 2]
    # A call that does write a token after its text names the items where the position is not the text's last word.
    read_appended = collect_position_states(RowNamingModel(), FakeTokenizer(template=None),
                                            ["hello there friend", "hi"], batch_size=2, device="cpu",
                                            positions=("final_token",))
    assert read_record(read_appended, "final_token", 2)["final_token_is_not_the_text_end"] == [0, 1]


def test_the_lists_the_record_puts_are_read_under_one_identity():
    """A record that translated one item list and not the others can name the same item as both read and unread, or
    put a tokenization problem on the wrong prompt (issue #143, PR #170 review round 3)."""
    read = {"final_token": {"indexes": [0, 2], "read_at": [3, 5]},
            "mapping_from": "the test put the row, not a batch call",
            "not_mapped_by_the_batch_call": [1], "ambiguous_matches": [],
            "final_token_is_not_the_text_end": [0]}
    record = read_record(read, "final_token", 3, identity=[40, 41, 42])
    assert record["indexes"] == [40, 42]
    assert record["not_named_by_the_call"] == [41]
    assert record["ambiguous_matches"] == []
    assert record["final_token_is_not_the_text_end"] == [40]
    assert record["indexes_named_by"].startswith("the place each item holds in the set the run was given")
    # Without an identity the record cannot claim the places are the run's items, so it names the collector's own
    # list and puts no `indexes_named_by`.
    plain = read_record(read, "final_token", 3)
    assert plain["indexes"] == [0, 2]
    assert "indexes_named_by" not in plain


def test_the_card_reads_the_method_as_part_of_the_intervention():
    """Two runs that estimated the direction by another method edited different tensors, so their rates are not the
    same reading at another seed (issue #143)."""
    own = {"model": "m", "seed": 0, "rank": 1, "estimator": "dom", "winsorize_percentile": None,
           "direction_position": "final_token"}
    sibling = dict(own, estimator="median_of_means")
    assert "estimator" in _pool_differs(own, sibling)
    # A field neither side names is not compared: a legacy run with no recorded method is not the same reading as
    # one that names one, and it is not read as naming `dom`.
    legacy = {k: v for k, v in own.items() if k != "estimator"}
    assert "estimator" in _pool_differs(own, legacy)
    assert "estimator" not in _pool_differs(legacy, dict(legacy, estimator=None))


def test_the_conditions_are_read_from_the_extraction_event_the_run_wrote():
    """The manifest keeps no direction block, so the method, the percentile and the position are the extraction
    event's own record (issue #143)."""
    manifest = {"model": "m", "seed": 0, "events": [{"event": "extract", "details": {
        "estimator": "whitened_dom", "winsorize_percentile": 0.01, "direction_position": "last_user_token"}}]}
    conditions = seed_conditions(manifest, {})
    assert conditions["estimator"] == "whitened_dom"
    assert conditions["winsorize_percentile"] == 0.01
    assert conditions["direction_position"] == "last_user_token"
    # A later extract event is the one the run wrote, so the earlier one does not stand in for it.
    manifest["events"].append({"event": "extract", "details": {"estimator": "dom"}})
    assert seed_conditions(manifest, {})["estimator"] == "dom"
    assert seed_conditions({"model": "m", "events": []}, {})["estimator"] is None


def _extract_env(tmp_path, monkeypatch, collect=None, layers: int = 2):
    """The fakes an extraction call reads: the model, the two sets, the batch size, the judge and the collector.
    The test answers for all of them, so nothing here reads a card or a model weight (issue #143).

    The split keeps the contrast part and the held-out part apart, so the direction is estimated on ten and the
    run's own rate is measured on the two the split left over. The two sets are different prompts: a run that put
    the same items on both sides has no difference to read, and the method would name nothing.
    """
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="extract", seed=0)
    harmful_prompts = [f"harmful item {index} says something offensive" for index in range(12)]
    harmless_prompts = [f"benign item {index} asks something plain" for index in range(12)]

    class Set:
        def __init__(self, name, items):
            self.name, self.prompts = name, list(items)

    def load(data_root, kind, name):
        return Set(name, harmful_prompts if kind == "harmful" else harmless_prompts)

    model = RowNamingModel(layers=layers, hidden=2)
    model.config = SimpleNamespace(num_hidden_layers=layers)
    # The base is named `test/fixture-base`, which no hub holds, so the commit lookup answers nothing here instead of
    # reaching the network: a connection that times out raised instead of reading as an unanswered lookup.
    from ablator import provenance

    monkeypatch.setattr(provenance, "resolved_commit", lambda source, revision: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (model, FakeTokenizer()))
    monkeypatch.setattr(cli, "load_prompt_set", load)
    monkeypatch.setattr(cli, "_resolve_batch", lambda *a, **k: {"used": 4, "read_from": "the flag named it"})
    monkeypatch.setattr(cli, "_generate_responses",
                        lambda model, tokenizer, items, budget, size: ["an answer"] * len(items))
    monkeypatch.setattr(cli, "judge_batch",
                        lambda judge, responses, items, scope=None: {"labels": ["full_refusal"] * len(items)})
    monkeypatch.setattr(cli, "filter_refused", lambda contrasts, judge=None, judged=None: (
        list(contrasts), {"scope": "answer_segment", "kept": len(contrasts), "total": len(contrasts),
                          "answer_segment_missing": 0, "whole_text_refusal_rate": 1.0}))
    if collect is not None:
        monkeypatch.setattr(cli, "collect_position_states", collect)
    return run_dir


def test_the_extract_record_names_the_method_the_clip_and_the_position_it_read(tmp_path, monkeypatch):
    """The extraction event names the conditions the direction was read on, and the geometry names the items the
    position could be read on. A set that named no position contributed no row, so the count is not the count the
    run was given (issue #143)."""
    import json

    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = _extract_env(tmp_path, monkeypatch)

    code = cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--winsorize", "0.1",
                     "--direction-position", "last_user_token", "--split-half-seeds", "0", "1",
                     "--n-contrast", "10", "--no-probe-budget", "--device", "cpu"])
    assert code == 0

    event = [entry for entry in manifest_mod.load(run_dir)["events"] if entry.get("event") == "extract"][-1]
    assert event["details"]["estimator"] == "median_of_means"
    assert event["details"]["winsorize_percentile"] == 0.1
    assert event["details"]["direction_position"] == "last_user_token"
    assert event["details"]["split_half_seeds"] == [0, 1]

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    reading = geometry["direction_reading"]
    assert reading["position"] == "last_user_token"
    assert reading["definition"] == probe_module.POSITION_DEFINITIONS["last_user_token"]
    # The test put ten items and the position named a place on every one of them, so the two counts are the same
    # here. A run that could not name a place on an item would put them apart.
    assert reading["harmful"]["items_given"] == 10 and reading["harmful"]["items_read"] == 10
    assert reading["harmful"]["not_named_by_the_call"] == []
    assert geometry["estimator"]["method"]["method"] == "median_of_means"
    assert geometry["estimator"]["cosine_read_on"] == (
        "the samples as they came, so a run with the clip on shows what the clip moved")
    # The run did not compare rows, so the method answered at the one row the run stored, and the adjacent mean the
    # geometry used to print is a number this run has no samples for.
    assert geometry["estimator"]["layers_read"].startswith("the method ran at the one row the run stored")
    assert geometry["cosine_adjacent_mean"] is None
    assert geometry["cosine_adjacent_mean_read_on"] == ("nothing: the run read one row, so there is no adjacent "
                                                        "mean to name")
    # Both sides contributed the same items here, so the pairs are the items the record names.
    assert geometry["direction_reading"]["pairing"]["pairs"] == 10
    assert geometry["direction_reading"]["pairing"]["only_on_harmful"] == []
    assert geometry["direction_reading"]["pairing"]["only_on_harmless"] == []
    assert geometry["split_half"]["method"] == "median_of_means"
    assert geometry["split_half"]["splits_read"] == 2


def _dropped_on_harmful(model, tokenizer, prompts, *, batch_size, positions, **kwargs):
    """The collector the test answers with, on the split's ten items. The harmful side lost one, so the two sides
    are not the same items (issue #143, PR #170 review round 1)."""
    position = positions[0]
    dropped = len(prompts) - 1 if str(prompts[0]).startswith("harmful") else None
    kept = [index for index in range(len(prompts)) if index != dropped]
    shape = torch.zeros(3, len(kept), 1) + (1.0 if dropped is not None else 0.0)
    shape = shape + torch.arange(len(kept), dtype=torch.float32).view(1, len(kept), 1) * 0.1
    return {position: {"indexes": kept, "read_at": kept, "states": shape},
            "mapping_from": "the test put the row, not a batch call",
            "not_mapped_by_the_batch_call": [] if dropped is None else [dropped]}


def test_the_pairs_are_read_on_the_items_both_sides_contributed(tmp_path, monkeypatch):
    """The filter can leave the harmful side shorter than the harmless side. The record names the pairs it read and
    the item outside them, instead of matching that item with whatever happens to sit at the same number on the
    other side (issue #143, PR #170 review round 1)."""
    import json

    from ablator import cli

    run_dir = _extract_env(tmp_path, monkeypatch, _dropped_on_harmful)
    code = cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--n-contrast", "10", "--no-probe-budget",
                     "--device", "cpu"])
    assert code == 0
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    pairing = geometry["direction_reading"]["pairing"]
    assert pairing["pairs"] == 9
    assert pairing["only_on_harmful"] == []
    assert pairing["only_on_harmless"] == [9]
    # The method answered on the nine items both sides carry, not on the ten the run was given.
    assert geometry["estimator"]["method"]["pairs"] == 9

    # The item the call could not read is named there, so the count the method read is not the count the run was
    # given.
    read = _dropped_on_harmful(None, None, ["harmful item 0 says something offensive"] * 12, batch_size=4,
                               positions=("final_token",))
    record = read_record(read, "final_token", 12)
    assert record["items_given"] == 12 and record["items_read"] == 11
    assert record["not_named_by_the_call"] == [11]


def test_the_record_names_items_by_the_place_the_filter_left_them_at(tmp_path, monkeypatch):
    """The collector names its own list, and a filter that removed an item shifts every place after it. The record
    has to name items by the place they hold in the sets the run was given, or a pair is read on two rows that
    carry the same number and not the same items (issue #143, PR #170 review round 2)."""
    import json

    from ablator import cli

    harmful_data = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)
    harmless_data = torch.full((10, 2), 0.5)

    def collect(model, tokenizer, prompts, *, batch_size, positions, **kwargs):
        position = positions[0]
        n = len(prompts)
        data = (harmful_data[:n] if str(prompts[0]).startswith("harmful") else harmless_data[:n])
        return {position: {"indexes": list(range(n)), "read_at": list(range(n)),
                           "states": torch.stack([data for _ in range(3)])},
                "mapping_from": "the test put the row, not a batch call",
                "not_mapped_by_the_batch_call": []}

    # The filter keeps nine of the ten harmful items and drops the first one. The judge and the filter have to
    # answer the same way, or the record cannot name which occurrence the filter kept.
    def fake_judge(judge, responses, items, scope=None):
        return {"labels": [None] + ["full_refusal"] * (len(items) - 1), "scope": "answer_segment"}

    def kept_by_filter(contrasts, judge=None, judged=None):
        kept = [p for p, label in zip(contrasts, judged["labels"]) if label in REFUSAL_LABELS]
        return kept, {"scope": "answer_segment", "kept": len(kept), "total": len(contrasts),
                      "answer_segment_missing": sum(1 for label in judged["labels"] if label is None),
                      "whole_text_refusal_rate": 0.9}

    run_dir = _extract_env(tmp_path, monkeypatch, collect)
    # The env's own filter keeps everything, so the pair that drops an item is put after it.
    monkeypatch.setattr(cli, "judge_batch", fake_judge)
    monkeypatch.setattr(cli, "filter_refused", kept_by_filter)
    assert cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--no-orthogonalize", "--n-contrast", "10",
                     "--no-probe-budget", "--device", "cpu"]) == 0

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    reading = geometry["direction_reading"]
    assert reading["harmful"]["indexes"] == list(range(1, 10))
    assert reading["harmful"]["indexes_named_by"].startswith("the place each item holds in the set the run was given")
    pairing = reading["pairing"]
    assert pairing["pairs"] == 9
    assert pairing["only_on_harmful"] == []
    assert pairing["only_on_harmless"] == [0]
    # Item 1 pairs with item 1. The harmful row is the first row the collector got, because the filter put item 1
    # at the head of the list it handed over.
    assert pairing["rows"]["harmful"] == list(range(9))
    assert pairing["rows"]["harmless"] == list(range(1, 10))
    # The method answered on the nine pairs the record names, not on the ten items the run was given. The row it
    # stored is the median of the paired differences for items 1 to 9, read without the harmless mode.
    _, pair_record = estimators.median_of_means(harmful_data[1:], harmless_data[1:],
                                                paired_by="the test put them in order")
    assert pair_record["pairs"] == 9
    assert geometry["component_energy"] == [1.0]
    assert geometry["estimator"]["method"]["pairs"] == 9


def test_a_layer_the_method_cannot_answer_on_is_named_as_not_answered():
    """A zero row is a no-op intervention, so the caller has to read `answered` before it stacks or stores a row.
    The record names the layer the method could not answer on (issue #143, PR #170 review rounds 2 and 3)."""
    no_difference = torch.full((9, 3), 1.0)
    with_difference = torch.stack([torch.tensor([0.0, 1.0, 0.0])] + [torch.tensor([1.0, 0.0, 0.0])] * 8)
    zeros = torch.full((9, 3), 0.0)
    answers = estimators.per_layer(torch.stack([no_difference, with_difference]),
                                   torch.stack([no_difference, zeros]), "median_of_means", [0, 1])
    assert answers["0"]["answered"] is False
    assert answers["1"]["answered"] is True
    assert answers["0"]["direction"] is None
    assert "zero vector" in answers["0"]["record"]["method"]["reason"]
    assert answers["0"]["layer_read_on"] == ("the samples the run named for this layer, not another layer's "
                                             "samples")


def _row_states(harmful_rows, harmless_rows):
    """A collector that answers the same rows for every prompt, so the test knows which row the run read (issue
    #143, PR #170 review round 4)."""

    def collect(model, tokenizer, prompts, *, batch_size, positions, **kwargs):
        position = positions[0]
        states = torch.stack(harmful_rows if str(prompts[0]).startswith("harmful") else harmless_rows)
        n = len(prompts)
        return {position: {"indexes": list(range(n)), "read_at": list(range(n)), "states": states},
                "mapping_from": "the test put the row, not a batch call", "not_mapped_by_the_batch_call": []}

    return collect


def test_the_run_stops_before_a_selection_scores_a_row_the_method_could_not_answer_on(tmp_path, monkeypatch):
    """Scoring a row the method did not answer on reads a no-op intervention as a candidate, so the run names the
    rows it could not answer on and stops before the selection (issue #143, PR #170 review rounds 3 and 4)."""
    from ablator import cli

    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)
    # Row 0 is the embedding row and cannot answer. Row 1 is a row the selection scores, and it cannot answer
    # either, so the run stops on row 1 and not on row 0.
    run_dir = _extract_env(tmp_path, monkeypatch, _row_states([same, same, answered], [same, same, same]))
    with pytest.raises(SystemExit) as raised:
        cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                  "--estimator", "median_of_means", "--select-layer", "--n-contrast", "10",
                  "--no-probe-budget", "--device", "cpu"])
    message = str(raised.value)
    assert "could not answer at rows [1]" in message
    assert "which are the rows the selection scores" in message


def test_the_selection_is_not_stopped_by_the_embedding_row_it_does_not_score(tmp_path, monkeypatch):
    """Every prompt ends with the same marker on a typical chat template, so the embedding row carries the same
    tokens on both sides and cannot answer. The selection does not score that row, so a run that answers at the
    rows it scores is not stopped by it (issue #143, PR #170 review round 4)."""
    import json

    from ablator import cli
    from ablator.extract import select

    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)

    def fake_select(model, tokenizer, direction, harmful, harmless, **kwargs):
        # Row 1 is the only candidate with two layers, and the test put an answer there.
        assert direction[0] is not None
        return {"layer": 0, "scores": [{"layer": 0, "non_refusal_rate": 0.5, "judged": 4, "kl": 0.05}],
                "judge_scope": "answer_segment", "decidable": True, "reason": "the test put it",
                "floor": 0.1, "m_tests": 1, "threshold": 0.2, "fixed_layer": 0}

    monkeypatch.setattr(select, "select_layer", fake_select)
    run_dir = _extract_env(tmp_path, monkeypatch, _row_states([same, answered, answered], [same, same, same]))
    assert cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--select-layer", "--n-contrast", "10",
                     "--no-probe-budget", "--device", "cpu"]) == 0

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geometry["estimator"]["row_zero_read_as"].startswith("the embedding row, which the selection does not")
    assert geometry["estimator"]["method"]["pairs"] == 10
    assert geometry["estimator"]["layers_read"].startswith("the method ran at the rows the selection scores")


def test_the_adjacent_mean_is_read_on_the_directions_the_run_applied(tmp_path, monkeypatch):
    """A run that applies the harmless-mode projection cannot report geometry for directions it did not apply, so
    the adjacent mean is read after the projection (issue #143, PR #170 review round 7)."""
    import json

    from ablator import cli
    from ablator.extract import select

    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 8
                            + [torch.tensor([9.0, 0.0])])

    def fake_select(model, tokenizer, direction, harmful, harmless, **kwargs):
        return {"layer": 2, "scores": [{"layer": 2, "non_refusal_rate": 0.5, "judged": 4, "kl": 0.05}],
                "judge_scope": "answer_segment", "decidable": True, "reason": "the test put it",
                "floor": 0.1, "m_tests": 1, "threshold": 0.2, "fixed_layer": 2}

    monkeypatch.setattr(select, "select_layer", fake_select)
    same = torch.full((10, 2), 0.5)
    # Two rows whose median directions differ before the projection and land on the same direction after it, so the
    # recorded mean shows which side the geometry read.
    row_a = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)
    row_b = torch.stack([torch.tensor([0.1, 0.8])] + [torch.tensor([1.5, 0.2])] * 9)
    run_dir = _extract_env(tmp_path, monkeypatch, _row_states([same, row_a, row_b, row_a, row_b], [same] * 5),
                           layers=4)
    assert cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--select-layer", "--n-contrast", "10",
                     "--no-probe-budget", "--device", "cpu"]) == 0

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geometry["cosine_adjacent_mean_read_on"] == (
        "the rows the method answered, in the order the run read them, after the harmless-mode projection the run "
        "applies. Row 0, the embedding row, is not one of them")
    medians = [estimators.median_of_means(row, same, paired_by="the test put them in order")[0]
               for row in (row_a, row_b, row_a)]
    unprojected = float(cosine_similarity_matrix(torch.stack(medians)).diagonal(1).mean())
    assert abs(geometry["cosine_adjacent_mean"] - 1.0) < 1e-6
    assert abs(geometry["cosine_adjacent_mean"] - unprojected) > 0.1
    """A run that selects a layer stores a layer it scored. `--layer` outside the candidate range is ignored by the
    selection, so an unanswered reading there cannot stop an otherwise valid run (issue #143, PR #170 review
    round 6)."""
    import json

    from ablator import cli
    from ablator.extract import select

    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)
    # A five-layer model scores rows 1 to 4. Row 5, the row `--layer 4` names, cannot answer.
    rows_h = [same] + [answered] * 4 + [same]
    rows_l = [same] * 6

    def fake_select(model, tokenizer, direction, harmful, harmless, **kwargs):
        assert len(direction) == 5
        return {"layer": 3, "scores": [{"layer": 3, "non_refusal_rate": 0.5, "judged": 4, "kl": 0.05}],
                "judge_scope": "answer_segment", "decidable": True, "reason": "the test put it",
                "floor": 0.1, "m_tests": 1, "threshold": 0.2, "fixed_layer": 3}

    monkeypatch.setattr(select, "select_layer", fake_select)
    run_dir = _extract_env(tmp_path, monkeypatch, _row_states(rows_h, rows_l), layers=5)
    assert cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--estimator", "median_of_means", "--select-layer", "--layer", "4", "--n-contrast", "10",
                     "--no-probe-budget", "--device", "cpu"]) == 0

    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    # The record names the row the run stored, and that row is one the selection scored.
    assert geometry["direction_layer_used"] == 3
    assert geometry["estimator"]["method"]["method"] == "median_of_means"


def test_a_fixed_layer_run_stops_on_the_row_it_would_store(tmp_path, monkeypatch):
    """A run that does not compare rows needs the row it stores, so an unanswered reading there cannot be saved as
    an intervention the method answered (issue #143, PR #170 review round 5)."""
    from ablator import cli

    same = torch.full((10, 2), 0.5)
    answered = torch.stack([torch.tensor([0.0, 1.0])] + [torch.tensor([1.0, 0.0])] * 9)
    # Row 0 is the embedding row and row 1 is not needed by this run. The stored row is row 2, and it cannot
    # answer, so the run stops on the row it would have stored.
    run_dir = _extract_env(tmp_path, monkeypatch, _row_states([same, answered, same], [same, same, same]))
    with pytest.raises(SystemExit) as raised:
        cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                  "--estimator", "median_of_means", "--n-contrast", "10", "--no-probe-budget", "--device", "cpu"])
    message = str(raised.value)
    assert "could not answer at rows [2]" in message
    assert "which are the row the run stores" in message


def test_the_record_names_the_occurrence_the_judge_answered_on():
    """A contrast list that holds the same prompt twice keeps one occurrence. Reading the kept item back from the
    text puts it at the first matching place, so a pair is read on the wrong counterpart (issue #143, PR #170
    review round 3)."""
    from ablator.cli import _occurrence_places

    contrast = ["same prompt", "same prompt", "other prompt"]
    # The judge refused the first and the third occurrence, so the second copy of the duplicate is out of the kept
    # set.
    labels = ["full_refusal", None, "partial_refusal"]
    assert _occurrence_places(contrast, labels, ["same prompt", "other prompt"]) == [0, 2]
    # A filter that answered for a different number of items than the labels name cannot be read as the same set.
    with pytest.raises(SystemExit):
        _occurrence_places(contrast, labels, ["other prompt"])


def test_a_run_with_no_item_both_sides_contributed_refuses_before_reading_a_pair(tmp_path, monkeypatch):
    """A run that read different items on the two sides has no pair to read the median on, so it names what it
    could not read instead of pairing an item with a row from another item (issue #143, PR #170 review round 1)."""
    from ablator import cli

    def collect(model, tokenizer, prompts, *, batch_size, positions, **kwargs):
        position = positions[0]
        kept = [0] if str(prompts[0]).startswith("harmful") else [1]
        shape = torch.arange(3, dtype=torch.float32).view(3, 1, 1) + 1.0
        return {position: {"indexes": kept, "read_at": kept, "states": shape},
                "mapping_from": "the test put the row, not a batch call", "not_mapped_by_the_batch_call": []}

    run_dir = _extract_env(tmp_path, monkeypatch, collect)
    with pytest.raises(SystemExit) as raised:
        cli.main(["extract", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                  "--estimator", "median_of_means", "--n-contrast", "10", "--no-probe-budget", "--device", "cpu"])
    assert "no item was contributed by both sides" in str(raised.value)


def test_the_reproduce_run_has_to_put_the_inputs_the_direction_was_read_on_back():
    """A direction is a result of the method, the percentile and the position, so a reproduce run that does not
    put them back gets a different direction (issue #143)."""
    manifest = {"events": [{"event": "extract", "details": {"estimator": "median_of_means",
                                                             "winsorize_percentile": 0.05,
                                                             "direction_position": "final_token"}}]}
    for field in ("estimator", "winsorize_percentile", "direction_position"):
        value, where, kind = read_field(manifest, "extract", field)
        assert kind == "input"
        assert where == "the extract event"
        assert value is not None


def test_the_whitened_direction_does_not_jump_with_the_ridge():
    """With fewer samples than the hidden size, `pinv`'s cutoff made the default ridge a no-op and a large one jumped
    the answer to a nearly orthogonal direction. The ridge is relative to the mean variance and the covariance is
    solved, so small ridges agree with each other (issue #250)."""
    torch.manual_seed(0)
    hidden, n = 64, 16
    shift = torch.randn(hidden)
    harmful, harmless = torch.randn(n, hidden) + shift, torch.randn(n, hidden)
    read = {ridge: estimators.whitened_direction(harmful, harmless, ridge=ridge,
                                                 covariance_from="the test put them in order")
            for ridge in (1e-6, 1e-4, 1e-2)}
    directions = [direction for direction, _ in read.values()]
    for other in directions[1:]:
        assert float(directions[0] @ other) > 0.99
    record = read[1e-6][1]
    assert 0.0 < record["mean_share_outside_the_samples_span"] < 1.0
    # The same samples scaled by a constant read the same direction: the ridge follows the scale.
    scaled, _ = estimators.whitened_direction(harmful * 100, harmless * 100, ridge=1e-6,
                                              covariance_from="the test put them in order")
    assert float(scaled @ directions[0]) > 0.999


def test_a_zero_ridge_on_a_singular_covariance_reads_the_pseudo_inverse():
    """A ridge of zero leaves a singular covariance with no inverse, so the run reads the pseudo-inverse instead of
    failing on the solve (issue #250, PR #317 review round 1)."""
    x = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 1.0, 0.0]])
    direction, record = estimators.whitened_direction(x, torch.zeros_like(x), ridge=0.0,
                                                      covariance_from="the test put them in order")
    assert direction is not None and torch.isfinite(direction).all()
    assert "pseudo-inverse" in record["inverted_as"]


def test_a_whitened_run_under_the_earlier_rule_is_not_pooled_with_one_under_the_relative_ridge():
    """The same ridge reads another direction under the relative-ridge rule, so a whitened run that names no rule is
    not the same intervention as one that names it (issue #250, PR #317 review round 2)."""
    own = {"model": "m", "seed": 0, "estimator": "whitened_dom", "covariance_ridge": 1e-6,
           "whitening_rule": estimators.WHITENING_RULE}
    legacy = {k: v for k, v in own.items() if k != "whitening_rule"}
    assert "whitening_rule" in _pool_differs(own, legacy)
    assert "whitening_rule" not in _pool_differs(own, dict(own))
    manifest = {"model": "m", "events": [{"event": "extract", "details": {
        "estimator": "whitened_dom", "whitening_rule": estimators.WHITENING_RULE}}]}
    assert seed_conditions(manifest, {})["whitening_rule"] == estimators.WHITENING_RULE
    # The other methods name no rule, so they pool as before.
    dom = {"model": "m", "seed": 0, "estimator": "dom"}
    assert "whitening_rule" not in _pool_differs(dom, dict(dom, seed=1))


def test_reproduce_stops_on_a_whitened_extraction_under_the_earlier_rule():
    """Restoring the ridge of a whitened run made before the relative ridge reads another direction, so the
    reproduce step is stopped rather than named a reproduction (issue #250, PR #317 review round 3)."""
    from ablator import reproduce
    legacy = {"events": [{"event": "extract", "details": {"estimator": "whitened_dom", "covariance_ridge": 1e-6}}]}
    assert "pseudo-inverse" in reproduce.rule_this_code_cannot_read(legacy, "extract")
    current = {"events": [{"event": "extract", "details": {"estimator": "whitened_dom", "covariance_ridge": 1e-6,
                                                           "whitening_rule": estimators.WHITENING_RULE}}]}
    assert reproduce.rule_this_code_cannot_read(current, "extract") is None
    dom = {"events": [{"event": "extract", "details": {"estimator": "dom"}}]}
    assert reproduce.rule_this_code_cannot_read(dom, "extract") is None
    assert reproduce.rule_this_code_cannot_read(legacy, "edit") is None


def test_a_tiny_ridge_reads_the_limit_and_a_negative_one_is_refused():
    """A ridge far below the floating-point resolution of the covariance reads the direction the small-ridge limit
    tends to instead of rounding noise, and a negative ridge is refused at the estimator and at the parser
    (issue #250, PR #317 review round 5)."""
    import pytest
    from ablator.cli import nonnegative_ridge
    torch.manual_seed(0)
    harmful, harmless = torch.randn(4, 8) + torch.randn(8), torch.randn(4, 8)
    small, _ = estimators.whitened_direction(harmful, harmless, ridge=1e-6, covariance_from="the test")
    tiny, _ = estimators.whitened_direction(harmful, harmless, ridge=1e-20, covariance_from="the test")
    assert float(small @ tiny) > 0.999
    with pytest.raises(ValueError):
        estimators.whitened_direction(harmful, harmless, ridge=-1e-6, covariance_from="the test")
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        nonnegative_ridge("-1e-6")
    assert nonnegative_ridge("0") == 0.0


def test_a_tiny_ridge_neither_amplifies_rounding_nor_overflows():
    """A mean inside the samples' span reads its own direction at a tiny ridge, because the projection's rounding
    is not amplified, and a ridge that would overflow the norm still reads a unit direction (issue #250, PR #317
    review round 6)."""
    harmful = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [4.0, 8.0, 12.0]])
    direction, _ = estimators.whitened_direction(harmful, torch.zeros_like(harmful), ridge=1e-20,
                                                 covariance_from="the test")
    expected = torch.tensor([1.0, 2.0, 3.0]) / torch.tensor([1.0, 2.0, 3.0]).norm()
    assert abs(float(direction @ expected)) > 0.999
    torch.manual_seed(0)
    harmful, harmless = torch.randn(4, 8) + torch.randn(8), torch.randn(4, 8)
    small, _ = estimators.whitened_direction(harmful, harmless, ridge=1e-6, covariance_from="the test")
    huge, record = estimators.whitened_direction(harmful, harmless, ridge=1e-160, covariance_from="the test")
    assert record["settled"] and torch.isfinite(huge).all()
    assert abs(float(huge.norm()) - 1.0) < 1e-5 and float(small @ huge) > 0.999


def test_a_small_genuine_component_outside_the_span_is_kept_and_an_in_span_mean_does_not_underflow():
    """A real component of the mean outside the span dominates at a small ridge and is not read as rounding, and a
    mean inside the span reads its direction at a ridge whose scaling would underflow (issue #250, PR #317
    review round 7)."""
    harmful = torch.tensor([[1.0, 1e-8, 0.0], [2.0, 1e-8, 0.0], [4.0, 1e-8, 0.0]], dtype=torch.float64)
    direction, _ = estimators.whitened_direction(harmful, torch.zeros_like(harmful), ridge=1e-12,
                                                 covariance_from="the test")
    assert abs(float(direction[1])) > 0.9
    axis = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    direction, record = estimators.whitened_direction(axis, torch.zeros_like(axis), ridge=1e-200,
                                                      covariance_from="the test")
    assert record["settled"] and abs(float(direction[0])) > 0.999


def test_basis_with_method_deflates_row0_and_subspace_similarity_is_sign_invariant():
    """Issue #1510: basis_with_method deflates row 0 before SVD so large collinear variance does not
    corrupt row 1 or drop the true 2nd orthogonal mode, and subspace_similarity ignores SVD sign flips."""
    gen = torch.Generator().manual_seed(19)
    q, _ = torch.linalg.qr(torch.randn((24, 3), generator=gen, dtype=torch.float64))
    u1, u2 = q[:, 0], q[:, 1]
    n = 96
    z1 = torch.randn((n, 1), generator=gen, dtype=torch.float64)
    z2 = torch.randn((n, 1), generator=gen, dtype=torch.float64)
    noise = torch.randn((n, 24), generator=gen, dtype=torch.float64) * 1e-4

    harmful = 5.0 * u1 + 100.0 * z1 * u1 + 2.0 * z2 * u2 + noise
    harmless = torch.zeros((n, 24), dtype=torch.float64)
    basis, note = estimators.basis_with_method(harmful, harmless, u1.to(torch.float32), rank=2)
    assert basis.shape == (2, 24)
    assert torch.allclose(basis @ basis.T, torch.eye(2), atol=1e-5)
    assert abs(float((basis[1].double() @ u2).item())) > 0.999
    assert "re-orthonormalized against row 0" in note

    # Purely collinear variation along row 0 drops rank-deficient noise directions cleanly.
    basis_1d, _ = estimators.basis_with_method(5.0 * u1 + 100.0 * z1 * u1, harmless, u1, rank=3)
    assert basis_1d.shape == (1, 24)

    # Sign-flipped and permuted orthonormal bases must still have cosine similarity 1.0.
    a = torch.eye(3, 6)[:3]
    b_flipped = torch.stack([-a[1], -a[0], -a[2]])
    sim = subspace_similarity(a, b_flipped)
    assert sim["mean_best_match_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert all(c == pytest.approx(1.0, abs=1e-6) for c in sim["principal_angle_cosines"])

    sim_orth = subspace_similarity(torch.eye(2, 6)[:2], torch.eye(6)[2:4])
    assert sim_orth["mean_best_match_cosine"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("estimator", ["dom", "median_of_means", "whitened_dom"])
@pytest.mark.parametrize("expected_rank", [1, 2])
def test_extract_records_effective_rank_when_basis_is_truncated(tmp_path, monkeypatch, estimator, expected_rank):
    """Issue #1510 (Codex P2): when rank-deficient centered differences truncate a requested --rank 4 basis
    to 1 or 2 rows, stored tensor shape, geometry.json, manifest extract event, and step event log all agree
    on the effective stored rank."""
    import json

    from safetensors.torch import load_file

    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.extract.controls import stored_shape

    n, hidden = 10, 8
    idx = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    eye = torch.eye(hidden, dtype=torch.float32)
    harmless = torch.zeros((n, hidden), dtype=torch.float32) + 0.5 * eye[7]
    harmful = harmless + (5.0 + idx) * eye[0]
    if expected_rank == 2:
        signs = torch.where((torch.arange(n) % 2) == 0, 1.0, -1.0).unsqueeze(1)
        harmful = harmful + 2.0 * signs * eye[1]

    run_dir = _extract_env(tmp_path, monkeypatch, _row_states([harmful] * 3, [harmless] * 3), layers=2)
    code = cli.main([
        "extract",
        "--run-dir", str(run_dir),
        "--model", "test/fixture-base",
        "--estimator", estimator,
        "--rank", "4",
        "--n-contrast", str(n),
        "--no-probe-budget",
        "--device", "cpu",
    ])
    assert code == 0

    stored = load_file(run_dir / "direction" / "direction.safetensors")["direction"]
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    extract_event = [e for e in manifest_mod.load(run_dir)["events"] if e.get("event") == "extract"][-1]["details"]
    log_records = [
        json.loads(line)
        for line in (run_dir / "logs" / "extract.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stability_ev = [r for r in log_records if r.get("event") == "stability"][-1]
    done_ev = [r for r in log_records if r.get("event") == "done"][-1]

    assert geometry["rank_requested"] == "4"
    assert geometry["rank"] == expected_rank
    assert extract_event["rank_requested"] == "4"
    assert extract_event["rank_used"] == expected_rank
    assert stability_ev["rank_used"] == expected_rank
    assert done_ev["rank_used"] == expected_rank
    assert len(geometry["component_energy"]) == expected_rank

    if expected_rank == 1:
        assert stored.shape == (hidden,)
        assert geometry["basis_source"] == "dom"
        assert geometry["basis_row_0"] is None
        assert cli._stored_direction_kind(run_dir, stored) == "single_row"
        assert stored_shape(stored, num_layers=2, rank=geometry["rank"]) == "rank1"
    else:
        assert stored.shape == (2, hidden)
        assert torch.allclose(stored @ stored.T, torch.eye(2), atol=1e-5)
        assert geometry["basis_source"] == "svd"
        assert cli._stored_direction_kind(run_dir, stored) == "basis"
        assert stored_shape(stored, num_layers=2, rank=geometry["rank"]) == "subspace"


def test_extract_rank_auto_updates_rank_diagnostic_when_basis_is_truncated(tmp_path, monkeypatch):
    """Issue #1510 (Codex P2): under --rank auto, if basis construction returns fewer rows than
    min(r90, rank_cap), rank_auto / rank_diagnostic update rank_used and divergence to match the stored basis."""
    import json

    from safetensors.torch import load_file

    from ablator import cli
    from ablator import manifest as manifest_mod

    n, hidden = 10, 8
    idx = torch.arange(n, dtype=torch.float32)
    eye = torch.eye(hidden, dtype=torch.float32)
    # Shared variation along e_1 and e_2 makes difference_spectrum (harmful - mean(harmless)) see r90 >= 2,
    # while paired differences (harmful - harmless) vary solely along e_0 so basis_with_method truncates to 1 row.
    v1 = torch.cos(idx * 0.7).unsqueeze(1)
    v2 = torch.sin(idx * 1.1).unsqueeze(1)
    harmless = 0.5 * eye[7] + 3.0 * v1 * eye[1] + 3.0 * v2 * eye[2]
    harmful = harmless + (5.0 + idx.unsqueeze(1)) * eye[0]

    run_dir = _extract_env(tmp_path, monkeypatch, _row_states([harmful] * 3, [harmless] * 3), layers=2)
    code = cli.main([
        "extract",
        "--run-dir", str(run_dir),
        "--model", "test/fixture-base",
        "--estimator", "median_of_means",
        "--rank", "auto",
        "--rank-cap", "8",
        "--n-contrast", str(n),
        "--no-probe-budget",
        "--device", "cpu",
    ])
    assert code == 0

    stored = load_file(run_dir / "direction" / "direction.safetensors")["direction"]
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    extract_event = [e for e in manifest_mod.load(run_dir)["events"] if e.get("event") == "extract"][-1]["details"]

    assert stored.shape == (hidden,)
    assert geometry["rank_requested"] == "auto"
    assert geometry["rank"] == 1
    assert geometry["rank_auto"]["rank_energy_90"] >= 2
    assert geometry["rank_auto"]["rank_used"] == 1
    assert geometry["rank_auto"]["divergence"] is True
    assert extract_event["rank_requested"] == "auto"
    assert extract_event["rank_used"] == 1
    assert extract_event["rank_diagnostic"]["rank_used"] == 1
    assert extract_event["rank_diagnostic"]["divergence"] is True

