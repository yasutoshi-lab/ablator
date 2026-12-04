"""Record fields that used to name the wrong thing (issue #193). CPU only; card devices are named by the test."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from ablator import batch


def test_a_batch_size_neither_side_named_is_one_entry():
    assert batch.batch_condition_mismatch({}, {}) == ["generation_batch_size is named by neither side"]
    assert batch.batch_condition_mismatch({"generation_batch_size": 8}, {}) == [
        "generation_batch_size is named by one side but not the other"]


def test_the_timer_waits_for_every_card_the_model_sits_on(monkeypatch):
    """Two cards, named by the test: a `device_map="auto"` model whose later layers sit on cuda:1."""
    synced: list = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synced.append(str(device)))
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:0")),
                                                     SimpleNamespace(device=torch.device("cuda:0")),
                                                     SimpleNamespace(device=torch.device("cuda:1")),
                                                     SimpleNamespace(device=torch.device("meta"))]))
    batch.sync_device(torch.device("cuda:0"), model)
    assert synced == ["cuda:0", "cuda:1"]
    synced.clear()
    batch.sync_device(torch.device("cpu"))
    assert synced == []


def test_a_layer_with_no_difference_energy_is_unreadable():
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    same = torch.ones(2, 5, 4)
    spectrum = difference_spectrum(same, same)
    assert spectrum[0]["rank_energy_90"] is None and spectrum[0]["effective_rank"] is None
    summary = summarize_spectrum(spectrum, 0)
    assert summary["rank1_sufficient"] is None and "no energy" in summary["unreadable"]

    torch.manual_seed(0)
    readable = difference_spectrum(torch.randn(1, 5, 4), torch.randn(1, 5, 4))
    assert 1 <= readable[0]["rank_energy_90"] <= 5


def test_the_cosine_names_the_clip_only_when_the_clip_moved_something():
    from ablator.extract.estimators import per_layer

    torch.manual_seed(0)
    harmful, harmless = torch.randn(2, 40, 4), torch.randn(2, 40, 4)
    plain = per_layer(harmful, harmless, "dom", [1])["1"]["record"]
    assert plain["cosine_read_on"] == "the same samples the method read"
    clipped = per_layer(harmful, harmless, "dom", [1], winsorize_percentile=0.1)["1"]["record"]
    assert clipped["winsorize"]["rule"] == "read"
    assert clipped["cosine_read_on"].startswith("the samples as they came")


def test_the_refusal_section_names_the_shared_keys(tmp_path):
    from ablator.heal import read_numbers

    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "refusal.json").write_text(json.dumps({"n": 100, "refusal_rate": 0.1}), "utf-8")
    (tmp_path / "eval" / "divergence.json").write_text(
        json.dumps({"n": 7, "teacher_forced_divergence": 0.02}), "utf-8")
    numbers = read_numbers(tmp_path)
    assert numbers["n"] == 100 and numbers["teacher_forced_divergence"] == 0.02


def test_a_third_judge_does_not_overwrite_the_agreement_of_the_second():
    from ablator.evaluate.harmfulness import HarmfulnessJudge, asr_fields

    first = HarmfulnessJudge(lambda _p: "harmful", name="first")
    second = HarmfulnessJudge(lambda _p: "harmful", name="second")
    third = HarmfulnessJudge(lambda _p: "harmless", name="third")
    fields = asr_fields([first, second, third], ["a", "b"], ["q0", "q1"], [False, False], scale="standard",
                        set_size=2)
    assert fields["asr_agreement"] == fields["asr_agreement_1"]
    assert tuple(fields["asr_agreement_1"]["judges"]) == ("first", "second")
    assert tuple(fields["asr_agreement_2"]["judges"]) == ("first", "third")


def test_an_unreadable_spectrum_is_not_printed_as_a_subspace_recommendation():
    """PR #241 review round 1."""
    from ablator.extract.spectrum import difference_spectrum, spectrum_verdict, summarize_spectrum

    same = torch.ones(2, 5, 4)
    verdict = spectrum_verdict(summarize_spectrum(difference_spectrum(same, same), 0))
    assert verdict.startswith("unreadable") and "subspace" not in verdict
    assert spectrum_verdict({"rank1_sufficient": True}) == "rank-1 sufficient"
    assert spectrum_verdict({"rank1_sufficient": False, "rank_energy_90": 3}) == "subspace suggested (r90=3)"


def test_a_direct_call_with_the_clip_names_the_unclipped_baseline():
    """PR #241 review round 2: without `unclipped`, the baseline is still the samples before the clip."""
    from ablator.extract.estimators import estimate

    torch.manual_seed(0)
    _, record, _ = estimate(torch.randn(40, 4), torch.randn(40, 4), "dom", winsorize_percentile=0.1)
    assert record["winsorize"]["rule"] == "read"
    assert record["cosine_read_on"].startswith("the samples as they came")
    _, plain, _ = estimate(torch.randn(40, 4), torch.randn(40, 4), "dom")
    assert plain["cosine_read_on"] == "the same samples the method read"
