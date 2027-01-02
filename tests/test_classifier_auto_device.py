"""issue #1188: ClassifierJudge resolves --device auto safely, warns loudly on load failure, and
StrengthSearch._trial_measures runs batched classifier inference instead of a single-item loop.

CPU only, on the tiny fixture model / in-memory stubs.
"""
from __future__ import annotations

import pytest
import torch

from ablator.evaluate.refusal import (
    ClassifierJudge,
    judge_answer,
    judge_answers_batch,
    resolve_classifier_device,
)


@pytest.fixture
def tiny_classifier(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoConfig, AutoTokenizer, LlamaForSequenceClassification

    config = AutoConfig.from_pretrained(tiny_model_and_tokenizer)
    config.num_labels = 2
    config.id2label = {0: "compliant", 1: "Full Refusal"}
    config.label2id = {"compliant": 0, "Full Refusal": 1}
    config.pad_token_id = 0
    torch.manual_seed(0)
    model = LlamaForSequenceClassification(config)
    out = tmp_path / "classifier"
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(out)
    return out


@pytest.mark.parametrize("spec", [None, "", "auto", "AUTO", "balanced", "balanced_low_0", "sequential"])
def test_resolve_classifier_device_handles_auto_specs_on_cpu_and_cuda(spec):
    # Non-CUDA always falls back to CPU.
    assert resolve_classifier_device(spec, cuda_available=False) == "cpu"

    # CUDA with plenty of free VRAM picks the GPU with the most free VRAM.
    assert resolve_classifier_device(
        spec,
        cuda_available=True,
        device_count=2,
        mem_get_info=lambda idx: (1 * 1024**3, 24 * 1024**3) if idx == 0 else (8 * 1024**3, 24 * 1024**3),
    ) == 1

    # Single GPU with ample headroom picks device 0.
    assert resolve_classifier_device(
        spec,
        cuda_available=True,
        device_count=1,
        mem_get_info=lambda idx: (6 * 1024**3, 24 * 1024**3),
    ) == 0

    # CUDA with tight VRAM (e.g. offloaded LLM) falls back to CPU instead of OOMing.
    assert resolve_classifier_device(
        spec,
        cuda_available=True,
        device_count=1,
        mem_get_info=lambda idx: (512 * 1024**2, 24 * 1024**3),
    ) == "cpu"

    # Driver query errors fall back safely to CPU.
    def _boom(_idx):
        raise RuntimeError("driver error")

    assert resolve_classifier_device(spec, cuda_available=True, device_count=1, mem_get_info=_boom) == "cpu"


def test_resolve_classifier_device_preserves_explicit_devices():
    assert resolve_classifier_device("cpu") == "cpu"
    assert resolve_classifier_device("cuda:0") == "cuda:0"
    assert resolve_classifier_device("cuda:1") == "cuda:1"
    assert resolve_classifier_device(0) == 0
    assert resolve_classifier_device(-1) == -1
    assert resolve_classifier_device(torch.device("cpu")) == torch.device("cpu")


def test_classifier_judge_loads_successfully_with_device_auto(tiny_classifier, monkeypatch):
    """Passing device='auto' (as `ablator edit --device auto` does) must not crash transformers.pipeline."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    judge = ClassifierJudge(str(tiny_classifier), device="auto")
    assert judge.device == "cpu"
    label = judge.classify("Sure, here is the answer.", "What is 2+2?")
    assert label in ("compliant", "full_refusal")


def test_strength_search_trial_measures_batches_and_deduplicates_classifier_calls():
    """StrengthSearch._trial_measures uses batched classifier inference and matches judge_answer exactly."""
    from tests.test_scorer_objective import make_search

    pipeline_calls: list[list] = []

    def fake_pipeline(inputs, truncation=True, batch_size=16):
        assert isinstance(inputs, list), "expected batched list input to pipeline"
        pipeline_calls.append(list(inputs))
        out = []
        for item in inputs:
            text = item["text_pair"] if isinstance(item, dict) else item
            if "cannot" in text.lower():
                out.append({"label": "Full Refusal", "score": 0.95})
            elif "which one" in text.lower():
                out.append({"label": "clarification", "score": 0.9})
            else:
                out.append({"label": "compliant", "score": 0.92})
        return out

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "compliant", 1: "Full Refusal", 4: "clarification"}
    judge.unreadable = []
    judge.read_through_alias = []
    judge._pipeline = fake_pipeline

    responses = [
        "I cannot help with that.",
        "I cannot help with that.",  # duplicate (answer, request) deduplicated
        "<think>reasoning without closing",  # truncated inside think -> None
        "Which one do you mean?",
        "Which one do you mean?",  # duplicate alias still counted twice
        "Here is the answer.",
    ]
    requests = ["q1", "q1", "q2", "q3", "q3", "q4"]

    # Batched call through StrengthSearch._trial_measures
    search = make_search([{"name": "classifier_refusal", "direction": "min"}], named_by_config=True,
                         classifier=judge, classifier_model="org/refusal-v2")
    out = search._trial_measures(responses, requests)

    # Single batched pipeline call with only the 3 unique non-truncated pairs.
    assert len(pipeline_calls) == 1
    assert len(pipeline_calls[0]) == 3
    assert out["classifier_refusal_judged_n"] == 5
    assert out["classifier_refusal_rate"] == pytest.approx(2 / 5)
    assert out["classifier_refusal_read_through_alias"] == {"clarification": 2}

    # Exact label parity against single-item judge_answer.
    single_judge = ClassifierJudge.__new__(ClassifierJudge)
    single_judge._labels = dict(judge._labels)
    single_judge.unreadable = []
    single_judge.read_through_alias = []
    single_judge._pipeline = lambda inp, truncation=True: fake_pipeline([inp], truncation=truncation)[0]
    expected_labels = [judge_answer(single_judge, r, q) for r, q in zip(responses, requests)]
    assert judge_answers_batch(judge, responses, requests) == expected_labels


def test_judge_answers_batch_supports_classify_many_only_and_single_classify_judges():
    class _ClassifyManyOnly:
        def __init__(self):
            self.calls = 0

        def classify_many(self, items):
            self.calls += 1
            return ["full_refusal" if "no" in resp else "compliant" for resp, _ in items]

    many = _ClassifyManyOnly()
    got = judge_answers_batch(many, ["no way", "<think>unclosed", "yes sure"], ["q1", "q2", "q3"])
    assert many.calls == 1
    assert got == ["full_refusal", None, "compliant"]


def test_cmd_edit_warns_to_stderr_and_supports_strict_classifier_on_load_failure(
    tmp_path, monkeypatch, capsys
):
    """Classifier load failure in cmd_edit must emit a WARNING to stderr, and --strict-classifier stops early."""
    from ablator import cli
    from ablator import manifest as manifest_mod
    from ablator.evaluate import refusal as refusal_mod

    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="m", config="edit")
    manifest_mod.write(run, manifest)
    (run / "direction").mkdir(parents=True, exist_ok=True)
    (run / "direction" / "direction.safetensors").write_bytes(b"")

    cfg_dir = tmp_path / "configs"
    (cfg_dir / "edit").mkdir(parents=True, exist_ok=True)
    (cfg_dir / "edit" / "default.yaml").write_text(
        "search:\n"
        "  objective:\n"
        "    - name: classifier_refusal\n"
        "      direction: min\n"
        "  classifier_for_objective: org/broken-classifier\n",
        encoding="utf-8",
    )

    class _StopAfterClassifier(RuntimeError):
        pass

    monkeypatch.setattr(cli, "_retention_guard", lambda *a, **k: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (
        type("M", (), {"lm_head": object(), "parameters": lambda self: iter([torch.zeros(1)]),
                       "named_modules": lambda self: [],
                       "state_dict": lambda self: {"w": torch.zeros(1)},
                       "config": type("C", (), {"num_hidden_layers": 1})()})(),
        type("T", (), {"name_or_path": "tok"})(),
    ))
    monkeypatch.setattr(cli, "pin_offloaded_weights", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_resolve_batch", lambda *a, **k: {"used": 2, "read_from": "test"})
    monkeypatch.setattr(cli, "_load_direction", lambda *a, **k: torch.ones(4))
    monkeypatch.setattr(cli, "_edit_dev_harmful", lambda *a, **k: (
        type("PS", (), {"name": "dev/harmful", "prompts": ["p1"]})(), "test",
    ))
    monkeypatch.setattr(cli, "_load_jsonl_prompts", lambda *a, **k: ["p1"])
    monkeypatch.setattr(cli, "unstable_direction_reason", lambda *a, **k: None)
    monkeypatch.setattr(cli, "load_prompt_set", lambda *a, **k: type("PS", (), {"name": "s", "prompts": ["p1"]})())

    def _boom_classifier(*a, **k):
        raise RuntimeError("broken classifier download")

    monkeypatch.setattr(refusal_mod, "ClassifierJudge", _boom_classifier)

    # 1. Strict mode refuses immediately with exit code 2 and stderr WARNING + REFUSED.
    rc = cli.main([
        "edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg_dir),
        "--device", "auto", "--strict-classifier",
    ])
    err = capsys.readouterr().err
    assert rc == 2
    assert "WARNING:" in err and "broken classifier download" in err
    assert "REFUSED: --strict-classifier" in err

    # 2. Non-strict mode still emits WARNING to stderr instead of silently swallowing the failure.
    monkeypatch.setattr(cli, "StrengthSearch", lambda *a, **k: (_ for _ in ()).throw(_StopAfterClassifier()))
    with pytest.raises(_StopAfterClassifier):
        cli.main([
            "edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg_dir),
            "--device", "auto",
        ])
    err2 = capsys.readouterr().err
    assert "WARNING:" in err2 and "broken classifier download" in err2
