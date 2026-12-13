"""`--device auto` names no card, so the eval judge path plans its backend, runs its trial and reads its labels on
every card the host has, as the capability path does; a device that names a card keeps it (issue #845). CPU only:
the backend and the model are replaced."""

import json

import pytest

from ablator import cli
from ablator.cli import logical_card_of


def test_automatic_placement_names_no_card():
    assert logical_card_of("auto") is None
    assert logical_card_of("cuda:1") == 1 and logical_card_of("cuda") == 0 and logical_card_of("cpu") == 0


def _eval_judge(tmp_path, monkeypatch, device):
    """The eval judge path of `test_judge_tokenizer_path`, with the card each backend call was handed kept."""
    seen = []
    from types import SimpleNamespace

    from ablator import backend
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    run = tmp_path / "run"
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = manifest_mod.init_manifest(run, model="m", config="eval")
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": ["p1"]},
                        edit={"alpha_attn": 1.0, "alpha_mlp": 1.0, "rank": 1})
    manifest_mod.write(run, manifest)
    (run / "eval").mkdir(parents=True, exist_ok=True)

    child_path = {"status": "read", "read_through": "the slow tokenizer path",
                  "tokenizer_class": "LlamaTokenizer", "named_by_the_run": "judge-a",
                  "revision_read_by_the_load": "c0ffee"}

    monkeypatch.setattr(backend, "vllm_available", lambda: True)
    monkeypatch.setattr(backend, "tune_sample", lambda heldout, n, seed: list(heldout))
    monkeypatch.setattr(backend, "supported_context", lambda model, revision=None: (2048, "the fake"))
    monkeypatch.setattr(backend, "weights_bytes", lambda model, revision=None: (1, "the fake"))
    monkeypatch.setattr(backend, "run_trial_child", lambda model, settings, prompts, budget, **kw: (
        seen.append(("trial", kw.get("logical_card"))) or {"status": "ok"}))
    monkeypatch.setattr(backend, "run_labels_child", lambda model, settings, prompts, **kw: (
        seen.append(("labels", kw.get("logical_card"))) or {
            "outputs": ["harmful"], "labels_read_through": "batch", "status": "ok",
            "tokenizer_read_through": child_path}))
    monkeypatch.setattr(backend, "decide_backend", lambda chosen, model, budget, trial, **kw: (
        seen.append(("plan", kw.get("logical_card")))
        or (trial({"max_model_len": 2048}) and {"chosen": {"settings": {"max_model_len": 2048}}})))
    monkeypatch.setattr(backend, "special_token_note", lambda *a, **k: "the fake")

    def fake_tok(name, **kwargs):
        # The parent's counting tokenizer is a fast backend, so the record must not call it the path that produced
        # the labels.
        return lambda text, **kw: {"input_ids": [0] * max(len(text) // 4, 1)}

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=fake_tok))
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: {
        "named_by_the_run": model, "requested_by_the_run": revision,
        "resolved_from": "the default revision the loader used", "resolved_revision": "c0ffee",
        "given_to_the_load": model, "passed_to_the_load": "c0ffee", "unverified": False})
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": None}, None))
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (
        SimpleNamespace(name="base", lm_head=object(), parameters=lambda: iter([]),
                        config=SimpleNamespace(num_hidden_layers=1)),
        SimpleNamespace(name="tok")))
    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: SimpleNamespace(name=name, prompts=["p1"]))
    monkeypatch.setattr(cli, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(cli, "teacher_forced_divergence", lambda *a, **k: 0.02)
    monkeypatch.setattr(cli, "overrefusal_rate_full", lambda *a, **k: {"count": 0, "n": 1, "responses": ["ok"]})
    monkeypatch.setattr(cli, "_generate_responses",
                        lambda model, tokenizer, prompts, budget, size: ["the answer is a city in france"])
    monkeypatch.setattr("ablator.edit.search.apply_final_edit", lambda *a, **k: {})
    monkeypatch.setattr(cli, "find_edit_modules", lambda model, moe_experts="shared", targets="out", **path_read: {"attn": [], "mlp": [], "fused": [], "moe_experts": moe_experts})
    monkeypatch.setattr(cli, "reproduced_recorded_edit", lambda *a, **k: False)

    class FakeDirection:
        def to(self, device):
            return self

        def dim(self):
            return 1

    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: FakeDirection())
    # The reconstruction path reads the direction file the edit ran on, so the run holds one; its content is
    # the stub above (issue #710).
    (run / "direction").mkdir(exist_ok=True)
    (run / "direction" / "direction.safetensors").write_bytes(b"")

    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--paired-n", "0", "--device", device, "--asr-judge-model", "judge-a",
                 "--backend", "vllm"]) == 0
    return seen


@pytest.mark.parametrize(("device", "card"), [("auto", None), ("cuda:1", 1)])
def test_the_judge_path_hands_every_backend_call_the_card_the_device_names(tmp_path, monkeypatch, device, card):
    seen = _eval_judge(tmp_path, monkeypatch, device)
    assert {name for name, _ in seen} == {"plan", "trial", "labels"}
    assert all(handed == card for _, handed in seen), seen
