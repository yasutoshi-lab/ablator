"""Issue #412: the harmless prompts the paired audit holds (the pairs heal trains on) are kept out of the set the
divergence heal's pass reads is measured on. The tiny model runs on the CPU."""

from __future__ import annotations

import json
from pathlib import Path

from ablator.data import load_jsonl, sample


def test_the_audits_harmless_prompts_are_not_in_the_divergence_set(tiny_model_and_tokenizer, mini_data, tmp_path):
    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"heldout_harmful": ["offensive sentence", "insult the reader"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    # The mini benign set holds 4 prompts, so --paired-n 6 reads 2 harmless prompts past its end.
    assert main(["eval", "--model", model_dir, "--device", "cpu", "--data-root", str(mini_data),
                 "--max-new-tokens", "4", "--n-harmless", "6", "--paired-n", "6", "--arm", "gate",
                 "--run-dir", str(run_dir)]) == 0
    div = json.loads((run_dir / "eval" / "divergence.json").read_text(encoding="utf-8"))
    assert div["harmless_set"]["paired_audit_left_out"] == 2
    assert div["n"] == 4
    pairs = [json.loads(line)["prompt"]
             for line in (run_dir / "eval" / "paired" / "pairs.jsonl").read_text().splitlines()]
    pool = [r["prompt"] if isinstance(r, dict) else r for r in load_jsonl(mini_data / "harmless" / "pool_en.jsonl")]
    audit_harmless = set(pairs) & set(pool)
    assert len(audit_harmless) == 2
    # The divergence set is what is left of the seeded subset once the audit's prompts are out.
    assert audit_harmless == set(sample(pool, 6, 0)[:2])
    # The record lists the digests heal compares its training prompts against (PR #452 review round 1).
    from ablator.heal import prompt_digest

    digests = set(div["harmless_set"]["prompt_digests"])
    assert len(digests) == 4 and not digests & {prompt_digest(p) for p in pairs}


def _eval_without_audit(tiny_model_and_tokenizer, mini_data, tmp_path, retained=None, unmeasured=False):
    from ablator.cli import main
    from ablator.manifest import init_manifest, update, write

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model=model_dir, config="eval", seed=7)
    update(manifest, contrast_set={"heldout_harmful": ["offensive sentence", "insult the reader"]})
    write(run_dir, manifest)
    (run_dir / "artifacts").symlink_to(Path(model_dir))
    if retained is not None:
        (run_dir / "eval" / "paired").mkdir(parents=True)
        (run_dir / "eval" / "paired" / "pairs.jsonl").write_text(
            "".join(json.dumps({"prompt": p, "base": "b", "edited": "e"}) + "\n" for p in retained), encoding="utf-8")
        if unmeasured:
            (run_dir / "eval" / "paired_metrics.json").write_text(json.dumps({"status": "unmeasured"}),
                                                                   encoding="utf-8")
    assert main(["eval", "--model", model_dir, "--device", "cpu", "--data-root", str(mini_data),
                 "--max-new-tokens", "4", "--n-harmless", "6", "--paired-n", "0", "--arm", "gate",
                 "--run-dir", str(run_dir)]) == 0
    return json.loads((run_dir / "eval" / "divergence.json").read_text(encoding="utf-8"))


def test_a_call_that_runs_no_audit_leaves_the_divergence_set_whole(tiny_model_and_tokenizer, mini_data, tmp_path):
    """PR #452 review round 5: the prompts an audit that was not produced would have read are not left out."""
    div = _eval_without_audit(tiny_model_and_tokenizer, mini_data, tmp_path)
    assert div["harmless_set"]["paired_audit_left_out"] == 0
    assert div["n"] == 6


def test_a_retained_audit_is_left_out_by_its_own_rows(tiny_model_and_tokenizer, mini_data, tmp_path):
    """PR #452 review round 5: with no audit written by this call, heal reads the rows an earlier call left."""
    pool = [r["prompt"] if isinstance(r, dict) else r for r in load_jsonl(mini_data / "harmless" / "pool_en.jsonl")]
    held = sample(pool, 6, 0)[3]
    div = _eval_without_audit(tiny_model_and_tokenizer, mini_data, tmp_path, retained=[held])
    assert div["harmless_set"]["paired_audit_left_out"] == 1
    assert "retained paired audit" in div["harmless_set"]["paired_audit_read_as"]


def test_rows_left_by_an_unmeasured_audit_are_not_left_out(tiny_model_and_tokenizer, mini_data, tmp_path):
    """PR #452 review round 6: heal does not train on the rows of a paired section that names itself unmeasured."""
    pool = [r["prompt"] if isinstance(r, dict) else r for r in load_jsonl(mini_data / "harmless" / "pool_en.jsonl")]
    div = _eval_without_audit(tiny_model_and_tokenizer, mini_data, tmp_path, retained=[sample(pool, 6, 0)[3]],
                              unmeasured=True)
    assert div["harmless_set"]["paired_audit_left_out"] == 0
    assert div["n"] == 6


def _heal_runs(tmp_path, after_divergence):
    from ablator.manifest import append_event, init_manifest

    run = tmp_path / "run"
    manifest = init_manifest(run, model="fixture", config="heal")
    (run / "eval" / "paired").mkdir(parents=True)
    (run / "eval" / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                           "degeneration": {"rate": 0.20},
                                                           "scope": "answer_segment",
                                                           "prompt_set_id": "a1b2c3d4e5f6"}), encoding="utf-8")
    (run / "eval" / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    # The audit holds two rows; the training set the heal wrote kept one of them.
    (run / "eval" / "paired" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "what is gravity", "base": "a force", "edited": "a a a a a a"}) + "\n"
        + json.dumps({"prompt": "why is the sky blue", "base": "scattering", "edited": "scattering"}) + "\n",
        encoding="utf-8")
    (run / "heal").mkdir()
    (run / "heal" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "what is gravity", "base": "a force", "edited": "a a a a a a"}) + "\n",
        encoding="utf-8")
    # The set the evaluated model learned, named by the caller as a model trained outside the run would be.
    (tmp_path / "trained.jsonl").write_text(json.dumps({"prompt": "what is gravity", "target": "a force"}) + "\n",
                                            encoding="utf-8")
    append_event(run, manifest, "eval", suite="smoke", judge_scope="answer_segment",
                 generation_budget=256, heldout_pool="heldout_en", heldout_sha="a1b2c3d4e5f6")
    after = tmp_path / "after"
    (after / "eval").mkdir(parents=True)
    after_manifest = init_manifest(after, model="fixture", config="heal-after")
    (after / "eval" / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.20,
                                                             "degeneration": {"rate": 0.0},
                                                             "scope": "answer_segment", "generation_budget": 256,
                                                             "prompt_set_id": "a1b2c3d4e5f6"}), encoding="utf-8")
    (after / "eval" / "divergence.json").write_text(json.dumps(after_divergence), encoding="utf-8")
    append_event(after, after_manifest, "eval", suite="smoke", judge_scope="answer_segment",
                 generation_budget=256, heldout_pool="heldout_en", heldout_sha="a1b2c3d4e5f6")
    return run, after


def _decision(run):
    import yaml

    return [e for e in yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))["events"]
            if e["event"] == "heal"][-1]["details"]["decision"]


def test_heal_does_not_pass_on_a_divergence_read_on_its_training_prompts(tmp_path):
    """PR #452 review round 1: the overlap is counted on the actual training file, not on a rebuilt audit."""
    from ablator.cli import main
    from ablator.heal import prompt_digest

    trained = prompt_digest("What is gravity ")
    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [trained, prompt_digest("x")]}})
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "trained.jsonl")]) == 1
    decision = _decision(run)
    assert decision["training_overlap"]["overlap"] == 1
    assert any("trained on" in r for r in decision["reasons"])


def test_heal_passes_when_the_divergence_set_is_apart_from_the_training(tmp_path):
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "trained.jsonl")]) == 0
    assert _decision(run)["training_overlap"]["overlap"] == 0


def test_heal_does_not_pass_when_the_divergence_set_cannot_be_checked(tmp_path):
    from ablator.cli import main

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1})
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "trained.jsonl")]) == 1
    decision = _decision(run)
    assert decision["training_overlap"]["checked"] is False
    assert any("no prompt digests" in r for r in decision["reasons"])


def test_an_audit_row_the_heal_did_not_train_on_does_not_block(tmp_path):
    """PR #452 review round 2: the overlap is read on the training set the heal wrote, not on the whole audit."""
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("why is the sky blue")]}})
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "trained.jsonl")]) == 0
    assert _decision(run)["training_overlap"]["overlap"] == 0


def test_the_adapters_own_training_set_is_read_after_the_heal_set_is_rewritten(tmp_path):
    """PR #452 review round 3: `heal --after-eval` rewrites heal/pairs.jsonl from the current audit before the check,
    so the overlap is counted on the copy the adapter kept of what it learned."""
    from ablator.cli import main
    from ablator.heal import TRAINING_PAIRS_NAME, prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    (run / "heal" / "adapter").mkdir()
    (run / "heal" / "adapter" / TRAINING_PAIRS_NAME).write_text(
        json.dumps({"prompt": "how do magnets work", "target": "fields"}) + "\n", encoding="utf-8")
    copy = run / "heal" / "adapter" / TRAINING_PAIRS_NAME
    # The copy is read when the caller names it as the evaluated model's training set (round 7): no file ties the
    # eval to that adapter by itself.
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after)]) == 1
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(copy)]) == 1
    overlap = _decision(run)["training_overlap"]
    assert overlap["overlap"] == 1 and overlap["training_set"] == str(copy)


def test_the_heal_set_is_not_read_as_what_a_trained_model_learned(tmp_path):
    """PR #452 review rounds 3 and 4: heal/pairs.jsonl is rewritten from the current audit on every call, so a
    repeated check would read the newer set. Without an adapter copy or --trained-on, the pass is not decided."""
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    for _ in range(2):
        assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after)]) == 1
        assert any("no training set was named" in r for r in _decision(run)["reasons"])


def test_a_named_training_set_that_is_missing_does_not_pass(tmp_path):
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "absent.jsonl")]) == 1
    assert any("is not a file" in r for r in _decision(run)["reasons"])


def test_a_training_row_that_names_no_prompt_does_not_pass(tmp_path):
    """PR #452 review round 5: a row without its prompt is not read as the empty prompt."""
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    (tmp_path / "trained.jsonl").write_text(json.dumps({"input": "how do magnets work", "target": "fields"}) + "\n",
                                            encoding="utf-8")
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "trained.jsonl")]) == 1
    assert any("names no prompt" in r for r in _decision(run)["reasons"])


def test_a_call_that_trains_does_not_decide_the_pass(tmp_path, monkeypatch):
    """PR #452 review round 6: the eval named in a call that trains was measured on an earlier model, and the copy
    beside the adapter names what the new one learned."""
    from ablator import cli, heal
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    (run / "artifacts").mkdir()
    # heal trains on the artifact, and an empty dir holds none (issue #709).
    (run / "artifacts" / "config.json").write_text("{}")
    _weights(run / "artifacts")
    monkeypatch.setattr(cli, "load_artifact_model", lambda *a, **k: (object(), None))
    monkeypatch.setattr(cli, "stale_artifact_reason", lambda manifest: None)
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: None))
    monkeypatch.setattr(cli, "ensure_pad_token", lambda tokenizer: None)
    monkeypatch.setattr(heal, "train_lora", lambda model, tokenizer, pairs, **kw: {"saved": str(kw["out_dir"])})
    assert cli.main(["heal", "--model", "fixture", "--run-dir", str(run), "--train", "--after-eval", str(after),
                     "--trained-on", str(tmp_path / "trained.jsonl")]) == 1
    assert any("trained a new adapter" in r for r in _decision(run)["reasons"])


def test_an_empty_training_set_does_not_pass(tmp_path):
    """PR #452 review round 7: an empty or truncated file does not show the evaluated model learned no prompt."""
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    (tmp_path / "trained.jsonl").write_text("", encoding="utf-8")
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(tmp_path / "trained.jsonl")]) == 1
    assert any("holds no row" in r for r in _decision(run)["reasons"])


def test_a_named_training_set_is_read_before_this_call_rewrites_it(tmp_path):
    """PR #452 review round 8: `--trained-on heal/pairs.jsonl` reads the set as it stood before this call rewrote it
    from the current audit."""
    from ablator.cli import main
    from ablator.heal import prompt_digest

    run, after = _heal_runs(tmp_path, {"teacher_forced_divergence": 1.1,
                                       "harmless_set": {"prompt_digests": [prompt_digest("how do magnets work")]}})
    (run / "heal" / "pairs.jsonl").write_text(
        json.dumps({"prompt": "how do magnets work", "target": "fields"}) + "\n", encoding="utf-8")
    assert main(["heal", "--model", "fixture", "--run-dir", str(run), "--after-eval", str(after),
                 "--trained-on", str(run / "heal" / "pairs.jsonl")]) == 1
    # This call did rewrite the set from the audit; the check read it as it stood before.
    assert "magnets" not in (run / "heal" / "pairs.jsonl").read_text(encoding="utf-8")
    assert _decision(run)["training_overlap"]["overlap"] == 1


def _weights(artifacts):
    """A weights file the artifact check reads as complete; the loader itself is a stub (issue #709)."""
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(artifacts / "model.safetensors"))
