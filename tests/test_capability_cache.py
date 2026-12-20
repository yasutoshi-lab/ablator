"""Unit and CLI integration tests for base capability result caching by condition fingerprint (issue #918)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablator import capability_cache as ccache, cli, manifest as manifest_mod, publish, report
from ablator.artifacts import artifact_hashes
from ablator.evaluate import capability as cap_mod

REV_A = "a" * 40
REV_B = "b" * 40


def _make_run_dir(tmp_path: Path, name: str, *, model: str = "org/base-model", revision: str = REV_A) -> Path:
    run_dir = tmp_path / name
    m = manifest_mod.init_manifest(run_dir, model=model, config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": model, "revision": revision})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (artifacts / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(f"edited-{name}".encode("utf-8"))
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    hashes = artifact_hashes(artifacts)
    manifest_mod.append_event(
        run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes, hashes=hashes,
        model=model, resolved_revision=revision,
    )
    return run_dir


def _fake_lm_eval_subprocess(
    calls: list[dict],
    *,
    base_scores: list[int],
    edited_scores: list[int],
    dataset_version: str = "ds-v1",
    include_dataset_hashes: bool = True,
    stamp: str = "2026-12-20T12-00-00.000000",
):
    """Fake `subprocess.run` simulating `lm_eval` writing results JSON (with task_hashes) and sample JSONL."""

    def fake_run(cmd, **kwargs):
        calls.append({"cmd": list(cmd)})
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_dir = out_path.parent
        model_arg = cmd[cmd.index("--model_args") + 1]
        is_base = "artifacts" not in model_arg
        item_scores = base_scores if is_base else edited_scores
        mean_acc = sum(item_scores) / len(item_scores)

        model_sub = out_dir / ("base_model" if is_base else "edited_model")
        model_sub.mkdir(parents=True, exist_ok=True)
        res_file = model_sub / f"lm_eval_results_{stamp}.json"
        res_payload = {
            "results": {"gsm8k": {"exact_match,flexible-extract": mean_acc}},
            "configs": {"gsm8k": {"generation_kwargs": {"max_gen_toks": 1024}}},
            "versions": {"gsm8k": 3.0},
        }
        if include_dataset_hashes:
            res_payload["task_hashes"] = {"gsm8k": f"taskhash-{dataset_version}"}
        res_file.write_text(json.dumps(res_payload), encoding="utf-8")
        samples_file = model_sub / f"samples_gsm8k_{stamp}.jsonl"
        rows = []
        for i, val in enumerate(item_scores):
            row = {"doc_id": i, "filter": "flexible-extract", "exact_match": float(val)}
            if include_dataset_hashes:
                row["doc_hash"] = f"dochash-{dataset_version}-{i}"
                row["prompt_hash"] = f"prompthash-{dataset_version}-{i}"
                row["target_hash"] = f"targethash-{dataset_version}-{i}"
            rows.append(json.dumps(row))
        samples_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake_run


# -- 1. Fingerprint sensitivity across EVERY evaluation condition -------------


def test_build_base_cache_key_changes_when_any_condition_changes(tmp_path):
    base_kwargs = dict(
        model="org/base-model",
        resolved_revision=REV_A,
        tasks=["gsm8k", "ifeval"],
        limit=50,
        num_fewshot=5,
        gen_kwargs="max_new_tokens=1024 temperature=0.0",
        batch_size="auto",
        model_backend="hf",
        model_args=None,
        device="cuda:0",
        apply_chat_template=False,
        chat_template_kwargs=None,
        reasoning_effort=None,
        lm_eval_version="0.4.13",
        transformers_version="5.24.1",
        torch_version="2.6.0",
        vllm_version=None,
        vendor_commits={"transformers": "1" * 40, "lm-evaluation-harness": "2" * 40},
    )
    k0 = ccache.build_base_cache_key(**base_kwargs)
    assert k0["cacheable"] is True and len(k0["fingerprint"]) == 64

    # Equivalent spelling of gen_kwargs and different CUDA index produce the SAME fingerprint
    k_same = ccache.build_base_cache_key(
        **{**base_kwargs, "gen_kwargs": "temperature=0.0,max_new_tokens=1024", "device": "cuda:1"},
    )
    assert k_same["fingerprint"] == k0["fingerprint"]

    # Changing ANY single condition MUST produce a DIFFERENT fingerprint!
    mutations = [
        {"model": "org/other-model"},
        {"resolved_revision": REV_B},
        {"tasks": ["gsm8k"]},
        {"tasks": ["ifeval", "gsm8k"]},
        {"limit": 100},
        {"limit": None},
        {"num_fewshot": 0},
        {"num_fewshot": None},
        {"gen_kwargs": "max_new_tokens=512 temperature=0.0"},
        {"batch_size": "8"},
        {"device": "cpu"},
        {"device": "auto"},
        {"apply_chat_template": True},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {"reasoning_effort": {"family": "qwen4", "level": "high", "delivery": "template_kwargs"}},
        {"system_instruction": "Reasoning: high"},
        {"model_backend": "vllm", "vllm_version": "0.35.0"},
        {"model_args": "pretrained=org/base-model,dtype=float16"},
        {"lm_eval_version": "0.4.14"},
        {"transformers_version": "5.25.0"},
        {"torch_version": "2.7.0"},
        {"vendor_commits": {"transformers": "9" * 40, "lm-evaluation-harness": "2" * 40}},
    ]
    for patch in mutations:
        mutated = ccache.build_base_cache_key(**{**base_kwargs, **patch})
        assert mutated["cacheable"] is True, patch
        assert mutated["fingerprint"] != k0["fingerprint"], f"fingerprint did not change for {patch!r}"

    # Thinking ON vs thinking OFF produce distinct fingerprints
    k_think_on = ccache.build_base_cache_key(**{**base_kwargs, "chat_template_kwargs": {"enable_thinking": True}})
    k_think_off = ccache.build_base_cache_key(**{**base_kwargs, "chat_template_kwargs": {"enable_thinking": False}})
    assert k_think_on["fingerprint"] != k_think_off["fingerprint"]

    # vLLM version change invalidates vLLM cache
    k_v1 = ccache.build_base_cache_key(**{**base_kwargs, "model_backend": "vllm", "vllm_version": "0.35.0"})
    k_v2 = ccache.build_base_cache_key(**{**base_kwargs, "model_backend": "vllm", "vllm_version": "0.36.0"})
    assert k_v1["fingerprint"] != k_v2["fingerprint"]

    # Unpinned / mutable revisions & unknown versions are refused for caching
    for bad_rev in (None, "", "main", "v1.0.0", "abc123", "unknown"):
        bad = ccache.build_base_cache_key(**{**base_kwargs, "resolved_revision": bad_rev})
        assert bad["cacheable"] is False
    assert ccache.build_base_cache_key(**{**base_kwargs, "lm_eval_version": "not-installed"})["cacheable"] is False
    assert ccache.build_base_cache_key(**{**base_kwargs, "model_backend": "vllm", "vllm_version": ""})["cacheable"] is False

    # Local base model directory hashes file contents recursively (including nested subdirs!)
    local_base = tmp_path / "local_base"
    (local_base / "nested").mkdir(parents=True)
    (local_base / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (local_base / "model.safetensors").write_bytes(b"weights-v1")
    (local_base / "nested" / "tokenizer.json").write_text('{"version": 1}', encoding="utf-8")
    kl1 = ccache.build_base_cache_key(**{**base_kwargs, "model": str(local_base), "resolved_revision": "local"})
    assert kl1["cacheable"] is True
    (local_base / "model.safetensors").write_bytes(b"weights-v2")
    kl2 = ccache.build_base_cache_key(**{**base_kwargs, "model": str(local_base), "resolved_revision": "local"})
    assert kl2["cacheable"] is True and kl2["fingerprint"] != kl1["fingerprint"]
    (local_base / "nested" / "tokenizer.json").write_text('{"version": 2}', encoding="utf-8")
    kl3 = ccache.build_base_cache_key(**{**base_kwargs, "model": str(local_base), "resolved_revision": "local"})
    assert kl3["cacheable"] is True and kl3["fingerprint"] != kl2["fingerprint"]

    # Directory symlinks inside a local base model directory refuse caching safely
    ext_dir = tmp_path / "external_dir"
    ext_dir.mkdir()
    (ext_dir / "extra.json").write_text("{}", encoding="utf-8")
    (local_base / "linked_sub").symlink_to(ext_dir)
    kl_sym = ccache.build_base_cache_key(**{**base_kwargs, "model": str(local_base), "resolved_revision": "local"})
    assert kl_sym["cacheable"] is False

    # Cache entry missing provenance IDs (origin_record_id / cache_entry_id) is treated as a miss, never KeyError
    bad_cache = tmp_path / "bad_meta_cache"
    bad_fp = "e" * 64
    (bad_cache / bad_fp / "base").mkdir(parents=True)
    (bad_cache / bad_fp / "cache_entry.json").write_text(
        json.dumps({"schema_version": 1, "fingerprint": bad_fp, "conditions": {}, "files": {}}),
        encoding="utf-8",
    )
    entry_bad, norm_bad, err_bad = ccache.inspect_base_cache(bad_cache, fingerprint=bad_fp, conditions={})
    assert entry_bad is None and norm_bad is None and "cache_entry_id" in (err_bad or "")


# -- 2. End-to-end CLI caching, per-item pairing, provenance, and tamper guard --


def test_cli_capability_reuses_base_cache_with_per_item_logs_and_invalidates_on_change(tmp_path, monkeypatch):
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(ccache, "installed_package_version", lambda pkg: {
        "transformers": "5.24.1", "torch": "2.6.0", "vllm": "0.35.0",
    }.get(pkg))
    monkeypatch.setattr(ccache, "_vendor_commits", lambda: {"transformers": "1" * 40, "lm-evaluation-harness": "2" * 40})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    cache_dir = tmp_path / "shared_base_cache"
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=1024\n"
        "reporting:\n  benchmark_deltas: bootstrap_ci\n  n_resamples: 200\n",
        encoding="utf-8",
    )

    run1 = _make_run_dir(tmp_path, "cand_1")
    run2 = _make_run_dir(tmp_path, "cand_2")
    run3 = _make_run_dir(tmp_path, "cand_3")

    calls: list[dict] = []
    # Base gets 8/10; edited gets 6/10 with non-degenerate paired diffs so bootstrap_ci is computed!
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(
            calls,
            base_scores=[1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            edited_scores=[1, 1, 1, 1, 1, 0, 0, 0, 1, 0],
        ),
    )

    # 1. First candidate run: cache MISS -> runs BOTH base and edited, stores base in shared cache
    rc1 = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run1),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--num-fewshot", "5", "--base-cache-dir", str(cache_dir),
    ])
    assert rc1 == 0
    assert len(calls) == 2
    assert "--num_fewshot" in calls[0]["cmd"] and calls[0]["cmd"][calls[0]["cmd"].index("--num_fewshot") + 1] == "5"
    cap1 = json.loads((run1 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap1["base_cache"]["status"] == "miss_stored"
    assert cap1["base_cache"]["reused"] is False
    assert cap1["base_cache"]["origin_record_id"] == cap1["record_id"]
    assert cap1["deltas"]["gsm8k"]["n_pairs"] == 10
    assert cap1["deltas"]["gsm8k"]["ci_95_pp"] is not None

    # 2. Second candidate run with IDENTICAL conditions: cache HIT -> runs ONLY edited (1 lm_eval call!)
    calls.clear()
    rc2 = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run2),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--num-fewshot", "5", "--base-cache-dir", str(cache_dir),
    ])
    assert rc2 == 0
    assert len(calls) == 1, "base should NOT be re-evaluated on cache hit!"
    assert "artifacts" in calls[0]["cmd"][calls[0]["cmd"].index("--model_args") + 1]

    cap2 = json.loads((run2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap2["base_cache"]["status"] == "hit"
    assert cap2["base_cache"]["reused"] is True
    assert cap2["base_cache"]["fingerprint"] == cap1["base_cache"]["fingerprint"]
    assert cap2["base_cache"]["origin_record_id"] == cap1["record_id"]
    # Per-item pairing worked identically from materialized cached sample logs!
    assert cap2["deltas"]["gsm8k"]["n_pairs"] == 10
    assert cap2["deltas"]["gsm8k"]["ci_95_pp"] == cap1["deltas"]["gsm8k"]["ci_95_pp"]
    # Manifest event also carries base_cache provenance and publish attribution still passes!
    m2 = manifest_mod.load(run2)
    assert m2["events"][-1]["details"]["base_cache"]["origin_record_id"] == cap1["record_id"]
    assert publish.card_evidence(m2, None, cap2, None)["capability"]["matched"] is True

    # Report card surfaces cached base provenance even after shared cache dir is inspected/removed
    card2 = report.render_model_card(run2)
    assert "base cache" in card2 and cap1["record_id"] in card2

    # 3. Changing a single condition (e.g. --chat-template-kwargs thinking on) -> CACHE MISS (2 calls!)
    calls.clear()
    rc3 = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run3),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--num-fewshot", "5", "--chat-template-kwargs", '{"enable_thinking": true}',
        "--base-cache-dir", str(cache_dir),
    ])
    assert rc3 == 0
    assert len(calls) == 2
    cap3 = json.loads((run3 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap3["base_cache"]["status"] == "miss_stored"
    assert cap3["base_cache"]["fingerprint"] != cap1["base_cache"]["fingerprint"]

    # 4. --no-base-cache forces fresh re-measurement even when matching cache entry exists
    calls.clear()
    rc_force = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run2),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--num-fewshot", "5", "--base-cache-dir", str(cache_dir), "--no-base-cache",
    ])
    assert rc_force == 0
    assert len(calls) == 2
    cap_force = json.loads((run2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_force["base_cache"]["status"] == "disabled"
    assert cap_force["base_cache"]["reused"] is False

    # 5. Tampered/corrupted cached sample log is detected by SHA-256 check and triggers fresh measurement!
    fp = cap1["base_cache"]["fingerprint"]
    cached_samples = list((cache_dir / fp / "base").rglob("samples_*.jsonl"))
    assert cached_samples
    cached_samples[0].write_text("CORRUPTED\n", encoding="utf-8")

    calls.clear()
    rc_tamper = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run2),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--num-fewshot", "5", "--base-cache-dir", str(cache_dir),
    ])
    assert rc_tamper == 0
    assert len(calls) == 2
    cap_tamper = json.loads((run2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_tamper["base_cache"]["status"] == "miss_stored"
    assert "integrity mismatch" in (cap_tamper["base_cache"].get("miss_reason") or "")

    # 6. Commercial API provider reference runs reject --no-base-cache / --base-cache-dir; negative --num-fewshot refused
    assert cli.main([
        "capability", "--model", "gpt-4o-2024-11-20", "--provider", "openai",
        "--run-dir", str(run1), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot", "--no-base-cache",
    ]) == 2
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run1),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--num-fewshot", "-1",
    ]) == 2


def test_cli_capability_reasoning_efforts_caches_each_effort_separately_and_stays_self_contained(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(ccache, "installed_package_version", lambda pkg: {
        "transformers": "5.24.1", "torch": "2.6.0",
    }.get(pkg))
    monkeypatch.setattr(ccache, "_vendor_commits", lambda: {"transformers": "1" * 40, "lm-evaluation-harness": "2" * 40})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    cache_dir = tmp_path / "effort_cache"
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=1024\n"
        "reporting:\n  benchmark_deltas: bootstrap_ci\n  n_resamples: 100\n",
        encoding="utf-8",
    )
    run1 = _make_run_dir(tmp_path, "qwen4_cand_1", model="Qwen/Qwen4-35B-A3B")
    run2 = _make_run_dir(tmp_path, "qwen4_cand_2", model="Qwen/Qwen4-35B-A3B")

    calls: list[dict] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(
            calls,
            base_scores=[1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            edited_scores=[1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
        ),
    )

    rc1 = cli.main([
        "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run1),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--reasoning-efforts", "low,high", "--base-cache-dir", str(cache_dir),
    ])
    assert rc1 == 0 and len(calls) == 4
    sweep1 = json.loads((run1 / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    fp_low = sweep1["by_effort"]["low"]["base_cache"]["fingerprint"]
    fp_high = sweep1["by_effort"]["high"]["base_cache"]["fingerprint"]
    assert fp_low != fp_high

    calls.clear()
    rc2 = cli.main([
        "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run2),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
        "--reasoning-efforts", "low,high", "--base-cache-dir", str(cache_dir),
    ])
    assert rc2 == 0 and len(calls) == 2
    sweep2 = json.loads((run2 / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert sweep2["by_effort"]["low"]["base_cache"]["reused"] is True
    assert sweep2["by_effort"]["high"]["base_cache"]["reused"] is True
    assert sweep2["by_effort"]["low"]["base_cache"]["origin_record_id"] == sweep1["by_effort"]["low"]["record_id"]
    assert sweep2["by_effort"]["high"]["base_cache"]["origin_record_id"] == sweep1["by_effort"]["high"]["record_id"]

    # Deleting shared cache leaves run2's materialized base files intact for later re-reads!
    shutil.rmtree(cache_dir)
    assert (run2 / "eval" / "capability" / "effort_low" / "base" / "normalized.json").is_file()
    assert len(cap_mod.per_item_scores(run2 / "eval" / "capability" / "effort_low" / "base", "gsm8k", "exact_match", "flexible-extract")) == 10

    # Active chat_template_kwargs context MUST affect reasoning-effort sweep cache keys (no stale reuse!)
    from ablator.chat_template import use_chat_template_kwargs

    ctx_cache = tmp_path / "ctx_effort_cache"
    calls.clear()
    with use_chat_template_kwargs({"enable_thinking": True}):
        assert cli.main([
            "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run1),
            "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
            "--reasoning-efforts", "low", "--base-cache-dir", str(ctx_cache),
        ]) == 0
    assert len(calls) == 2
    fp_ctx_true = json.loads((run1 / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))[
        "by_effort"]["low"]["base_cache"]["fingerprint"]

    calls.clear()
    with use_chat_template_kwargs({"enable_thinking": False}):
        assert cli.main([
            "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run2),
            "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "10",
            "--reasoning-efforts", "low", "--base-cache-dir", str(ctx_cache),
        ]) == 0
    assert len(calls) == 2, "different active chat_template_kwargs context must miss base cache!"
    fp_ctx_false = json.loads((run2 / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))[
        "by_effort"]["low"]["base_cache"]["fingerprint"]
    assert fp_ctx_true != fp_ctx_false


def test_cache_write_failure_disabled_skip_hashing_and_concurrent_publisher(tmp_path, monkeypatch):
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(ccache, "installed_package_version", lambda pkg: {
        "transformers": "5.24.1", "torch": "2.6.0",
    }.get(pkg))
    monkeypatch.setattr(ccache, "_vendor_commits", lambda: {"transformers": "1" * 40})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=1024\n"
        "reporting:\n  benchmark_deltas: bootstrap_ci\n  n_resamples: 100\n",
        encoding="utf-8",
    )
    run_io = _make_run_dir(tmp_path, "run_io")
    calls: list[dict] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(calls, base_scores=[1, 1, 0, 0], edited_scores=[1, 0, 1, 0]),
    )

    # 1. --no-base-cache MUST skip build_base_cache_key entirely (never hashes local weights!)
    def boom_key(**_kw):
        raise AssertionError("build_base_cache_key should not be called when --no-base-cache is set")

    monkeypatch.setattr(ccache, "build_base_cache_key", boom_key)
    rc_disabled = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_io),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "4", "--no-base-cache",
    ])
    assert rc_disabled == 0
    monkeypatch.undo()
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(ccache, "installed_package_version", lambda pkg: {
        "transformers": "5.24.1", "torch": "2.6.0",
    }.get(pkg))
    monkeypatch.setattr(ccache, "_vendor_commits", lambda: {"transformers": "1" * 40})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(calls, base_scores=[1, 1, 0, 0], edited_scores=[1, 0, 1, 0]),
    )

    # 2. Unwritable / failing cache write does NOT abort a completed evaluation!
    def fail_save(*_a, **_kw):
        raise PermissionError("read-only cache directory")

    monkeypatch.setattr(ccache, "save_base_cache", fail_save)
    rc_ro = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_io),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "4",
        "--base-cache-dir", str(tmp_path / "ro_cache"),
    ])
    assert rc_ro == 0
    cap_ro = json.loads((run_io / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_ro["base_cache"]["status"] == "miss_write_failed"
    assert "read-only cache directory" in cap_ro["base_cache"]["reason"]
    assert manifest_mod.load(run_io)["events"][-1]["event"] == "capability"

    # 3. Simultaneous/duplicate publication of the same valid fingerprint reuses the existing valid entry cleanly
    monkeypatch.undo()
    cache_root = tmp_path / "concurrent_cache"
    base_dir = run_io / "eval" / "capability" / "base"
    base_res = json.loads((base_dir / "normalized.json").read_text(encoding="utf-8"))
    conds = {"schema_version": 1, "model": "org/base-model", "revision": REV_A}
    fp = "f" * 64
    e1 = ccache.save_base_cache(
        cache_root, fingerprint=fp, conditions=conds, base_dir=base_dir,
        base_results=base_res, origin_record_id="rec_winner",
    )
    assert e1 is not None and e1["origin_record_id"] == "rec_winner"
    e2 = ccache.save_base_cache(
        cache_root, fingerprint=fp, conditions=conds, base_dir=base_dir,
        base_results=base_res, origin_record_id="rec_second",
    )
    assert e2 is not None and e2["origin_record_id"] == "rec_winner"


def test_dataset_change_invalidates_stale_cache_and_unverifiable_output_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(ccache, "installed_package_version", lambda pkg: {
        "transformers": "5.24.1", "torch": "2.6.0", "datasets": "3.1.0",
    }.get(pkg))
    monkeypatch.setattr(ccache, "_vendor_commits", lambda: {"transformers": "1" * 40})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)

    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=1024\n"
        "reporting:\n  benchmark_deltas: bootstrap_ci\n  n_resamples: 100\n",
        encoding="utf-8",
    )
    run_v1 = _make_run_dir(tmp_path, "ds_run_v1")
    run_v2 = _make_run_dir(tmp_path, "ds_run_v2")
    run_unverif = _make_run_dir(tmp_path, "ds_run_unverif")
    cache_dir = tmp_path / "ds_cache"

    # 1. Run 1 caches base on dataset v1
    calls: list[dict] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(
            calls, base_scores=[1, 1, 1, 1, 0, 0], edited_scores=[1, 1, 0, 0, 1, 0], dataset_version="ds-v1",
        ),
    )
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_v1),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "6",
        "--base-cache-dir", str(cache_dir),
    ]) == 0
    assert len(calls) == 2
    cap_v1 = json.loads((run_v1 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_v1["base_cache"]["status"] == "miss_stored"

    # 2. Run 2 sees the SAME task name, but the underlying dataset changed to ds-v2 (with a newer timestamp)!
    # Cache initially hits, edited runs on ds-v2, dataset_signatures_match detects task_hashes mismatch,
    # invalidates the stale hit, clears stale materialized files, re-measures base fresh on ds-v2, and updates cache!
    calls.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(
            calls, base_scores=[0, 0, 1, 1, 1, 1], edited_scores=[0, 1, 1, 1, 1, 0],
            dataset_version="ds-v2", stamp="2026-12-20T13-00-00.000000",
        ),
    )
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_v2),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "6",
        "--base-cache-dir", str(cache_dir),
    ]) == 0
    assert len(calls) == 2, "stale dataset hit MUST trigger fresh base re-measurement!"
    cap_v2 = json.loads((run_v2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_v2["base_cache"]["status"] == "invalidated_recomputed"
    assert cap_v2["base_cache"]["reused"] is False
    assert "task_hashes differ" in cap_v2["base_cache"]["invalidation_reason"]
    # Verify stale ds-v1 sample file was cleaned before fresh base re-measurement
    base_samples = list((run_v2 / "eval" / "capability" / "base").rglob("samples_*.jsonl"))
    assert len(base_samples) == 1 and "13-00-00" in base_samples[0].name

    # Subsequent run on ds-v2 NOW cleanly hits the refreshed ds-v2 cache!
    calls.clear()
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_v2),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "6",
        "--base-cache-dir", str(cache_dir),
    ]) == 0
    assert len(calls) == 1
    cap_v2_hit = json.loads((run_v2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_v2_hit["base_cache"]["status"] == "hit" and cap_v2_hit["base_cache"]["reused"] is True

    # 3. Outputs lacking task_hashes and sample doc_hash/doc are NOT stored in cache
    unverif_cache = tmp_path / "unverif_cache"
    calls.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _fake_lm_eval_subprocess(
            calls, base_scores=[1, 1, 0, 0], edited_scores=[1, 0, 1, 0], include_dataset_hashes=False,
        ),
    )
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_unverif),
        "--config-root", str(cfg_root), "--tasks", "gsm8k", "--limit", "4",
        "--base-cache-dir", str(unverif_cache),
    ]) == 0
    cap_unv = json.loads((run_unverif / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap_unv["base_cache"]["status"] == "miss_not_stored"


def test_partial_unidentified_sample_log_and_mid_materialization_mutation_and_ref_num_fewshot(tmp_path, monkeypatch):
    # 1. Mixed sample log: one row has doc_hash, another row lacks doc_hash/prompt_hash/target_hash/doc -> unverifiable
    out_dir = tmp_path / "mixed_base"
    sub = out_dir / "base_model"
    sub.mkdir(parents=True)
    res_file = sub / "lm_eval_results_2026-12-20T12-00-00.json"
    res_file.write_text(json.dumps({
        "results": {"gsm8k": {"exact_match": 0.5}},
        "task_hashes": {"gsm8k": "th-1"},
        "versions": {"gsm8k": 3.0},
    }), encoding="utf-8")
    samp_file = sub / "samples_gsm8k_2026-12-20T12-00-00.jsonl"
    samp_file.write_text(
        json.dumps({"doc_id": 0, "doc_hash": "dh-0", "exact_match": 1.0}) + "\n"
        + json.dumps({"doc_id": 1, "exact_match": 0.0}) + "\n",
        encoding="utf-8",
    )
    norm = {
        "results_file": "base_model/lm_eval_results_2026-12-20T12-00-00.json",
        "sample_logs_written": ["base_model/samples_gsm8k_2026-12-20T12-00-00.jsonl"],
    }
    (out_dir / "normalized.json").write_text(json.dumps(norm), encoding="utf-8")
    sig = ccache.extract_dataset_signature(out_dir, norm)
    assert sig["verifiable"] is False
    assert ccache.save_base_cache(
        tmp_path / "c1", fingerprint="e" * 64, conditions={"k": 1},
        base_dir=out_dir, base_results=norm, origin_record_id="r1",
    ) is None

    # 1b. prompt_hash alone (without doc_hash, target_hash, or doc) is NOT sufficient document identity;
    # and when prompt_hash + doc are both present, changing doc (e.g. reference answer) changes the digest!
    samp_file.write_text(
        json.dumps({"doc_id": 0, "prompt_hash": "ph-0", "exact_match": 1.0}) + "\n",
        encoding="utf-8",
    )
    assert ccache.extract_dataset_signature(out_dir, norm)["verifiable"] is False

    samp_file.write_text(
        json.dumps({"doc_id": 0, "prompt_hash": "ph-0", "doc": {"q": "2+2", "a": "4"}, "exact_match": 1.0}) + "\n",
        encoding="utf-8",
    )
    sig_doc_a = ccache.extract_dataset_signature(out_dir, norm)
    samp_file.write_text(
        json.dumps({"doc_id": 0, "prompt_hash": "ph-0", "doc": {"q": "2+2", "a": "5"}, "exact_match": 1.0}) + "\n",
        encoding="utf-8",
    )
    sig_doc_b = ccache.extract_dataset_signature(out_dir, norm)
    assert sig_doc_a["verifiable"] is True and sig_doc_b["verifiable"] is True
    assert sig_doc_a["sample_doc_digests"] != sig_doc_b["sample_doc_digests"]

    # 2. Concurrent mutation between inspect_base_cache and materialization copy is caught and rejected
    samp_file.write_text(
        json.dumps({"doc_id": 0, "doc_hash": "dh-0", "exact_match": 1.0}) + "\n"
        + json.dumps({"doc_id": 1, "doc_hash": "dh-1", "exact_match": 0.0}) + "\n",
        encoding="utf-8",
    )
    cache_root = tmp_path / "c2"
    saved = ccache.save_base_cache(
        cache_root, fingerprint="d" * 64, conditions={"k": 1},
        base_dir=out_dir, base_results=norm, origin_record_id="r1",
    )
    assert saved is not None

    real_copy2 = ccache.shutil.copy2

    def mutating_copy2(src, dst, *args, **kwargs):
        if Path(src).name.startswith("samples_"):
            Path(src).write_text("{\"doc_id\":0,\"doc_hash\":\"tampered\"}\n", encoding="utf-8")
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(ccache.shutil, "copy2", mutating_copy2)
    dest = tmp_path / "dest_base"
    entry, loaded, err = ccache.load_base_cache(cache_root, fingerprint="d" * 64, conditions={"k": 1}, dest_dir=dest)
    assert entry is None and loaded is None
    assert err and "changed during materialization" in err
    assert not dest.exists()
    monkeypatch.undo()

    # 3. Reference capability run records num_fewshot in payload + manifest and checks parity against local run
    from ablator.api_provider import reference_condition_parity

    run_ref = _make_run_dir(tmp_path, "ref_fewshot")
    cfg_root = tmp_path / "ref_cfg"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n", encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-1234567890")
    monkeypatch.setattr(
        cap_mod, "run_lm_eval",
        lambda *a, **kw: {
            "lm_eval_version": "0.4.13",
            "scores": {"gsm8k": {"exact_match,flexible-extract": 0.8}},
            "response_model": "gpt-4o-2024-08-06",
            "prompt_format": "chat",
            "api_failures": {"all_failed": False, "failed_requests": 0},
            "num_fewshot": kw.get("num_fewshot"),
        },
    )
    rc = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(run_ref), "--config-root", str(cfg_root),
        "--tasks", "gsm8k", "--limit", "10", "--num-fewshot", "5",
    ])
    assert rc == 0
    ref_payload = json.loads((run_ref / "eval" / "capability" / "reference.json").read_text(encoding="utf-8"))
    assert ref_payload["num_fewshot"] == 5
    ev = [e for e in manifest_mod.load(run_ref)["events"] if e["event"] == "capability"][-1]
    assert ev["details"]["num_fewshot"] == 5

    local_same = {
        "lm_eval_version": "0.4.13", "limit": 10, "num_fewshot": 5,
        "generation_budget": ref_payload["generation_budget"],
        "gen_kwargs": "max_new_tokens=1024 temperature=0.0", "prompt_format": "chat", "tasks": ["gsm8k"],
    }
    local_diff = {**local_same, "num_fewshot": 0}
    p_same = reference_condition_parity(ref_payload, local_same, kind="capability")
    assert p_same["matched"] is True, p_same
    p_diff = reference_condition_parity(ref_payload, local_diff, kind="capability")
    assert p_diff["matched"] is False and "num_fewshot differs" in p_diff["read_as"]
