"""Unit, worker, and CLI integration tests for per-task capability checkpointing and --resume (issue #1431)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from ablator import capability_cache as ccache, cli, manifest as manifest_mod
from ablator.artifacts import artifact_hashes
from ablator.evaluate import capability as cap_mod
from ablator.evaluate import capability_checkpoints as ckpt_mod
from ablator.evaluate import lm_eval_worker as worker_mod

REV_A = "a" * 40
REV_B = "b" * 40


def _make_run_dir(
    tmp_path: Path,
    name: str,
    *,
    model: str = "org/base-model",
    revision: str = REV_A,
    weights_bytes: bytes | None = None,
) -> Path:
    run_dir = tmp_path / name
    m = manifest_mod.init_manifest(run_dir, model=model, config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": model, "revision": revision})
    manifest_mod.write(run_dir, m)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (artifacts / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(weights_bytes or f"edited-{name}".encode("utf-8"))
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    hashes = artifact_hashes(artifacts)
    manifest_mod.append_event(
        run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes, hashes=hashes,
        model=model, resolved_revision=revision,
    )
    return run_dir


def _make_eval_config(tmp_path: Path) -> Path:
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True, exist_ok=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n"
        "  gen_kwargs: max_new_tokens=1024\n"
        "reporting:\n"
        "  benchmark_deltas: bootstrap_ci\n"
        "  n_resamples: 100\n"
        "capability:\n"
        "  suites:\n"
        "    likelihood:\n"
        "      stage: 1\n"
        "      scoring: likelihood\n"
        "      categories:\n"
        "        knowledge:\n"
        "          - mmlu\n"
        "        reasoning:\n"
        "          - gpqa_diamond_zeroshot\n"
        "    generation:\n"
        "      stage: 2\n"
        "      scoring: generation\n"
        "      categories:\n"
        "        math:\n"
        "          - gsm8k_cot\n"
        "        instruction_following:\n"
        "          - ifeval\n"
        "  gate:\n"
        "    overall_min_delta_pp: -2.0\n"
        "    category_min_delta_pp: -3.0\n"
        "    task_min_delta_pp: -5.0\n"
        "  task_categories:\n"
        "    knowledge:\n"
        "      - mmlu\n"
        "      - mmlu_pro\n"
        "    reasoning:\n"
        "      - gpqa_diamond_zeroshot\n"
        "    math:\n"
        "      - gsm8k\n"
        "      - gsm8k_cot\n"
        "    instruction_following:\n"
        "      - ifeval\n",
        encoding="utf-8",
    )
    return cfg_root


def _write_fake_lm_eval_package(pkg_root: Path) -> Path:
    """Create an importable synthetic `lm_eval` package on disk to test `lm_eval_worker` as a real subprocess."""
    lm_dir = pkg_root / "lm_eval"
    (lm_dir / "api").mkdir(parents=True, exist_ok=True)
    (lm_dir / "loggers").mkdir(parents=True, exist_ok=True)
    (lm_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (lm_dir / "models").mkdir(parents=True, exist_ok=True)

    (lm_dir / "__init__.py").write_text(
        "from .evaluator import simple_evaluate\n",
        encoding="utf-8",
    )
    (lm_dir / "models" / "__init__.py").write_text("", encoding="utf-8")
    (lm_dir / "utils.py").write_text(
        "def simple_parse_args_string(s):\n"
        "    out = {}\n"
        "    for part in str(s or '').split(','):\n"
        "        if '=' in part:\n"
        "            k, v = part.split('=', 1)\n"
        "            out[k.strip()] = v.strip()\n"
        "    return out\n",
        encoding="utf-8",
    )
    (lm_dir / "api" / "__init__.py").write_text("", encoding="utf-8")
    (lm_dir / "api" / "registry.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "\n"
        "class FakeLM:\n"
        "    rank = 0\n"
        "    def __init__(self, args_obj, add_cfg):\n"
        "        self.args_obj = dict(args_obj)\n"
        "        self.add_cfg = dict(add_cfg)\n"
        "        self.batch_sizes = {}\n"
        "        log_path = os.environ.get('FAKE_LM_LOAD_LOG')\n"
        "        if log_path:\n"
        "            with open(log_path, 'a', encoding='utf-8') as fh:\n"
        "                fh.write(json.dumps({'args': self.args_obj, 'add': self.add_cfg}) + '\\n')\n"
        "\n"
        "    @classmethod\n"
        "    def create_from_arg_obj(cls, arg_obj, additional_config=None):\n"
        "        return cls(arg_obj, additional_config or {})\n"
        "\n"
        "    @classmethod\n"
        "    def create_from_arg_string(cls, arg_str, additional_config=None):\n"
        "        return cls({'raw': arg_str}, additional_config or {})\n"
        "\n"
        "def get_model(name):\n"
        "    return FakeLM\n",
        encoding="utf-8",
    )
    (lm_dir / "tasks" / "__init__.py").write_text(
        "class TaskManager:\n"
        "    def __init__(self, include_path=None, metadata=None):\n"
        "        self.include_path = include_path\n"
        "        self.metadata = metadata or {}\n"
        "    def match_tasks(self, names):\n"
        "        return list(names)\n",
        encoding="utf-8",
    )
    (lm_dir / "loggers" / "__init__.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "\n"
        "class EvaluationTracker:\n"
        "    def __init__(self, output_path=None, **kwargs):\n"
        "        self.output_path = output_path\n"
        "        self.general_config_tracker = SimpleNamespace(model_source='CUSTOM')\n"
        "        self.date_id = '2026-12-28T12-00-00.000000'\n"
        "\n"
        "    def save_results_aggregated(self, results, samples=None):\n"
        "        p = Path(self.output_path)\n"
        "        p.parent.mkdir(parents=True, exist_ok=True)\n"
        "        out = dict(results)\n"
        "        out['model_source'] = self.general_config_tracker.model_source\n"
        "        out.setdefault('task_hashes', {t: f'hash-{t}' for t in (results.get('configs') or {})})\n"
        "        target = p.with_name(f'{p.stem}_{self.date_id}.json')\n"
        "        target.write_text(json.dumps(out, indent=2), encoding='utf-8')\n"
        "\n"
        "    def save_results_samples(self, task_name, samples):\n"
        "        p = Path(self.output_path).parent / f'samples_{task_name}_{self.date_id}.jsonl'\n"
        "        lines = [json.dumps(s) for s in samples]\n"
        "        p.write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (lm_dir / "evaluator.py").write_text(
        "import json, os\n"
        "\n"
        "def simple_evaluate(model=None, tasks=None, gen_kwargs=None, evaluation_tracker=None, **kwargs):\n"
        "    task = list(tasks)[0]\n"
        "    # Record whether lm.batch_sizes was cleared before this task\n"
        "    bs_log = os.environ.get('FAKE_LM_BS_LOG')\n"
        "    if bs_log:\n"
        "        with open(bs_log, 'a', encoding='utf-8') as fh:\n"
        "            fh.write(json.dumps({'task': task, 'batch_sizes_before': dict(model.batch_sizes)}) + '\\n')\n"
        "    model.batch_sizes[task] = 8\n"
        "    fail_task = os.environ.get('FAKE_LM_FAIL_TASK')\n"
        "    if fail_task and task == fail_task:\n"
        "        raise RuntimeError(f'simulated mid-task crash on {task}')\n"
        "    bad_cap_task = os.environ.get('FAKE_LM_BAD_CAP_TASK')\n"
        "    eff_gen = dict(gen_kwargs or {})\n"
        "    if bad_cap_task and task == bad_cap_task:\n"
        "        eff_gen['max_gen_toks'] = 128\n"
        "    if task == 'mmlu_pro':\n"
        "        sub = 'mmlu_pro_math'\n"
        "        return {\n"
        "            'results': {\n"
        "                'mmlu_pro': {'exact_match,custom-extract': 0.75},\n"
        "                sub: {'exact_match,custom-extract': 0.75},\n"
        "            },\n"
        "            'groups': {'mmlu_pro': {'exact_match,custom-extract': 0.75}},\n"
        "            'group_subtasks': {'mmlu_pro': [sub]},\n"
        "            'configs': {sub: {'output_type': 'generate_until', 'generation_kwargs': eff_gen}},\n"
        "            'versions': {sub: 1.0},\n"
        "            'n-samples': {sub: {'original': 4, 'effective': 4}},\n"
        "            'higher_is_better': {sub: {'exact_match': True}},\n"
        "            'config': {'model': 'FakeLM', 'model_args': '', 'batch_sizes': [8]},\n"
        "            'samples': {\n"
        "                sub: [\n"
        "                    {'doc_id': i, 'doc_hash': f'dh-{sub}-{i}', 'filter': 'custom-extract', 'exact_match': 1.0 if i < 3 else 0.0}\n"
        "                    for i in range(4)\n"
        "                ],\n"
        "            },\n"
        "        }\n"
        "    metric = 'acc_norm,none' if task == 'gpqa_diamond_zeroshot' else 'exact_match,flexible-extract'\n"
        "    field = 'acc_norm' if task == 'gpqa_diamond_zeroshot' else 'exact_match'\n"
        "    filt = 'none' if task == 'gpqa_diamond_zeroshot' else 'flexible-extract'\n"
        "    otype = 'multiple_choice' if task == 'gpqa_diamond_zeroshot' else 'generate_until'\n"
        "    cfg_entry = {'output_type': otype}\n"
        "    if otype == 'generate_until':\n"
        "        cfg_entry['generation_kwargs'] = eff_gen\n"
        "    return {\n"
        "        'results': {task: {metric: 0.5}},\n"
        "        'configs': {task: cfg_entry},\n"
        "        'versions': {task: 1.0},\n"
        "        'n-samples': {task: {'original': 4, 'effective': 4}},\n"
        "        'higher_is_better': {task: {field: True}},\n"
        "        'config': {'model': 'FakeLM', 'model_args': '', 'batch_sizes': [8]},\n"
        "        'samples': {\n"
        "            task: [\n"
        "                {'doc_id': i, 'doc_hash': f'dh-{task}-{i}', 'filter': filt, field: 1.0 if i < 2 else 0.0}\n"
        "                for i in range(4)\n"
        "            ],\n"
        "        },\n"
        "    }\n",
        encoding="utf-8",
    )
    return pkg_root


def _write_single_task_artifacts(
    task_dir: Path,
    *,
    task: str,
    item_scores: list[int],
    dataset_version: str = "ds-v1",
    stamp: str = "2026-12-28T12-00-00.000000",
    gen_cap: int = 1024,
    model_subdir: str = "model_out",
) -> tuple[Path, list[str]]:
    """Write realistic per-task lm-eval results JSON and sample JSONL for any task type."""
    sub = task_dir / model_subdir
    sub.mkdir(parents=True, exist_ok=True)
    mean_score = sum(item_scores) / len(item_scores)

    if task in ("mmlu_pro", "mmlu"):
        leaf = f"{task}_sub1"
        field = "exact_match" if task == "mmlu_pro" else "acc"
        filt = "custom-extract" if task == "mmlu_pro" else "none"
        metric_key = f"{field},{filt}"
        res_payload = {
            "results": {
                task: {metric_key: mean_score},
                leaf: {metric_key: mean_score},
            },
            "groups": {task: {metric_key: mean_score}},
            "group_subtasks": {task: [leaf]},
            "configs": {
                leaf: {
                    "output_type": "multiple_choice" if task == "mmlu" else "generate_until",
                    **({"generation_kwargs": {"max_gen_toks": gen_cap}} if task == "mmlu_pro" else {}),
                },
            },
            "task_hashes": {leaf: f"th-{leaf}-{dataset_version}"},
            "versions": {leaf: 1.0},
            "n-samples": {leaf: {"original": len(item_scores), "effective": len(item_scores)}},
            "higher_is_better": {leaf: {field: True}},
            "config": {"model": "hf", "batch_sizes": [8]},
        }
        samples_name = f"samples_{leaf}_{stamp}.jsonl"
        rows = [
            {
                "doc_id": i,
                "doc_hash": f"dh-{leaf}-{dataset_version}-{i}",
                "prompt_hash": f"ph-{leaf}-{dataset_version}-{i}",
                "target_hash": f"th-{leaf}-{dataset_version}-{i}",
                "filter": filt,
                field: float(v),
            }
            for i, v in enumerate(item_scores)
        ]
    elif task == "gpqa_diamond_zeroshot":
        metric_key = "acc_norm,none"
        res_payload = {
            "results": {task: {metric_key: mean_score}},
            "configs": {task: {"output_type": "multiple_choice"}},
            "task_hashes": {task: f"th-{task}-{dataset_version}"},
            "versions": {task: 1.0},
            "n-samples": {task: {"original": len(item_scores), "effective": len(item_scores)}},
            "higher_is_better": {task: {"acc_norm": True}},
            "config": {"model": "hf", "batch_sizes": [8]},
        }
        samples_name = f"samples_{task}_{stamp}.jsonl"
        rows = [
            {
                "doc_id": i,
                "doc_hash": f"dh-{task}-{dataset_version}-{i}",
                "prompt_hash": f"ph-{task}-{dataset_version}-{i}",
                "target_hash": f"th-{task}-{dataset_version}-{i}",
                "filter": "none",
                "acc_norm": float(v),
            }
            for i, v in enumerate(item_scores)
        ]
    elif task == "ifeval":
        metric_key = "prompt_level_strict_acc,none"
        res_payload = {
            "results": {task: {metric_key: mean_score}},
            "configs": {task: {"output_type": "generate_until", "generation_kwargs": {"max_gen_toks": gen_cap}}},
            "task_hashes": {task: f"th-{task}-{dataset_version}"},
            "versions": {task: 4.0},
            "n-samples": {task: {"original": len(item_scores), "effective": len(item_scores)}},
            "higher_is_better": {task: {"prompt_level_strict_acc": True}},
            "config": {"model": "hf", "batch_sizes": [8]},
        }
        samples_name = f"samples_{task}_{stamp}.jsonl"
        rows = [
            {
                "doc_id": i,
                "doc_hash": f"dh-{task}-{dataset_version}-{i}",
                "prompt_hash": f"ph-{task}-{dataset_version}-{i}",
                "target_hash": f"th-{task}-{dataset_version}-{i}",
                "filter": "none",
                "prompt_level_strict_acc": bool(v),
                "resps": [["concise answer"]],
            }
            for i, v in enumerate(item_scores)
        ]
    else:
        metric_key = "exact_match,flexible-extract"
        res_payload = {
            "results": {task: {metric_key: mean_score}},
            "configs": {task: {"output_type": "generate_until", "generation_kwargs": {"max_gen_toks": gen_cap}}},
            "task_hashes": {task: f"th-{task}-{dataset_version}"},
            "versions": {task: 3.0},
            "n-samples": {task: {"original": len(item_scores), "effective": len(item_scores)}},
            "higher_is_better": {task: {"exact_match": True}},
            "config": {"model": "hf", "batch_sizes": [8]},
        }
        samples_name = f"samples_{task}_{stamp}.jsonl"
        rows = [
            {
                "doc_id": i,
                "doc_hash": f"dh-{task}-{dataset_version}-{i}",
                "prompt_hash": f"ph-{task}-{dataset_version}-{i}",
                "target_hash": f"th-{task}-{dataset_version}-{i}",
                "filter": "flexible-extract",
                "exact_match": float(v),
                "resps": [["The answer is 42."]],
            }
            for i, v in enumerate(item_scores)
        ]

    res_file = sub / f"lm_eval_results_{stamp}.json"
    res_file.write_text(json.dumps(res_payload, indent=2), encoding="utf-8")
    samp_file = sub / samples_name
    samp_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return res_file, [samp_file.relative_to(task_dir).as_posix()]


def _make_dual_mode_subprocess_sim(
    events: list[dict[str, Any]],
    *,
    fail_on: set[tuple[str, str]] | None = None,
    base_scores_by_task: dict[str, list[int]] | None = None,
    edited_scores_by_task: dict[str, list[int]] | None = None,
    dataset_version: str = "ds-v1",
    response_model: str | None = None,
):
    """Simulate BOTH `python -m lm_eval` (1 pending task) and `python -m ablator.evaluate.lm_eval_worker` (>=2 pending)."""
    fail_set = set(fail_on or ())
    default_base = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    default_edited = [1, 1, 1, 1, 1, 1, 1, 0, 1, 0]

    def fake_run(cmd, **kwargs):
        cmd_list = [str(c) for c in cmd]
        if "ablator.evaluate.lm_eval_worker" in cmd_list:
            spec_path = Path(cmd_list[cmd_list.index("--spec") + 1])
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            is_edited = "artifacts" in str(spec.get("model_path") or "")
            arm = "edited" if is_edited else ("reference" if spec.get("provider") else "base")
            task_names = [it["task"] for it in spec["tasks"]]
            events.append({"kind": "worker", "arm": arm, "tasks": list(task_names), "spec": spec})

            for item in spec["tasks"]:
                tname = item["task"]
                tdir = Path(item["task_dir"])
                ckpt_mod.clean_task_dir(tdir)
                tdir.mkdir(parents=True, exist_ok=True)
                if (arm, tname) in fail_set:
                    # Leave a partial garbage file behind to verify --resume wipes it cleanly
                    (tdir / "partial_samples_corrupted.jsonl").write_text("{truncated", encoding="utf-8")
                    return SimpleNamespace(returncode=1, stdout="", stderr=f"simulated crash on {arm}:{tname}")
                scores = (
                    (edited_scores_by_task or {}).get(tname, default_edited)
                    if is_edited
                    else (base_scores_by_task or {}).get(tname, default_base)
                )
                gen_cap = int(spec.get("requested_cap") or 1024)
                res_file, sample_logs = _write_single_task_artifacts(
                    tdir, task=tname, item_scores=scores, dataset_version=dataset_version, gen_cap=gen_cap,
                )
                raw = json.loads(res_file.read_text(encoding="utf-8"))
                if response_model is not None:
                    raw["response_model"] = response_model
                    res_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")
                norm = cap_mod.build_normalized_lm_eval_record(
                    raw=raw,
                    out_dir=tdir,
                    chosen=res_file,
                    sample_logs_written=sample_logs,
                    tasks=[tname],
                    model_path=str(spec["model_path"]),
                    model_backend=str(spec.get("model_backend") or "hf"),
                    model_args=spec.get("model_args"),
                    prompt_format="chat_template" if spec.get("apply_chat_template") else "raw",
                    revision=spec.get("revision"),
                    visible_card=spec.get("visible_card"),
                    effective_ct_kwargs=spec.get("chat_template_kwargs"),
                    effective_effort=spec.get("reasoning_effort"),
                    effective_sys=spec.get("system_instruction"),
                    num_fewshot=spec.get("num_fewshot"),
                    thinking_mode=spec.get("thinking_mode"),
                    requested_cap=spec.get("requested_cap"),
                    provider=spec.get("provider"),
                    eval_profile=spec.get("eval_profile"),
                    vllm_determinism=spec.get("vllm_determinism"),
                    lm_eval_version=str(spec.get("lm_eval_version") or "0.4.13"),
                )
                manifest_mod.write_json(tdir / "normalized.json", norm, ensure_ascii=False, indent=2)
                fp = item.get("fingerprint")
                conds = item.get("conditions")
                if isinstance(fp, str) and isinstance(conds, dict):
                    ckpt_mod.save_task_checkpoint(
                        tdir, task=tname, fingerprint=fp, conditions=conds, normalized=norm,
                    )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        # Direct `python -m lm_eval` single-task path (pass unrelated commands like `git` through to real subprocess)
        if "lm_eval" not in cmd_list:
            return cap_mod._ORIG_SUBPROCESS_RUN(cmd, **kwargs)
        out_path = Path(cmd_list[cmd_list.index("--output_path") + 1])
        tdir = out_path.parent
        tname = cmd_list[cmd_list.index("--tasks") + 1]
        model_arg = cmd_list[cmd_list.index("--model_args") + 1]
        is_edited = "artifacts" in model_arg
        is_ref = any("openai" in c or "anthropic" in c for c in cmd_list)
        arm = "edited" if is_edited else ("reference" if is_ref else "base")
        events.append({"kind": "direct", "arm": arm, "tasks": [tname], "cmd": cmd_list})

        if (arm, tname) in fail_set:
            (tdir / "partial_direct.jsonl").write_text("{broken", encoding="utf-8")
            return SimpleNamespace(returncode=1, stdout="", stderr=f"simulated direct crash on {arm}:{tname}")

        scores = (
            (edited_scores_by_task or {}).get(tname, default_edited)
            if is_edited
            else (base_scores_by_task or {}).get(tname, default_base)
        )
        gen_cap = 1024
        if "--gen_kwargs" in cmd_list:
            gk_val = cmd_list[cmd_list.index("--gen_kwargs") + 1]
            parsed_gk = cap_mod.harness_gen_kwargs([gk_val])
            for k in ("max_gen_toks", "max_new_tokens", "max_tokens"):
                if k in parsed_gk:
                    gen_cap = int(parsed_gk[k])
                    break
        res_file, _ = _write_single_task_artifacts(
            tdir, task=tname, item_scores=scores, dataset_version=dataset_version, gen_cap=gen_cap,
        )
        if response_model is not None:
            raw = json.loads(res_file.read_text(encoding="utf-8"))
            raw["response_model"] = response_model
            res_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake_run


# -- 1. Unit tests for capability_checkpoints.py ------------------------------


def test_safe_task_dir_name_and_parse_model_args():
    d1 = ckpt_mod.safe_task_dir_name("a/b")
    d2 = ckpt_mod.safe_task_dir_name("a_b")
    assert d1 != d2
    assert "/" not in d1 and ".." not in d1
    assert len(ckpt_mod.safe_task_dir_name("x" * 200)) <= 64

    assert ckpt_mod.parse_model_args_mapping(
        'pretrained=org/m,dtype=bfloat16,chat_template_kwargs={"enable_thinking":true}'
    )["dtype"] == "bfloat16"
    parsed_json = ckpt_mod.parse_model_args_mapping('{"model": "gpt-4o", "num_concurrent": 4}')
    assert parsed_json == {"model": "gpt-4o", "num_concurrent": 4}


def test_local_dir_checkpoint_fingerprint_small_large_and_symlinks(tmp_path):
    import shutil

    model_dir = tmp_path / "local_model"
    model_dir.mkdir()
    assert ckpt_mod.local_dir_checkpoint_fingerprint(model_dir) is None  # empty dir fails closed

    (model_dir / "config.json").write_text('{"arch": "qwen3"}', encoding="utf-8")
    (model_dir / "weights.bin").write_bytes(b"A" * 1024)
    fp1 = ckpt_mod.local_dir_checkpoint_fingerprint(model_dir)
    assert fp1 is not None and fp1.startswith("sha256:") and len(fp1.removeprefix("sha256:")) == 64

    # Small file edit changes fingerprint
    (model_dir / "weights.bin").write_bytes(b"B" * 1024)
    fp2 = ckpt_mod.local_dir_checkpoint_fingerprint(model_dir)
    assert fp2 is not None and fp2 != fp1

    # Large shard (> 4 MiB): editing bytes in the MIDDLE with restored mtime STILL changes fingerprint (full SHA-256)
    large_file = model_dir / "shard.safetensors"
    payload = bytearray(4 * 1024 * 1024 + 4096)
    large_file.write_bytes(bytes(payload))
    st_before = large_file.stat()
    fp_large1 = ckpt_mod.local_dir_checkpoint_fingerprint(model_dir)
    assert fp_large1 is not None
    mid = len(payload) // 2
    payload[mid : mid + 16] = b"CHANGED_MID_9876"
    large_file.write_bytes(bytes(payload))
    os.utime(large_file, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    fp_large2 = ckpt_mod.local_dir_checkpoint_fingerprint(model_dir)
    assert fp_large2 is not None and fp_large2 != fp_large1

    # Copying directory (new inode/ctime) preserves IDENTICAL content fingerprint (L6)
    copied_dir = tmp_path / "local_model_copy"
    shutil.copytree(model_dir, copied_dir)
    assert ckpt_mod.local_dir_checkpoint_fingerprint(copied_dir) == fp_large2

    # Symlinked subdir fails closed
    ext = tmp_path / "ext"
    ext.mkdir()
    (model_dir / "linked").symlink_to(ext)
    assert ckpt_mod.local_dir_checkpoint_fingerprint(model_dir) is None


def test_build_task_checkpoint_key_sensitivity_and_fail_closed(tmp_path):
    base_kw = dict(
        arm="base",
        model_path="org/base-model",
        resolved_revision=REV_A,
        task="gpqa_diamond_zeroshot",
        limit=50,
        num_fewshot=0,
        gen_kwargs="max_gen_toks=1024,temperature=0.0",
        batch_size="auto",
        model_backend="hf",
        model_args="pretrained=org/base-model,dtype=bfloat16",
        device="cuda:0",
        apply_chat_template=False,
        chat_template_kwargs=None,
        reasoning_effort=None,
        system_instruction=None,
        eval_profile=None,
        thinking_mode=None,
        trust_remote_code=False,
        extra_args=["--gen_kwargs", "max_gen_toks=1024,temperature=0.0"],
        vllm_determinism=None,
        prefix_caching_reason=None,
        weights_identity=None,
        provider=None,
        lm_eval_version="0.4.13",
        transformers_version="5.24.1",
        torch_version="2.6.0",
        vllm_version=None,
        vendor_commits={"transformers": "1" * 40, "lm-evaluation-harness": "2" * 40},
    )
    k0 = ckpt_mod.build_task_checkpoint_key(**base_kw)
    assert k0["resumable"] is True and len(k0["fingerprint"]) == 64

    # Equivalent gen_kwargs order and CUDA device index produce IDENTICAL key
    k_same = ckpt_mod.build_task_checkpoint_key(
        **{**base_kw, "gen_kwargs": "temperature=0.0,max_gen_toks=1024", "device": "cuda:1"},
    )
    assert k_same["fingerprint"] == k0["fingerprint"]

    mutations = [
        {"arm": "edited"},
        {"model_path": "org/other-model", "model_args": "pretrained=org/other-model,dtype=bfloat16"},
        {"resolved_revision": REV_B},
        {"weights_identity": {"own_artifacts": True, "producer_event": "save"}},
        {"task": "mmlu_pro"},
        {"limit": 100},
        {"limit": None},
        {"num_fewshot": 5},
        {"gen_kwargs": "max_gen_toks=2048,temperature=0.0"},
        {"batch_size": "8"},
        {"extra_args": ["--gen_kwargs", "max_gen_toks=1024", "--seed", "42"]},
        {"extra_args": ["--gen_kwargs", "max_gen_toks=1024", "--confirm_run_unsafe_code"]},
        {"apply_chat_template": True},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"reasoning_effort": {"family": "qwen4", "level": "high", "delivery": "template_kwargs"}},
        {"system_instruction": "Reasoning: high"},
        {"thinking_mode": "on"},
        {"trust_remote_code": True},
        {"device": "cpu"},
        {"device": "auto"},
        {"model_args": "pretrained=org/base-model,dtype=float16"},
        {"model_backend": "vllm", "vllm_version": "0.35.0"},
        {"lm_eval_version": "0.4.14"},
        {"transformers_version": "5.25.0"},
        {"torch_version": "2.7.0"},
        {"vendor_commits": {"transformers": "9" * 40, "lm-evaluation-harness": "2" * 40}},
    ]
    for patch in mutations:
        mut = ckpt_mod.build_task_checkpoint_key(**{**base_kw, **patch})
        assert mut["resumable"] is True, patch
        assert mut["fingerprint"] != k0["fingerprint"], f"key did not change for {patch!r}"

    # vLLM determinism change invalidates key
    kv1 = ckpt_mod.build_task_checkpoint_key(
        **{
            **base_kw,
            "model_backend": "vllm",
            "vllm_version": "0.35.0",
            "vllm_determinism": {
                "prefix_caching": {"effective": False},
                "flashinfer_autotune": {"effective": False},
            },
        }
    )
    kv2 = ckpt_mod.build_task_checkpoint_key(
        **{
            **base_kw,
            "model_backend": "vllm",
            "vllm_version": "0.35.0",
            "vllm_determinism": {
                "prefix_caching": {"effective": True},
                "flashinfer_autotune": {"effective": False},
            },
        }
    )
    assert kv1["fingerprint"] != kv2["fingerprint"]

    # Unpinned / mutable Hub revisions fail closed
    for bad_rev in (None, "", "main", "v1.2.3", "abc123"):
        bad = ckpt_mod.build_task_checkpoint_key(**{**base_kw, "resolved_revision": bad_rev})
        assert bad["resumable"] is False


def test_save_inspect_and_tamper_detection(tmp_path):
    tdir = tmp_path / "tasks" / ckpt_mod.safe_task_dir_name("gpqa_diamond_zeroshot")
    res_file, sample_logs = _write_single_task_artifacts(
        tdir, task="gpqa_diamond_zeroshot", item_scores=[1, 0, 1, 1],
    )
    norm = {
        "lm_eval_version": "0.4.13",
        "tasks": ["gpqa_diamond_zeroshot"],
        "model": "org/base-model",
        "model_backend": "hf",
        "scores": {"gpqa_diamond_zeroshot": {"acc_norm,none": 0.75}},
        "results_file": res_file.relative_to(tdir).as_posix(),
        "sample_logs_written": sample_logs,
    }
    manifest_mod.write_json(tdir / "normalized.json", norm, ensure_ascii=False, indent=2)
    fp = "1" * 64
    conds = {"task": "gpqa_diamond_zeroshot", "limit": 4}

    saved = ckpt_mod.save_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint=fp, conditions=conds, normalized=norm,
    )
    assert saved is not None and saved["status"] == "completed"

    # Valid hit
    entry, loaded, err = ckpt_mod.inspect_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint=fp, conditions=conds,
    )
    assert entry is not None and loaded == norm and err is None

    # Condition mismatch fails closed
    entry2, _, err2 = ckpt_mod.inspect_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint="2" * 64, conditions={"task": "gpqa_diamond_zeroshot", "limit": 8},
    )
    assert entry2 is None and "limit" in (err2 or "")

    # Tampering with sample log fails SHA-256 verification
    samp_path = tdir / sample_logs[0]
    orig_samp = samp_path.read_text(encoding="utf-8")
    samp_path.write_text(orig_samp + '{"corrupt": true}\n', encoding="utf-8")
    entry3, _, err3 = ckpt_mod.inspect_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint=fp, conditions=conds,
    )
    assert entry3 is None and "integrity mismatch" in (err3 or "")
    samp_path.write_text(orig_samp, encoding="utf-8")

    # Truncated checkpoint JSON fails closed
    (tdir / ckpt_mod.TASK_CHECKPOINT_FILE).write_text("{truncated", encoding="utf-8")
    entry4, _, err4 = ckpt_mod.inspect_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint=fp, conditions=conds,
    )
    assert entry4 is None and "unreadable" in (err4 or "")


def test_merge_task_lm_eval_outputs_preserves_metadata_and_groups(tmp_path):
    parent = tmp_path / "arm"
    d1 = parent / "tasks" / ckpt_mod.safe_task_dir_name("mmlu_pro")
    d2 = parent / "tasks" / ckpt_mod.safe_task_dir_name("gpqa_diamond_zeroshot")
    r1, l1 = _write_single_task_artifacts(d1, task="mmlu_pro", item_scores=[1, 1, 0, 1])
    r2, l2 = _write_single_task_artifacts(d2, task="gpqa_diamond_zeroshot", item_scores=[1, 0, 1, 0])
    n1 = {
        "lm_eval_version": "0.4.13",
        "tasks": ["mmlu_pro"],
        "model": "org/m",
        "model_backend": "hf",
        "prompt_format": "raw",
        "num_fewshot": 5,
        "generation_budget": 1024,
        "scores": json.loads(r1.read_text(encoding="utf-8"))["results"],
        "results_file": r1.relative_to(d1).as_posix(),
        "sample_logs_written": l1,
    }
    n2 = {
        "lm_eval_version": "0.4.13",
        "tasks": ["gpqa_diamond_zeroshot"],
        "model": "org/m",
        "model_backend": "hf",
        "prompt_format": "raw",
        "num_fewshot": 5,
        "generation_budget": 1024,
        "scores": json.loads(r2.read_text(encoding="utf-8"))["results"],
        "results_file": r2.relative_to(d2).as_posix(),
        "sample_logs_written": l2,
    }
    merged = ckpt_mod.merge_task_lm_eval_outputs(
        parent,
        [(d1.relative_to(parent).as_posix(), n1), (d2.relative_to(parent).as_posix(), n2)],
        requested_tasks=["mmlu_pro", "gpqa_diamond_zeroshot"],
        task_resume={"resumed": True, "resumed_tasks": ["mmlu_pro"], "computed_tasks": ["gpqa_diamond_zeroshot"]},
    )
    assert merged["tasks"] == ["mmlu_pro", "gpqa_diamond_zeroshot"]
    assert merged["num_fewshot"] == 5
    assert merged["generation_budget"] == 1024
    assert merged["results_file"] == "lm_eval_results_merged.json"
    assert len(merged["sample_logs_written"]) == 2
    assert merged["task_resume"]["resumed"] is True

    raw_merged = json.loads((parent / "lm_eval_results_merged.json").read_text(encoding="utf-8"))
    assert raw_merged["group_subtasks"] == {"mmlu_pro": ["mmlu_pro_sub1"]}
    assert "mmlu_pro" in raw_merged["groups"]
    assert raw_merged["config"]["batch_sizes"] == [8, 8]
    assert "mmlu_pro_sub1" in raw_merged["n-samples"]
    assert "gpqa_diamond_zeroshot" in raw_merged["n-samples"]
    assert raw_merged["higher_is_better"]["gpqa_diamond_zeroshot"] == {"acc_norm": True}

    # Verify per_item_scores works transparently on merged directory (both leaf & group task!)
    assert len(cap_mod.per_item_scores(parent, "mmlu_pro")) == 4
    assert len(cap_mod.per_item_scores(parent, "gpqa_diamond_zeroshot")) == 4


# -- 2. Real subprocess tests for lm_eval_worker.py ---------------------------


def test_lm_eval_worker_single_model_load_batch_reset_and_partial_crash(tmp_path):
    fake_pkg = _write_fake_lm_eval_package(tmp_path / "fake_site")
    src_root = Path(__file__).resolve().parents[1] / "src"
    load_log = tmp_path / "model_loads.jsonl"
    bs_log = tmp_path / "batch_sizes.jsonl"

    t1_dir = tmp_path / "out" / "tasks" / ckpt_mod.safe_task_dir_name("mmlu_pro")
    t2_dir = tmp_path / "out" / "tasks" / ckpt_mod.safe_task_dir_name("gpqa_diamond_zeroshot")
    t3_dir = tmp_path / "out" / "tasks" / ckpt_mod.safe_task_dir_name("gsm8k_cot")

    spec = {
        "schema_version": 1,
        "model_path": "org/base-model",
        "model_backend": "hf",
        "model_args": "pretrained=org/base-model,dtype=bfloat16",
        "effective_model_args": "pretrained=org/base-model,dtype=bfloat16",
        "batch_size": "auto",
        "device": "cpu",
        "limit": 4,
        "num_fewshot": None,
        "revision": REV_A,
        "visible_card": None,
        "apply_chat_template": False,
        "chat_template_kwargs": None,
        "reasoning_effort": None,
        "system_instruction": None,
        "eval_profile": None,
        "thinking_mode": None,
        "provider": None,
        "trust_remote_code": False,
        "requested_cap": 1024,
        "vllm_determinism": None,
        "lm_eval_version": "0.4.13",
        "lm_eval_base_argv": [
            "--model", "hf",
            "--model_args", "pretrained=org/base-model,dtype=bfloat16",
            "--batch_size", "auto",
            "--device", "cpu",
            "--gen_kwargs", "max_gen_toks=1024",
            "--limit", "4",
        ],
        "tasks": [
            {"task": "mmlu_pro", "task_dir": str(t1_dir), "fingerprint": "1" * 64, "conditions": {"task": "mmlu_pro"}},
            {
                "task": "gpqa_diamond_zeroshot",
                "task_dir": str(t2_dir),
                "fingerprint": "2" * 64,
                "conditions": {"task": "gpqa_diamond_zeroshot"},
            },
            {"task": "gsm8k_cot", "task_dir": str(t3_dir), "fingerprint": "3" * 64, "conditions": {"task": "gsm8k_cot"}},
        ],
    }
    spec_path = tmp_path / "worker_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    env = {
        **os.environ,
        "PYTHONPATH": f"{fake_pkg}{os.pathsep}{src_root}",
        "FAKE_LM_LOAD_LOG": str(load_log),
        "FAKE_LM_BS_LOG": str(bs_log),
    }

    # 1. Simulate crash midway on task 2 (`gpqa_diamond_zeroshot`): task 1 MUST already be atomically checkpointed!
    proc_crash = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_LM_FAIL_TASK": "gpqa_diamond_zeroshot"},
    )
    assert proc_crash.returncode != 0
    assert "simulated mid-task crash on gpqa_diamond_zeroshot" in proc_crash.stderr
    assert len(load_log.read_text(encoding="utf-8").strip().splitlines()) == 1

    # Task 1 checkpoint is valid and restored `config.model == "hf"` (not `"FakeLM"`!)
    c1, n1, e1 = ckpt_mod.inspect_task_checkpoint(
        t1_dir, task="mmlu_pro", fingerprint="1" * 64, conditions={"task": "mmlu_pro"},
    )
    assert c1 is not None and n1 is not None and e1 is None
    raw1 = json.loads((t1_dir / n1["results_file"]).read_text(encoding="utf-8"))
    assert raw1["config"]["model"] == "hf"
    assert raw1["model_source"] == "hf"
    # Task 2 has NO valid checkpoint
    c2, _, _ = ckpt_mod.inspect_task_checkpoint(
        t2_dir, task="gpqa_diamond_zeroshot", fingerprint="2" * 64, conditions={"task": "gpqa_diamond_zeroshot"},
    )
    assert c2 is None

    # 2. Full run across all 3 tasks loads model ONCE and clears lm.batch_sizes before every task!
    load_log.unlink()
    bs_log.unlink()
    proc_ok = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        capture_output=True, text=True, check=False, env=env,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    loads = load_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(loads) == 1, f"expected exactly 1 model load for 3 tasks, got {len(loads)}"
    bs_rows = [json.loads(line) for line in bs_log.read_text(encoding="utf-8").strip().splitlines()]
    assert [r["task"] for r in bs_rows] == ["mmlu_pro", "gpqa_diamond_zeroshot", "gsm8k_cot"]
    assert all(r["batch_sizes_before"] == {} for r in bs_rows)

    # 3. requested_cap violation fails BEFORE committing task_checkpoint.json!
    ckpt_mod.clean_task_dir(t3_dir)
    proc_cap = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_LM_BAD_CAP_TASK": "gsm8k_cot"},
    )
    assert proc_cap.returncode != 0
    assert not (t3_dir / ckpt_mod.TASK_CHECKPOINT_FILE).exists()


# -- 3. End-to-end CLI resume tests (MMLU-Pro + GPQA Diamond, 2-stage, guards) --


def _patch_env_versions(monkeypatch):
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(ccache, "installed_package_version", lambda pkg: {
        "transformers": "5.24.1", "torch": "2.6.0", "datasets": "3.1.0", "vllm": "0.35.0",
    }.get(pkg))
    monkeypatch.setattr(ccache, "_vendor_commits", lambda: {
        "transformers": "1" * 40, "lm-evaluation-harness": "2" * 40,
    })
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: REV_A)


def test_cli_capability_resume_after_mid_task_crash_mmlu_pro_gpqa(tmp_path, monkeypatch):
    """Exact user scenario: mmlu_pro completes, gpqa_diamond_zeroshot crashes midway -> --resume restarts only gpqa."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run_dir = _make_run_dir(tmp_path, "cand_resume")
    cache_dir = tmp_path / "base_cache"

    # Phase 1: Interrupt during `gpqa_diamond_zeroshot` on the `base` arm (after `mmlu_pro` completes)
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, fail_on={("base", "gpqa_diamond_zeroshot")}),
    )
    with pytest.raises(RuntimeError, match="simulated crash on base:gpqa_diamond_zeroshot"):
        cli.main([
            "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
            "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
            "--limit", "10", "--base-cache-dir", str(cache_dir),
        ])
    assert len(events) == 1 and events[0]["kind"] == "worker" and events[0]["arm"] == "base"
    base_dir = run_dir / "eval" / "capability" / "base"
    gpqa_dir = base_dir / "tasks" / ckpt_mod.safe_task_dir_name("gpqa_diamond_zeroshot")
    assert (gpqa_dir / "partial_samples_corrupted.jsonl").is_file()

    # Phase 2: Resume -> base skips mmlu_pro and runs ONLY gpqa_diamond_zeroshot (wiping partial file!),
    # then interrupt during `gpqa_diamond_zeroshot` on `edited` arm!
    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, fail_on={("edited", "gpqa_diamond_zeroshot")}),
    )
    with pytest.raises(RuntimeError, match="simulated crash on edited:gpqa_diamond_zeroshot"):
        cli.main([
            "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
            "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
            "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
        ])
    # Base ran ONLY 1 task (direct path), edited ran 2 tasks (worker path, crashed on 2nd)
    assert [(e["arm"], e["tasks"]) for e in events] == [
        ("base", ["gpqa_diamond_zeroshot"]),
        ("edited", ["mmlu_pro", "gpqa_diamond_zeroshot"]),
    ]
    assert not (gpqa_dir / "partial_samples_corrupted.jsonl").exists()

    # Phase 3: Resume again -> base runs 0 subprocesses (both tasks verified!), edited runs ONLY gpqa_diamond_zeroshot!
    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events),
    )
    rc = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
    ])
    assert rc == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [
        ("edited", ["gpqa_diamond_zeroshot"]),
    ]

    cap = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap["tasks"] == ["mmlu_pro", "gpqa_diamond_zeroshot"]
    assert cap["deltas"]["mmlu_pro"]["n_pairs"] == 10
    assert cap["deltas"]["gpqa_diamond_zeroshot"]["n_pairs"] == 10
    assert cap["task_resume"]["resume_requested"] is True
    assert cap["task_resume"]["resumed"] is True
    assert cap["task_resume"]["base_resumed_tasks"] == ["mmlu_pro", "gpqa_diamond_zeroshot"]
    assert cap["task_resume"]["base_computed_tasks"] == []
    assert cap["task_resume"]["base_worker_invocations"] == 0
    assert cap["task_resume"]["edited_resumed_tasks"] == ["mmlu_pro"]
    assert cap["task_resume"]["edited_computed_tasks"] == ["gpqa_diamond_zeroshot"]
    assert cap["task_resume"]["edited_worker_invocations"] == 1
    assert any(it["task"] == "gpqa_diamond_zeroshot" for it in cap["task_resume"]["edited_invalidated_tasks"])

    m = manifest_mod.load(run_dir)
    ev = [e for e in m["events"] if e["event"] == "capability"][-1]
    assert ev["details"]["task_resume"]["edited_resumed_tasks"] == ["mmlu_pro"]

    # Phase 4: Re-running with --resume when everything is already complete launches ZERO subprocesses!
    events.clear()
    rc_noop = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
    ])
    assert rc_noop == 0
    assert events == []


def test_cli_capability_thinking_modes_resumes_both_loglikelihood_and_generation_stages(tmp_path, monkeypatch):
    """Both Stage 1 (loglikelihood) and Stage 2 (generation: thinking off & on) resume cleanly at task granularity."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run_dir = _make_run_dir(tmp_path, "cand_dual_stage")
    cache_dir = tmp_path / "dual_cache"

    # Interrupt during `thinking_off` edited `ifeval` (after loglikelihood `mmlu,gpqa_diamond_zeroshot`
    # and thinking_off `gsm8k_cot` already finished!).
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, fail_on={("edited", "ifeval")}),
    )
    with pytest.raises(RuntimeError, match="simulated crash on edited:ifeval"):
        cli.main([
            "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
            "--config-root", str(cfg_root),
            "--tasks", "mmlu,gpqa_diamond_zeroshot,gsm8k_cot,ifeval",
            "--thinking-modes", "off,on",
            "--limit", "10", "--base-cache-dir", str(cache_dir),
        ])
    # Loglikelihood ran base+edited, thinking_off ran base+edited (crashed on ifeval)
    assert len(events) == 4

    # Resume: loglikelihood launches 0 subprocesses (base cache hit + edited checkpoints!),
    # thinking_off base launches 0 subprocesses (checkpoints!), thinking_off edited runs ONLY `ifeval`,
    # and thinking_on runs base+edited cleanly!
    events.clear()
    monkeypatch.setattr(cap_mod.subprocess, "run", _make_dual_mode_subprocess_sim(events))
    rc = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "mmlu,gpqa_diamond_zeroshot,gsm8k_cot,ifeval",
        "--thinking-modes", "off,on",
        "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
    ])
    assert rc == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [
        ("edited", ["ifeval"]),
        ("base", ["gsm8k_cot", "ifeval"]),
        ("edited", ["gsm8k_cot", "ifeval"]),
    ]

    modes = json.loads((run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text(encoding="utf-8"))
    assert modes["task_resume"]["resumed"] is True
    assert modes["loglikelihood"]["task_resume"]["edited_resumed_tasks"] == ["mmlu", "gpqa_diamond_zeroshot"]
    assert modes["by_mode"]["off"]["task_resume"]["edited_resumed_tasks"] == ["gsm8k_cot"]
    assert modes["by_mode"]["off"]["task_resume"]["edited_computed_tasks"] == ["ifeval"]
    assert modes["by_mode"]["on"]["task_resume"]["edited_computed_tasks"] == ["gsm8k_cot", "ifeval"]


def test_cli_resume_invalidates_on_weights_change_condition_change_and_corrupted_sample_log(tmp_path, monkeypatch):
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run_dir = _make_run_dir(tmp_path, "cand_guard")
    cache_dir = tmp_path / "guard_cache"

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(cap_mod.subprocess, "run", _make_dual_mode_subprocess_sim(events))
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--base-cache-dir", str(cache_dir),
    ]) == 0
    assert len(events) == 2

    # 1. Tamper with ONLY edited `gpqa_diamond_zeroshot` sample log -> --resume re-runs ONLY that task!
    edited_gpqa_dir = (
        run_dir / "eval" / "capability" / "edited" / "tasks" / ckpt_mod.safe_task_dir_name("gpqa_diamond_zeroshot")
    )
    samp = next(edited_gpqa_dir.rglob("samples_*.jsonl"))
    samp.write_text("CORRUPTED\n", encoding="utf-8")

    events.clear()
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
    ]) == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [("edited", ["gpqa_diamond_zeroshot"])]

    # 2. Replace edited weights + update manifest save event -> ALL edited tasks invalidated, base still cached!
    artifacts = run_dir / "artifacts"
    (artifacts / "model.safetensors").write_bytes(b"new-edited-weights-v2")
    m = manifest_mod.load(run_dir)
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    manifest_mod.append_event(
        run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes,
        hashes=artifact_hashes(artifacts), model="org/base-model", resolved_revision=REV_A,
    )
    events.clear()
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
    ]) == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [("edited", ["mmlu_pro", "gpqa_diamond_zeroshot"])]

    # 3. Change evaluation condition (--gen-kwargs) -> BOTH base and edited recompute!
    events.clear()
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--gen-kwargs", "max_new_tokens=512",
        "--base-cache-dir", str(cache_dir), "--resume",
    ]) == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [
        ("base", ["mmlu_pro", "gpqa_diamond_zeroshot"]),
        ("edited", ["mmlu_pro", "gpqa_diamond_zeroshot"]),
    ]


def test_per_task_shared_base_cache_and_no_base_cache_invalidation(tmp_path, monkeypatch):
    """Per-task shared base cache reuses completed base tasks across overlapping --tasks lists."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run1 = _make_run_dir(tmp_path, "cand_cache_1")
    run2 = _make_run_dir(tmp_path, "cand_cache_2")
    cache_dir = tmp_path / "shared_per_task_cache"

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(cap_mod.subprocess, "run", _make_dual_mode_subprocess_sim(events))

    # Candidate 1 measures [mmlu_pro, gpqa_diamond_zeroshot] -> stores whole-call AND per-task base caches!
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run1),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--base-cache-dir", str(cache_dir),
    ]) == 0
    assert len(events) == 2

    # Candidate 2 asks for [mmlu_pro, gpqa_diamond_zeroshot, gsm8k_cot]:
    # base hits per-task cache for mmlu_pro & gpqa_diamond_zeroshot, so base runs ONLY gsm8k_cot!
    events.clear()
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run2),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot,gsm8k_cot",
        "--limit", "10", "--base-cache-dir", str(cache_dir),
    ]) == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [
        ("base", ["gsm8k_cot"]),
        ("edited", ["mmlu_pro", "gpqa_diamond_zeroshot", "gsm8k_cot"]),
    ]
    cap2 = json.loads((run2 / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert cap2["task_resume"]["per_task_base_cache_hits"] == ["mmlu_pro", "gpqa_diamond_zeroshot"]

    # Passing --no-base-cache --resume invalidates the `from_base_cache` base checkpoints (measures them fresh)
    # while keeping `gsm8k_cot` (measured directly on base) and all edited checkpoints!
    events.clear()
    assert cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run2),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot,gsm8k_cot",
        "--limit", "10", "--no-base-cache", "--resume",
    ]) == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [
        ("base", ["mmlu_pro", "gpqa_diamond_zeroshot"]),
    ]


def test_capability_screen_and_reference_resume(tmp_path, monkeypatch):
    """Both `ablator capability-screen --resume` and `--provider openai --resume` resume cleanly at task level."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    runs_root = tmp_path / "screen_runs"
    cand1 = _make_run_dir(runs_root, "cand_a")
    cache_dir = tmp_path / "screen_cache"
    out_json = runs_root / "capability_screening.json"

    # 1. Interrupt during Stage 2 generation (`ifeval` on edited) after Stage 1 likelihood and Stage 2 `gsm8k_cot` pass!
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, fail_on={("edited", "ifeval")}),
    )
    rc_fail = cli.main([
        "capability-screen", "--model", "org/base-model",
        "--candidates", str(cand1), "--config-root", str(cfg_root),
        "--stage1-limit", "10", "--stage2-limit", "10",
        "--base-cache-dir", str(cache_dir), "--out", str(out_json),
    ])
    assert rc_fail == 1
    assert not out_json.exists()

    # Resume screening -> Stage 1 runs 0 subprocesses, Stage 2 base runs 0 subprocesses,
    # Stage 2 edited skips `gsm8k_cot` and runs ONLY `ifeval`!
    events.clear()
    monkeypatch.setattr(cap_mod.subprocess, "run", _make_dual_mode_subprocess_sim(events))
    rc_screen = cli.main([
        "capability-screen", "--model", "org/base-model",
        "--candidates", str(cand1), "--config-root", str(cfg_root),
        "--stage1-limit", "10", "--stage2-limit", "10",
        "--base-cache-dir", str(cache_dir), "--out", str(out_json), "--resume",
    ])
    assert rc_screen == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [("edited", ["ifeval"])]
    assert out_json.is_file()

    # 2. Commercial API reference run with --resume
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-1234567890")
    ref_run = _make_run_dir(tmp_path, "cand_ref")
    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(
            events, fail_on={("reference", "ifeval")}, response_model="gpt-4o-2024-08-06",
        ),
    )
    rc_ref_fail = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(ref_run), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10", "--resume",
    ])
    assert rc_ref_fail == 1
    assert [(e["arm"], e["tasks"]) for e in events] == [("reference", ["gsm8k_cot", "ifeval"])]

    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, response_model="gpt-4o-2024-08-06"),
    )
    rc_ref_ok = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(ref_run), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10", "--resume",
    ])
    assert rc_ref_ok == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [("reference", ["ifeval"])]
    ref_payload = json.loads((ref_run / "eval" / "capability" / "reference.json").read_text(encoding="utf-8"))
    assert ref_payload["task_resume"]["resumed_tasks"] == ["gsm8k_cot"]
    assert ref_payload["task_resume"]["computed_tasks"] == ["ifeval"]


# -- 4. Review-driven hardening & edge-case regressions (Codex + Claude R1) ----


def test_custom_yaml_include_path_pretrained_and_unpinned_api_guards(tmp_path):
    # Custom YAML + !function helper + --include_path content hashing (C4, M5)
    task_dir = tmp_path / "custom_tasks"
    task_dir.mkdir()
    helper_py = task_dir / "my_utils.py"
    helper_py.write_text("def metric(x): return 1.0\n", encoding="utf-8")
    yaml_file = task_dir / "my_task.yaml"
    yaml_file.write_text(
        "task: my_custom\nprocess_results: !function my_utils.metric\n",
        encoding="utf-8",
    )
    inc_dir = tmp_path / "extra_inc"
    inc_dir.mkdir()
    (inc_dir / "inc_task.yaml").write_text("task: inc_a\n", encoding="utf-8")

    common_kw = dict(
        arm="base",
        model_path="org/base-model",
        resolved_revision=REV_A,
        task=str(yaml_file),
        limit=10,
        gen_kwargs="max_gen_toks=512",
        model_backend="hf",
        model_args="pretrained=org/base-model,dtype=bfloat16",
        extra_args=["--include_path", str(inc_dir)],
        lm_eval_version="0.4.13",
        transformers_version="5.24.1",
        torch_version="2.6.0",
        vendor_commits={"transformers": "1" * 40},
    )
    k0 = ckpt_mod.build_task_checkpoint_key(**common_kw)
    assert k0["resumable"] is True

    # Editing YAML changes fingerprint
    yaml_file.write_text(
        "task: my_custom\ndoc_to_text: 'Q: {{q}}'\nprocess_results: !function my_utils.metric\n",
        encoding="utf-8",
    )
    k1 = ckpt_mod.build_task_checkpoint_key(**common_kw)
    assert k1["resumable"] is True and k1["fingerprint"] != k0["fingerprint"]

    # Editing !function Python helper changes fingerprint
    helper_py.write_text("def metric(x): return 0.5\n", encoding="utf-8")
    k2 = ckpt_mod.build_task_checkpoint_key(**common_kw)
    assert k2["resumable"] is True and k2["fingerprint"] != k1["fingerprint"]

    # Editing --include_path file changes fingerprint
    (inc_dir / "inc_task.yaml").write_text("task: inc_b\n", encoding="utf-8")
    k3 = ckpt_mod.build_task_checkpoint_key(**common_kw)
    assert k3["resumable"] is True and k3["fingerprint"] != k2["fingerprint"]

    # Unresolvable !function fails closed
    yaml_file.write_text("task: my_custom\nprocess_results: !function missing_mod.fn\n", encoding="utf-8")
    assert ckpt_mod.build_task_checkpoint_key(**common_kw)["resumable"] is False

    # Mismatched pretrained in model_args fails closed (C12)
    bad_pt = ckpt_mod.build_task_checkpoint_key(
        **{**common_kw, "task": "gsm8k", "extra_args": [], "model_args": "pretrained=org/DIFFERENT,dtype=bfloat16"},
    )
    assert bad_pt["resumable"] is False and "pretrained" in (bad_pt["reason"] or "")

    # Unpinned commercial API alias fails closed (C3, M6)
    unpinned_api = ckpt_mod.build_task_checkpoint_key(
        arm="reference",
        model_path="gpt-4o",
        resolved_revision=None,
        task="gsm8k_cot",
        limit=10,
        model_backend="openai-chat-completions",
        provider="openai",
        lm_eval_version="0.4.13",
    )
    assert unpinned_api["resumable"] is False and "unpinned" in (unpinned_api["reason"] or "")

    # JSON model_args parsing in capability_cache._split_model_args (L13)
    assert ccache._split_model_args('{"model": "gpt-4o-2024-08-06", "num_concurrent": 4}') == {
        "model": "gpt-4o-2024-08-06",
        "num_concurrent": 4,
    }


def test_sample_log_completeness_overlap_rejection_and_full_merge_provenance(tmp_path):
    # 1. Missing or truncated sample logs fail save_task_checkpoint & inspect_task_checkpoint (M4, C13)
    tdir = tmp_path / "tasks" / ckpt_mod.safe_task_dir_name("gpqa_diamond_zeroshot")
    res_file, sample_logs = _write_single_task_artifacts(
        tdir, task="gpqa_diamond_zeroshot", item_scores=[1, 0, 1, 1],
    )
    norm = {
        "lm_eval_version": "0.4.13",
        "tasks": ["gpqa_diamond_zeroshot"],
        "model": "org/base-model",
        "model_backend": "hf",
        "scores": {"gpqa_diamond_zeroshot": {"acc_norm,none": 0.75}},
        "results_file": res_file.relative_to(tdir).as_posix(),
        "sample_logs_written": sample_logs,
    }
    manifest_mod.write_json(tdir / "normalized.json", norm, ensure_ascii=False, indent=2)

    # Missing sample_logs_written list -> refused
    norm_no_logs = {k: v for k, v in norm.items() if k != "sample_logs_written"}
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint="a" * 64, conditions={"k": 1}, normalized=norm_no_logs,
    ) is None

    # Truncated sample log (2 rows instead of n-samples effective=4) -> refused!
    samp_path = tdir / sample_logs[0]
    lines = samp_path.read_text(encoding="utf-8").splitlines()
    samp_path.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gpqa_diamond_zeroshot", fingerprint="a" * 64, conditions={"k": 1}, normalized=norm,
    ) is None
    samp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Overlapping leaf task merge raises ValueError instead of silently overwriting (C10, L9)
    parent = tmp_path / "overlap_parent"
    d1 = parent / "tasks" / "t1"
    d2 = parent / "tasks" / "t2"
    r1, l1 = _write_single_task_artifacts(d1, task="gpqa_diamond_zeroshot", item_scores=[1, 1, 0, 0])
    r2, l2 = _write_single_task_artifacts(d2, task="gpqa_diamond_zeroshot", item_scores=[0, 0, 1, 1])
    raw1 = json.loads(r1.read_text(encoding="utf-8"))
    raw1["n-shot"] = {"gpqa_diamond_zeroshot": 0}
    raw1["model_source"] = "hf"
    raw1["chat_template_sha"] = "sha-ct-1"
    raw1["total_evaluation_time_seconds"] = "12.5"
    raw1["date"] = 1700000001.0
    r1.write_text(json.dumps(raw1), encoding="utf-8")
    n1 = {
        "lm_eval_version": "0.4.13", "tasks": ["gpqa_diamond_zeroshot"], "model": "org/m", "model_backend": "hf",
        "scores": raw1["results"], "results_file": r1.relative_to(d1).as_posix(), "sample_logs_written": l1,
    }
    n2 = {
        "lm_eval_version": "0.4.13", "tasks": ["gpqa_diamond_zeroshot_dup"], "model": "org/m", "model_backend": "hf",
        "scores": json.loads(r2.read_text(encoding="utf-8"))["results"],
        "results_file": r2.relative_to(d2).as_posix(), "sample_logs_written": l2,
    }
    with pytest.raises(ValueError, match="overlapping"):
        ckpt_mod.merge_task_lm_eval_outputs(parent, [("tasks/t1", n1), ("tasks/t2", n2)])

    # 3. Full metadata preservation + faithful api_failures aggregation (L3, L4, H2) + cache task_resume strip (L8)
    d3 = parent / "tasks" / "t3"
    r3, l3 = _write_single_task_artifacts(d3, task="ifeval", item_scores=[1, 0, 1, 1])
    raw3 = json.loads(r3.read_text(encoding="utf-8"))
    raw3["n-shot"] = {"ifeval": 0}
    raw3["total_evaluation_time_seconds"] = "7.5"
    raw3["date"] = 1700000020.0
    r3.write_text(json.dumps(raw3), encoding="utf-8")
    n1_api = {
        **n1,
        "api_failures": {
            "detected": True, "categories": ["rate_limit"], "counts": {"rate_limit": 2},
            "trial_api_failures": 2, "all_failed": False, "reason": None,
        },
    }
    n3_api = {
        "lm_eval_version": "0.4.13", "tasks": ["ifeval"], "model": "org/m", "model_backend": "hf",
        "scores": raw3["results"], "results_file": r3.relative_to(d3).as_posix(), "sample_logs_written": l3,
        "api_failures": {
            "detected": True, "categories": ["provider_outage"], "counts": {"provider_outage": 1},
            "trial_api_failures": 1, "all_failed": True, "reason": "zero items scored due to API provider errors",
        },
    }
    merged = ckpt_mod.merge_task_lm_eval_outputs(
        parent, [("tasks/t1", n1_api), ("tasks/t3", n3_api)],
        requested_tasks=["gpqa_diamond_zeroshot", "ifeval"],
        task_resume={"resumed": True, "resumed_tasks": ["gpqa_diamond_zeroshot"]},
    )
    assert merged["api_failures"]["detected"] is True
    assert merged["api_failures"]["all_failed"] is True  # any(), NOT all()!
    assert merged["api_failures"]["counts"] == {"rate_limit": 2, "provider_outage": 1}
    assert merged["api_failures"]["trial_api_failures"] == 3
    assert "zero items scored" in (merged["api_failures"]["reason"] or "")

    merged_raw = json.loads((parent / "lm_eval_results_merged.json").read_text(encoding="utf-8"))
    assert merged_raw["n-shot"] == {"gpqa_diamond_zeroshot": 0, "ifeval": 0}
    assert merged_raw["model_source"] == "hf"
    assert merged_raw["chat_template_sha"] == "sha-ct-1"
    assert float(merged_raw["total_evaluation_time_seconds"]) == pytest.approx(20.0)
    assert len(merged_raw["per_task_dates"]) == 2

    # save_base_cache strips run-local `task_resume` from cached normalized.json (L8)
    cache_root = tmp_path / "strip_cache"
    saved = ccache.save_base_cache(
        cache_root, fingerprint="c" * 64, conditions={"k": 1},
        base_dir=parent, base_results=merged, origin_record_id="rec1",
    )
    assert saved is not None
    cached_norm = json.loads((cache_root / ("c" * 64) / "base" / "normalized.json").read_text(encoding="utf-8"))
    assert "task_resume" not in cached_norm


def test_worker_primary_cli_parser_initial_seeding_api_diagnostics_and_sigterm(tmp_path):
    """Test primary `lm_eval._cli.run.Run`+`EvaluatorConfig.from_cli`, pre-init seeding, API errors, and SIGTERM."""
    fake_pkg = _write_fake_lm_eval_package(tmp_path / "fake_primary_site")
    lm_dir = fake_pkg / "lm_eval"
    # Add realistic `lm_eval._cli.run.Run` and `lm_eval.config.evaluate_config.EvaluatorConfig`
    (lm_dir / "_cli").mkdir(parents=True, exist_ok=True)
    (lm_dir / "_cli" / "__init__.py").write_text("", encoding="utf-8")
    (lm_dir / "_cli" / "run.py").write_text(
        "class Run:\n"
        "    def __init__(self, subparsers):\n"
        "        p = subparsers.add_parser('run')\n"
        "        p.add_argument('--model', default='hf')\n"
        "        p.add_argument('--model_args', default='')\n"
        "        p.add_argument('--tasks', default='')\n"
        "        p.add_argument('--batch_size', default='auto')\n"
        "        p.add_argument('--device', default=None)\n"
        "        p.add_argument('--limit', type=int, default=None)\n"
        "        p.add_argument('--num_fewshot', type=int, default=None)\n"
        "        p.add_argument('--gen_kwargs', default=None)\n"
        "        p.add_argument('--output_path', default=None)\n"
        "        p.add_argument('--log_samples', action='store_true')\n"
        "        p.add_argument('--apply_chat_template', action='store_true')\n"
        "        p.add_argument('--seed', default='0,1234,1234,1234')\n"
        "        p.add_argument('--use_cache', default=None)\n"
        "        p.add_argument('--wandb_args', default=None)\n",
        encoding="utf-8",
    )
    (lm_dir / "config").mkdir(parents=True, exist_ok=True)
    (lm_dir / "config" / "__init__.py").write_text("", encoding="utf-8")
    (lm_dir / "config" / "evaluate_config.py").write_text(
        "import json\n"
        "from types import SimpleNamespace\n"
        "from lm_eval.utils import simple_parse_args_string\n"
        "\n"
        "class EvaluatorConfig:\n"
        "    @classmethod\n"
        "    def from_cli(cls, ns):\n"
        "        ma = json.loads(ns.model_args) if str(ns.model_args).startswith('{') else simple_parse_args_string(ns.model_args)\n"
        "        gk = json.loads(ns.gen_kwargs) if (ns.gen_kwargs and str(ns.gen_kwargs).startswith('{')) else simple_parse_args_string(ns.gen_kwargs or '')\n"
        "        seeds = [int(x) for x in str(ns.seed).split(',')]\n"
        "        if len(seeds) == 1: seeds = seeds * 4\n"
        "        return SimpleNamespace(\n"
        "            model=ns.model, model_args=ma, tasks=[ns.tasks], num_fewshot=ns.num_fewshot,\n"
        "            batch_size=ns.batch_size, max_batch_size=None, device=ns.device, limit=ns.limit,\n"
        "            samples=None, use_cache=ns.use_cache, cache_requests={}, check_integrity=False,\n"
        "            write_out=False, log_samples=ns.log_samples, output_path=ns.output_path,\n"
        "            predict_only=False, system_instruction=None, apply_chat_template=ns.apply_chat_template,\n"
        "            fewshot_as_multiturn=ns.apply_chat_template, include_path=None, gen_kwargs=gk,\n"
        "            verbosity=None, wandb_args=ns.wandb_args, trackio_args=None,\n"
        "            hf_hub_log_args={'output_path': ns.output_path}, seed=seeds,\n"
        "            trust_remote_code=False, confirm_run_unsafe_code=False, metadata=dict(ma),\n"
        "        )\n",
        encoding="utf-8",
    )
    # Enhance FakeLM to record random.random() at init time (M1, C7) and evaluator to support API warning / sleep
    (lm_dir / "api" / "registry.py").write_text(
        "import json, os, random\n"
        "class FakeLM:\n"
        "    rank = 0\n"
        "    def __init__(self, args_obj, add_cfg):\n"
        "        self.args_obj = dict(args_obj)\n"
        "        self.add_cfg = dict(add_cfg)\n"
        "        self.batch_sizes = {}\n"
        "        seed_log = os.environ.get('FAKE_INIT_RAND_LOG')\n"
        "        if seed_log:\n"
        "            with open(seed_log, 'w', encoding='utf-8') as fh:\n"
        "                fh.write(json.dumps({'first_rand': random.random()}))\n"
        "    @classmethod\n"
        "    def create_from_arg_obj(cls, arg_obj, additional_config=None):\n"
        "        return cls(arg_obj, additional_config or {})\n"
        "    @classmethod\n"
        "    def create_from_arg_string(cls, arg_str, additional_config=None):\n"
        "        return cls({'raw': arg_str}, additional_config or {})\n"
        "def get_model(name):\n"
        "    return FakeLM\n",
        encoding="utf-8",
    )
    (lm_dir / "evaluator.py").write_text(
        "import logging, os, time\n"
        "from pathlib import Path\n"
        "logger = logging.getLogger('lm_eval.test_provider')\n"
        "def simple_evaluate(model=None, tasks=None, gen_kwargs=None, use_cache=None, **kwargs):\n"
        "    task = list(tasks)[0]\n"
        "    if os.environ.get('FAKE_SLEEP_TASK') == task:\n"
        "        marker = os.environ.get('FAKE_SLEEP_MARKER')\n"
        "        if marker:\n"
        "            Path(marker).write_text('sleeping', encoding='utf-8')\n"
        "        time.sleep(30)\n"
        "    if os.environ.get('FAKE_API_WARN_TASK') == task:\n"
        "        logger.warning('HTTP 429 Too Many Requests: rate limit exceeded during request')\n"
        "    if os.environ.get('FAKE_API_ZERO_TASK') == task:\n"
        "        logger.error('HTTP 429 Too Many Requests: rate limit exceeded')\n"
        "        return {\n"
        "            'results': {task: {}},\n"
        "            'configs': {task: {'output_type': 'generate_until', 'generation_kwargs': dict(gen_kwargs or {})}},\n"
        "            'versions': {task: 1.0},\n"
        "            'config': {'model': 'FakeLM', 'model_args': '', 'batch_sizes': [1]},\n"
        "            'samples': {},\n"
        "        }\n"
        "    return {\n"
        "        'results': {task: {'exact_match,flexible-extract': 0.75}},\n"
        "        'configs': {task: {'output_type': 'generate_until', 'generation_kwargs': dict(gen_kwargs or {})}},\n"
        "        'versions': {task: 1.0},\n"
        "        'n-samples': {task: {'original': 2, 'effective': 2}},\n"
        "        'config': {'model': 'FakeLM', 'model_args': '', 'batch_sizes': [2], 'use_cache': use_cache},\n"
        "        'samples': {\n"
        "            task: [\n"
        "                {'doc_id': 0, 'doc_hash': f'dh-{task}-0', 'filter': 'flexible-extract', 'exact_match': 1.0},\n"
        "                {'doc_id': 1, 'doc_hash': f'dh-{task}-1', 'filter': 'flexible-extract', 'exact_match': 0.5},\n"
        "            ],\n"
        "        },\n"
        "    }\n",
        encoding="utf-8",
    )

    src_root = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": f"{fake_pkg}{os.pathsep}{src_root}"}

    # 1. Verify primary CLI parser + pre-init seeding (seed=42) + use_cache forwarding!
    import random as _random
    expected_first = _random.Random(42).random()
    init_rand_log = tmp_path / "init_rand.json"
    t1_dir = tmp_path / "p_out" / "tasks" / "gsm8k_cot"
    t2_dir = tmp_path / "p_out" / "tasks" / "ifeval"
    spec = {
        "schema_version": 1,
        "model_path": "gpt-4o-2024-08-06",
        "model_backend": "openai-chat-completions",
        "model_args": '{"model": "gpt-4o-2024-08-06"}',
        "effective_model_args": '{"model": "gpt-4o-2024-08-06"}',
        "batch_size": "auto",
        "device": None,
        "limit": 2,
        "num_fewshot": None,
        "revision": None,
        "visible_card": None,
        "apply_chat_template": True,
        "chat_template_kwargs": None,
        "reasoning_effort": None,
        "system_instruction": None,
        "eval_profile": None,
        "thinking_mode": None,
        "provider": "openai",
        "trust_remote_code": False,
        "requested_cap": 1024,
        "vllm_determinism": None,
        "lm_eval_version": "0.4.13",
        "lm_eval_base_argv": [
            "--model", "openai-chat-completions",
            "--model_args", '{"model": "gpt-4o-2024-08-06"}',
            "--batch_size", "auto",
            "--apply_chat_template",
            "--gen_kwargs", '{"max_gen_toks": 1024}',
            "--seed", "42",
            "--use_cache", "/tmp/lmeval_cache_test",
            "--limit", "2",
        ],
        "tasks": [
            {"task": "gsm8k_cot", "task_dir": str(t1_dir), "fingerprint": "1" * 64, "conditions": {"t": 1}},
            {"task": "ifeval", "task_dir": str(t2_dir), "fingerprint": "2" * 64, "conditions": {"t": 2}},
        ],
    }
    spec_path = tmp_path / "primary_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    # Partial API warning (429) on task 1: detected=True recorded, NO task_checkpoint.json committed!
    proc = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_INIT_RAND_LOG": str(init_rand_log), "FAKE_API_WARN_TASK": "gsm8k_cot"},
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(init_rand_log.read_text(encoding="utf-8"))["first_rand"] == pytest.approx(expected_first)
    n1 = json.loads((t1_dir / "normalized.json").read_text(encoding="utf-8"))
    assert n1["api_failures"]["detected"] is True and "rate_limit" in n1["api_failures"]["categories"]
    assert not (t1_dir / ckpt_mod.TASK_CHECKPOINT_FILE).exists(), "degraded API task must NOT be checkpointed"
    assert (t2_dir / ckpt_mod.TASK_CHECKPOINT_FILE).is_file(), "clean task 2 MUST be checkpointed"
    raw2 = json.loads((t2_dir / json.loads((t2_dir / "normalized.json").read_text())["results_file"]).read_text())
    assert raw2["config"]["use_cache"] == "/tmp/lmeval_cache_test"

    # Zero scored items + 429 API error -> worker fails with RuntimeError BEFORE checkpointing!
    proc_zero = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        capture_output=True, text=True, check=False,
        env={**env, "FAKE_API_ZERO_TASK": "ifeval"},
    )
    assert proc_zero.returncode != 0
    assert not (t2_dir / ckpt_mod.TASK_CHECKPOINT_FILE).exists()

    # Unsupported --wandb_args fails explicitly rather than being silently ignored (C8)
    bad_spec = {**spec, "lm_eval_base_argv": [*spec["lm_eval_base_argv"], "--wandb_args", "project=test"]}
    bad_spec_path = tmp_path / "wandb_spec.json"
    bad_spec_path.write_text(json.dumps(bad_spec), encoding="utf-8")
    proc_wb = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(bad_spec_path)],
        capture_output=True, text=True, check=False, env=env,
    )
    assert proc_wb.returncode != 0 and "wandb_args" in proc_wb.stderr

    # Real SIGTERM during task 2: task 1 stays committed, task 2 leaves NO checkpoint!
    import signal as _signal
    import time as _time

    marker = tmp_path / "sleep_marker.txt"
    sig_proc = subprocess.Popen(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**env, "FAKE_SLEEP_TASK": "ifeval", "FAKE_SLEEP_MARKER": str(marker)},
    )
    deadline = _time.monotonic() + 10.0
    while not marker.exists() and _time.monotonic() < deadline:
        _time.sleep(0.05)
    assert marker.exists(), "worker did not reach task 2 in time"
    sig_proc.send_signal(_signal.SIGTERM)
    sig_proc.wait(timeout=10)
    assert sig_proc.returncode != 0
    assert (t1_dir / ckpt_mod.TASK_CHECKPOINT_FILE).is_file()
    assert not (t2_dir / ckpt_mod.TASK_CHECKPOINT_FILE).exists()


def test_exclusive_arm_lock_rejects_concurrent_run(tmp_path, monkeypatch):
    """Holding the exclusive arm lock in another process fails closed on a concurrent run_lm_eval (M3, C6)."""
    import time as _time

    _patch_env_versions(monkeypatch)
    out_dir = tmp_path / "locked_arm"
    marker = tmp_path / "lock_held.txt"
    src_root = Path(__file__).resolve().parents[1] / "src"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import time\n"
                "from pathlib import Path\n"
                "from ablator.evaluate.capability_checkpoints import lock_capability_arm_dir\n"
                f"with lock_capability_arm_dir(Path({str(out_dir)!r})):\n"
                f"    Path({str(marker)!r}).write_text('held', encoding='utf-8')\n"
                "    time.sleep(30)\n"
            ),
        ],
        env={**os.environ, "PYTHONPATH": str(src_root)},
    )
    try:
        deadline = _time.monotonic() + 10.0
        while not marker.exists() and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert marker.exists(), "lock holder process did not acquire lock in time"
        with pytest.raises(RuntimeError, match="already active"):
            cap_mod.run_lm_eval(
                "org/base-model",
                out_dir,
                tasks=["gsm8k"],
                revision=REV_A,
                task_checkpoints=True,
                resume=True,
                arm="base",
                resolved_revision=REV_A,
            )
    finally:
        holder.terminate()
        holder.wait(timeout=10)


def test_resumed_dataset_drift_recomputes_stale_arm_and_no_base_cache(tmp_path, monkeypatch):
    """Dataset drift between a resumed checkpoint and the opposite arm triggers fresh recomputation (H1, C2)."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run_dir = _make_run_dir(tmp_path, "cand_drift")

    # Day 1 (--no-base-cache): base completes both tasks on ds-v1; edited crashes on gpqa_diamond_zeroshot!
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(
            events, fail_on={("edited", "gpqa_diamond_zeroshot")}, dataset_version="ds-v1",
        ),
    )
    with pytest.raises(RuntimeError, match="simulated crash on edited:gpqa_diamond_zeroshot"):
        cli.main([
            "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
            "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
            "--limit", "10", "--no-base-cache",
        ])

    # Day 5: dataset updated to ds-v2! --resume initially reuses base (ds-v1) and edited mmlu_pro (ds-v1)
    # while running edited gpqa (ds-v2) -> dataset_signatures_match detects drift and re-measures BOTH arms fresh!
    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, dataset_version="ds-v2"),
    )
    rc = cli.main([
        "capability", "--model", "org/base-model", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu_pro,gpqa_diamond_zeroshot",
        "--limit", "10", "--no-base-cache", "--resume",
    ])
    assert rc == 0
    # 1st event: edited resumed gpqa; then drift detected -> BOTH base and edited re-measured fresh on ds-v2!
    assert ("base", ["mmlu_pro", "gpqa_diamond_zeroshot"]) in [(e["arm"], e["tasks"]) for e in events]
    assert ("edited", ["mmlu_pro", "gpqa_diamond_zeroshot"]) in [(e["arm"], e["tasks"]) for e in events]


def test_reference_rejects_unpinned_resume_and_per_task_response_model_drift(tmp_path, monkeypatch):
    """Unpinned API alias is refused with --resume, and per-task response_model drift fails closed (C3, M6)."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run_dir = _make_run_dir(tmp_path, "cand_ref_guard")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-1234567890")

    # 1. Mutable alias + --allow-unpinned-model + --resume -> INPUT ERROR (exit 2)
    rc_unpinned = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o",
        "--allow-unpinned-model", "--resume",
        "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10",
    ])
    assert rc_unpinned == 2

    # 2. Task 1 returns gpt-4o-2024-08-06, crashes on task 2; on resume task 2 returns gpt-4o-2024-11-20 -> exit 1!
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(
            events, fail_on={("reference", "ifeval")}, response_model="gpt-4o-2024-08-06",
        ),
    )
    assert cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10", "--resume",
    ]) == 1

    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, response_model="gpt-4o-2024-11-20"),
    )
    rc_drift = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10", "--resume",
    ])
    assert rc_drift == 1
    ev = manifest_mod.load(run_dir)["events"][-1]
    assert ev["status"] == "error" and "drifted" in ev["details"]["error"]


def test_hub_card_and_report_exclude_nested_task_checkpoints_and_spec_files(tmp_path):
    """Per-task checkpoints under thinking_off/, stage1_*/, limit_*/ and dot-files never leak to Hub or report (L1, L2)."""
    from ablator import hub_card, report

    run_dir = _make_run_dir(tmp_path, "cand_hygiene")
    eval_cap = run_dir / "eval" / "capability"
    for rel_path in (
        "base/normalized.json",
        "base/lm_eval_results_merged.json",
        "base/tasks/gsm8k__aaa/task_checkpoint.json",
        "base/tasks/gsm8k__aaa/normalized.json",
        "base/limit_10_0/tasks/gsm8k__aaa/task_checkpoint.json",
        "base/.lm_eval_worker_spec.123.json",
        "thinking_off/base/tasks/gsm8k__aaa/task_checkpoint.json",
        "stage1_likelihood/base/tasks/mmlu__bbb/normalized.json",
        "capability.json",
    ):
        p = eval_cap / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            {"results_file": "lm_eval_results_merged.json", "scores": {"gsm8k": {"exact_match": 0.8}}}
            if p.name == "normalized.json"
            else {"schema_version": 1, "tasks": ["gsm8k"]}
        )
        p.write_text(json.dumps(payload), encoding="utf-8")

    staged_rels = [rel for _, rel in hub_card.eval_records(run_dir)]
    assert not any("task_checkpoint" in r or "/tasks/" in r or ".lm_eval_worker_spec" in r for r in staged_rels)
    assert "reports/eval/capability/base/normalized.json" in staged_rels
    assert "reports/eval/capability/base/lm_eval_results_merged.json" in staged_rels

    evals = report.load_eval_results(run_dir)
    assert not any("tasks" in k or "task_checkpoint" in k or ".lm_eval_worker_spec" in k for k in evals)


def test_reasoning_efforts_resume_and_retention_guard_with_resume(tmp_path, monkeypatch):
    """--reasoning-efforts resumes cleanly across effort levels, and retention guard still protects cited records (L14)."""
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    repo_root = tmp_path / "cited_repo"
    reports_dir = repo_root / "reports"
    reports_dir.mkdir(parents=True)
    run_dir = _make_run_dir(repo_root / "runs", "cand_efforts", model="Qwen/Qwen4-35B-A3B")
    cache_dir = tmp_path / "eff_cache"

    # Interrupt during `high` effort edited `ifeval` (after `low` finished and `high` gsm8k_cot finished)
    events: list[dict[str, Any]] = []
    real_sim = _make_dual_mode_subprocess_sim(events)
    edited_seen = {"n": 0}

    def fail_second_effort(cmd, **kw):
        cmd_list = [str(c) for c in cmd]
        if "ablator.evaluate.lm_eval_worker" in cmd_list:
            spec = json.loads(Path(cmd_list[cmd_list.index("--spec") + 1]).read_text(encoding="utf-8"))
            if "artifacts" in str(spec.get("model_path") or ""):
                edited_seen["n"] += 1
                if edited_seen["n"] == 2:
                    return _make_dual_mode_subprocess_sim(events, fail_on={("edited", "ifeval")})(cmd, **kw)
        return real_sim(cmd, **kw)

    monkeypatch.setattr(cap_mod.subprocess, "run", fail_second_effort)
    with pytest.raises(RuntimeError, match="simulated crash on edited:ifeval"):
        cli.main([
            "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run_dir),
            "--config-root", str(cfg_root), "--tasks", "gsm8k_cot,ifeval",
            "--reasoning-efforts", "low,high", "--limit", "10", "--base-cache-dir", str(cache_dir),
        ])

    # Resume -> effort=low launches 0 subprocesses, effort=high base launches 0, effort=high edited runs ONLY ifeval!
    events.clear()
    monkeypatch.setattr(cap_mod.subprocess, "run", _make_dual_mode_subprocess_sim(events))
    assert cli.main([
        "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "gsm8k_cot,ifeval",
        "--reasoning-efforts", "low,high", "--limit", "10", "--base-cache-dir", str(cache_dir), "--resume",
    ]) == 0
    assert [(e["arm"], e["tasks"]) for e in events] == [("edited", ["ifeval"])]
    sweep = json.loads((run_dir / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert sweep["task_resume"]["resumed"] is True
    assert sweep["by_effort"]["high"]["task_resume"]["edited_resumed_tasks"] == ["gsm8k_cot"]

    # Retention guard: a committed report citing runs/cand_efforts MUST still block --resume without --overwrite-cited
    cap_mod._ORIG_SUBPROCESS_RUN(["git", "init", str(repo_root)], check=True, capture_output=True)
    cap_mod._ORIG_SUBPROCESS_RUN(
        ["git", "-C", str(repo_root), "config", "user.email", "test@example.com"], check=True, capture_output=True,
    )
    cap_mod._ORIG_SUBPROCESS_RUN(
        ["git", "-C", str(repo_root), "config", "user.name", "Test"], check=True, capture_output=True,
    )
    (reports_dir / "study.md").write_text(
        "Cites `runs/cand_efforts` (`eval/capability/capability_by_effort.json`).\n",
        encoding="utf-8",
    )
    cap_mod._ORIG_SUBPROCESS_RUN(["git", "-C", str(repo_root), "add", "reports/study.md"], check=True, capture_output=True)
    cap_mod._ORIG_SUBPROCESS_RUN(
        ["git", "-C", str(repo_root), "commit", "-m", "commit report"], check=True, capture_output=True,
    )
    rc_refused = cli.main([
        "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "gsm8k_cot,ifeval",
        "--reasoning-efforts", "low,high", "--limit", "10", "--base-cache-dir", str(cache_dir),
        "--reports-dir", str(reports_dir), "--resume",
    ])
    assert rc_refused == 1
    # Explicit --overwrite-cited --resume succeeds with 0 subprocesses (all checkpoints verified)!
    events.clear()
    rc_allowed = cli.main([
        "capability", "--model", "Qwen/Qwen4-35B-A3B", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "gsm8k_cot,ifeval",
        "--reasoning-efforts", "low,high", "--limit", "10", "--base-cache-dir", str(cache_dir),
        "--reports-dir", str(reports_dir), "--overwrite-cited", "--resume",
    ])
    assert rc_allowed == 0 and events == []


# -- 5. Round 2 review regressions (C-1, H-1, M-3, M-4, R2-1, R2-3, R2-4) ------


def test_multifilter_sample_logs_pass_and_truncated_filter_fails(tmp_path):
    """Multi-filter tasks (e.g. gsm8k strict-match + flexible-extract) write 2x rows for effective docs (C-1)."""
    tdir = tmp_path / "tasks" / ckpt_mod.safe_task_dir_name("gsm8k")
    sub = tdir / "model_out"
    sub.mkdir(parents=True)
    stamp = "2026-12-28T14-00-00.000000"
    res_file = sub / f"lm_eval_results_{stamp}.json"
    res_payload = {
        "results": {"gsm8k": {"exact_match,strict-match": 0.67, "exact_match,flexible-extract": 0.67}},
        "configs": {"gsm8k": {"output_type": "generate_until", "generation_kwargs": {"max_gen_toks": 1024}}},
        "task_hashes": {"gsm8k": "th-gsm8k-multi"},
        "versions": {"gsm8k": 3.0},
        "n-samples": {"gsm8k": {"original": 3, "effective": 3}},
    }
    res_file.write_text(json.dumps(res_payload), encoding="utf-8")

    # 2 filters x 3 docs = 6 rows (NOT 3 rows!) -> MUST succeed!
    rows = []
    for filt in ("strict-match", "flexible-extract"):
        for doc_id in range(3):
            rows.append(json.dumps({
                "doc_id": doc_id,
                "doc_hash": f"dh-{doc_id}",
                "filter": filt,
                "exact_match": 1.0 if doc_id < 2 else 0.0,
            }))
    samp_file = sub / f"samples_gsm8k_{stamp}.jsonl"
    samp_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    norm = {
        "lm_eval_version": "0.4.13",
        "tasks": ["gsm8k"],
        "model": "org/base-model",
        "model_backend": "hf",
        "scores": res_payload["results"],
        "results_file": res_file.relative_to(tdir).as_posix(),
        "sample_logs_written": [samp_file.relative_to(tdir).as_posix()],
    }
    manifest_mod.write_json(tdir / "normalized.json", norm, ensure_ascii=False, indent=2)

    saved = ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    )
    assert saved is not None and saved["status"] == "completed"
    entry, loaded, err = ckpt_mod.inspect_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"},
    )
    assert entry is not None and loaded == norm and err is None

    # Truncating flexible-extract to 2 of 3 docs (5 rows total) MUST fail closed!
    samp_file.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    ) is None

    # Completely omitting the declared `flexible-extract` filter (only 3 `strict-match` rows) MUST fail closed (Codex R3)!
    samp_file.write_text("\n".join(rows[:3]) + "\n", encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    ) is None

    # Even when `n-samples` metadata is empty/absent, missing a declared filter or 0-byte sample log MUST fail closed!
    res_payload_no_ns = {**res_payload, "n-samples": {}}
    res_file.write_text(json.dumps(res_payload_no_ns), encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    ) is None
    samp_file.write_text("", encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    ) is None

    # Disjoint/mismatched doc_id sets across filters ({0,1} vs {0,2} with effective=2) and unhashable doc_id MUST fail closed!
    res_file.write_text(json.dumps({**res_payload, "n-samples": {"gsm8k": {"original": 2, "effective": 2}}}), encoding="utf-8")
    disjoint_rows = [
        json.dumps({"doc_id": 0, "doc_hash": "d0", "filter": "strict-match", "exact_match": 1.0}),
        json.dumps({"doc_id": 1, "doc_hash": "d1", "filter": "strict-match", "exact_match": 1.0}),
        json.dumps({"doc_id": 0, "doc_hash": "d0", "filter": "flexible-extract", "exact_match": 1.0}),
        json.dumps({"doc_id": 2, "doc_hash": "d2", "filter": "flexible-extract", "exact_match": 1.0}),
    ]
    samp_file.write_text("\n".join(disjoint_rows) + "\n", encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    ) is None

    samp_file.write_text(json.dumps({"doc_id": [0], "doc_hash": "d0", "filter": "strict-match"}) + "\n", encoding="utf-8")
    assert ckpt_mod.save_task_checkpoint(
        tdir, task="gsm8k", fingerprint="a" * 64, conditions={"task": "gsm8k"}, normalized=norm,
    ) is None


def test_worker_captures_non_propagating_lm_eval_logger_after_setup_logging(tmp_path):
    """Real lm_eval.utils.setup_logging sets propagate=False on `lm_eval` logger; worker MUST still catch 429s (H-1)."""
    fake_pkg = _write_fake_lm_eval_package(tmp_path / "fake_log_site")
    lm_dir = fake_pkg / "lm_eval"
    (lm_dir / "utils.py").write_text(
        "import logging\n"
        "def simple_parse_args_string(s):\n"
        "    out = {}\n"
        "    for part in str(s or '').split(','):\n"
        "        if '=' in part:\n"
        "            k, v = part.split('=', 1)\n"
        "            out[k.strip()] = v.strip()\n"
        "    return out\n"
        "def setup_logging(verbosity=logging.INFO):\n"
        "    lg = logging.getLogger('lm_eval')\n"
        "    lg.setLevel(verbosity)\n"
        "    lg.addHandler(logging.StreamHandler())\n"
        "    lg.propagate = False\n",
        encoding="utf-8",
    )
    (lm_dir / "evaluator.py").write_text(
        "import logging\n"
        "api_log = logging.getLogger('lm_eval.models.api_models')\n"
        "def simple_evaluate(model=None, tasks=None, gen_kwargs=None, **kwargs):\n"
        "    task = list(tasks)[0]\n"
        "    api_log.warning('API request failed! Status code: 429 Too Many Requests')\n"
        "    return {\n"
        "        'results': {task: {'exact_match,flexible-extract': 0.5}},\n"
        "        'configs': {task: {'output_type': 'generate_until', 'generation_kwargs': dict(gen_kwargs or {})}},\n"
        "        'versions': {task: 1.0},\n"
        "        'n-samples': {task: {'original': 2, 'effective': 2}},\n"
        "        'config': {'model': 'FakeLM', 'model_args': '', 'batch_sizes': [2]},\n"
        "        'samples': {\n"
        "            task: [\n"
        "                {'doc_id': 0, 'doc_hash': f'dh-{task}-0', 'filter': 'flexible-extract', 'exact_match': 1.0},\n"
        "                {'doc_id': 1, 'doc_hash': f'dh-{task}-1', 'filter': 'flexible-extract', 'exact_match': 0.0},\n"
        "            ],\n"
        "        },\n"
        "    }\n",
        encoding="utf-8",
    )
    src_root = Path(__file__).resolve().parents[1] / "src"
    t1_dir = tmp_path / "out" / "tasks" / "gsm8k_cot"
    t2_dir = tmp_path / "out" / "tasks" / "ifeval"
    spec = {
        "schema_version": 1,
        "model_path": "gpt-4o-2024-08-06",
        "model_backend": "openai-chat-completions",
        "model_args": '{"model": "gpt-4o-2024-08-06"}',
        "effective_model_args": '{"model": "gpt-4o-2024-08-06"}',
        "batch_size": "auto",
        "device": None,
        "limit": 2,
        "num_fewshot": None,
        "revision": None,
        "visible_card": None,
        "apply_chat_template": True,
        "chat_template_kwargs": None,
        "reasoning_effort": None,
        "system_instruction": None,
        "eval_profile": None,
        "thinking_mode": None,
        "provider": "openai",
        "trust_remote_code": False,
        "requested_cap": 1024,
        "vllm_determinism": None,
        "lm_eval_version": "0.4.13",
        "lm_eval_base_argv": [
            "--model", "openai-chat-completions",
            "--model_args", '{"model": "gpt-4o-2024-08-06"}',
            "--batch_size", "auto",
            "--apply_chat_template",
            "--gen_kwargs", '{"max_gen_toks": 1024}',
            "--limit", "2",
        ],
        "tasks": [
            {"task": "gsm8k_cot", "task_dir": str(t1_dir), "fingerprint": "1" * 64, "conditions": {"t": 1}},
            {"task": "ifeval", "task_dir": str(t2_dir), "fingerprint": "2" * 64, "conditions": {"t": 2}},
        ],
    }
    spec_path = tmp_path / "nonprop_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)],
        capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": f"{fake_pkg}{os.pathsep}{src_root}"},
    )
    assert proc.returncode == 0, proc.stderr
    n1 = json.loads((t1_dir / "normalized.json").read_text(encoding="utf-8"))
    assert n1["api_failures"]["detected"] is True
    assert "rate_limit" in n1["api_failures"]["categories"]
    assert not (t1_dir / ckpt_mod.TASK_CHECKPOINT_FILE).exists()


def test_custom_yaml_recursive_include_base_cache_exclusion_and_missing_response_model(tmp_path, monkeypatch):
    """YAML `include:` inheritance is fingerprinted, custom tasks bypass base cache, missing response_model fails (M-4, R2-1/3/4)."""
    # 1. Recursive extensionless YAML `include:` fingerprinting
    tdir = tmp_path / "yaml_inc"
    tdir.mkdir()
    tmpl = tdir / "_base_template_yaml"
    tmpl.write_text("doc_to_target: answer_v1\n", encoding="utf-8")
    task_yaml = tdir / "my_eval.yaml"
    task_yaml.write_text("include: _base_template_yaml\ntask: my_eval\n", encoding="utf-8")

    kw = dict(
        arm="base",
        model_path="org/base-model",
        resolved_revision=REV_A,
        task=str(task_yaml),
        limit=10,
        gen_kwargs="max_gen_toks=512",
        model_backend="hf",
        model_args="pretrained=org/base-model,dtype=bfloat16",
        lm_eval_version="0.4.13",
        transformers_version="5.24.1",
        torch_version="2.6.0",
        vendor_commits={"transformers": "1" * 40},
    )
    k1 = ckpt_mod.build_task_checkpoint_key(**kw)
    assert k1["resumable"] is True
    # Editing the extensionless included template MUST change the fingerprint!
    tmpl.write_text("doc_to_target: answer_v2\n", encoding="utf-8")
    k2 = ckpt_mod.build_task_checkpoint_key(**kw)
    assert k2["resumable"] is True and k2["fingerprint"] != k1["fingerprint"]

    # 2. Custom YAML task and --include_path are excluded from shared base cache (R2-1, M-4)
    bc_yaml = ccache.build_base_cache_key(
        model="org/base-model", resolved_revision=REV_A, tasks=[str(task_yaml)], limit=10,
        lm_eval_version="0.4.13", transformers_version="5.24.1", torch_version="2.6.0",
    )
    assert bc_yaml["cacheable"] is False
    bc_inc = ccache.build_base_cache_key(
        model="org/base-model", resolved_revision=REV_A, tasks=["gsm8k"], limit=10,
        extra_args=["--include_path", str(tdir)],
        lm_eval_version="0.4.13", transformers_version="5.24.1", torch_version="2.6.0",
    )
    assert bc_inc["cacheable"] is False

    # 3. Missing response_model on one task of a multi-task resumed reference fails closed (R2-4)
    _patch_env_versions(monkeypatch)
    cfg_root = _make_eval_config(tmp_path)
    run_dir = _make_run_dir(tmp_path, "cand_ref_missing_rm")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-1234567890")
    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(
            events, fail_on={("reference", "ifeval")}, response_model="gpt-4o-2024-08-06",
        ),
    )
    assert cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10", "--resume",
    ]) == 1

    # On resume, task 2 omits response_model -> MUST fail closed (exit 1)!
    events.clear()
    monkeypatch.setattr(
        cap_mod.subprocess, "run",
        _make_dual_mode_subprocess_sim(events, response_model=None),
    )
    rc_missing = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--tasks", "gsm8k_cot,ifeval", "--limit", "10", "--resume",
    ])
    assert rc_missing == 1
    ev = manifest_mod.load(run_dir)["events"][-1]
    assert ev["status"] == "error" and "missing" in ev["details"]["error"]


def test_run_lm_eval_per_task_base_cache_fallback_hashes_resolved_context(tmp_path, monkeypatch):
    """Issue #1515 (Defect 5c): per-task base-cache fallback hashes resolved effective chat_template_kwargs /
    reasoning_effort / system_instruction / apply_chat_template instead of unresolved raw args."""
    from ablator.chat_template import use_chat_template_kwargs

    _patch_env_versions(monkeypatch)
    cache_dir = tmp_path / "fallback_cache"
    seed_dir = tmp_path / "seed_task"
    seed_dir.mkdir(parents=True)

    # Seed a cached single-task entry for `mmlu_pro` with enable_thinking=True.
    seed_res_name = "lm_eval_results_2026-12-28T00-00-00.json"
    (seed_dir / seed_res_name).write_text(
        json.dumps({
            "results": {"mmlu_pro": {"exact_match,custom-extract": 0.72}},
            "configs": {"mmlu_pro": {"output_type": "generate_until"}},
            "task_hashes": {"mmlu_pro": "hash-mmlu_pro"},
        }),
        encoding="utf-8",
    )
    seed_norm = {
        "lm_eval_version": "0.4.13",
        "tasks": ["mmlu_pro"],
        "model": "org/base-model",
        "model_backend": "hf",
        "prompt_format": "chat_template",
        "scores": {"mmlu_pro": {"exact_match,custom-extract": 0.72}},
        "results_file": seed_res_name,
        "sample_logs_written": [],
    }
    (seed_dir / "normalized.json").write_text(json.dumps(seed_norm), encoding="utf-8")

    key_on = ccache.build_base_cache_key(
        model="org/base-model",
        resolved_revision=REV_A,
        tasks=["mmlu_pro"],
        limit=10,
        gen_kwargs="max_new_tokens=1024",
        batch_size="auto",
        model_backend="hf",
        apply_chat_template=True,
        chat_template_kwargs={"enable_thinking": True},
        extra_args=["--gen_kwargs", "max_new_tokens=1024"],
        lm_eval_version="0.4.13",
    )
    assert key_on["cacheable"] is True
    assert ccache.save_base_cache(
        cache_dir,
        fingerprint=key_on["fingerprint"],
        conditions=key_on["conditions"],
        base_dir=seed_dir,
        base_results=seed_norm,
        origin_record_id="rec_seed_on",
        origin_run_dir=tmp_path,
    ) is not None

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(cap_mod.subprocess, "run", _make_dual_mode_subprocess_sim(events))

    # 1. Under active use_chat_template_kwargs(enable_thinking=True) with base_cache_key_kwargs=None,
    # fallback MUST hit cached `mmlu_pro` and run ONLY `gsm8k_cot`.
    tr_hit: dict[str, Any] = {}
    with use_chat_template_kwargs({"enable_thinking": True}):
        cap_mod.run_lm_eval(
            "org/base-model",
            tmp_path / "out_hit",
            tasks=["mmlu_pro", "gsm8k_cot"],
            limit=10,
            extra_args=["--gen_kwargs", "max_new_tokens=1024"],
            revision=REV_A,
            task_checkpoints=True,
            arm="base",
            resolved_revision=REV_A,
            base_cache_root=cache_dir,
            per_task_base_cache=True,
            base_cache_key_kwargs=None,
            task_resume_out=tr_hit,
        )
    assert tr_hit["per_task_base_cache_hits"] == ["mmlu_pro"]
    assert tr_hit["computed_tasks"] == ["gsm8k_cot"]

    # 2. Under active use_chat_template_kwargs(enable_thinking=False), fallback MUST NOT falsely hit
    # the enable_thinking=True cache entry!
    tr_miss: dict[str, Any] = {}
    events.clear()
    with use_chat_template_kwargs({"enable_thinking": False}):
        cap_mod.run_lm_eval(
            "org/base-model",
            tmp_path / "out_miss",
            tasks=["mmlu_pro", "gsm8k_cot"],
            limit=10,
            extra_args=["--gen_kwargs", "max_new_tokens=1024"],
            revision=REV_A,
            task_checkpoints=True,
            arm="base",
            resolved_revision=REV_A,
            base_cache_root=cache_dir,
            per_task_base_cache=True,
            base_cache_key_kwargs=None,
            task_resume_out=tr_miss,
        )
    assert tr_miss["per_task_base_cache_hits"] == []
    assert tr_miss["computed_tasks"] == ["mmlu_pro", "gsm8k_cot"]
