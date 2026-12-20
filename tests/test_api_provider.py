"""Unit and CLI integration tests for OpenAI / Anthropic API reference evaluation (issue #914)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ablator import api_provider, cli, hub_card, manifest as manifest_mod, publish, report
from ablator.evaluate import capability as capability_mod


# -- 1. Provider resolution, pinned model IDs, and API key hygiene ----------------


def test_resolve_provider_and_out_of_scope_refusals():
    oa = api_provider.resolve_provider("openai")
    assert oa["name"] == "openai"
    assert oa["env_var"] == "OPENAI_API_KEY"
    assert oa["selected_lm_eval_backend"] == "openai-chat-completions"

    an = api_provider.resolve_provider(None, backend="anthropic-chat-completions")
    assert an["name"] == "anthropic"
    assert an["selected_lm_eval_backend"] == "anthropic-chat-completions"

    with pytest.raises(ValueError, match="conflicts with --backend"):
        api_provider.resolve_provider("openai", backend="anthropic-chat")

    for unsupported in ("azure", "vertex", "bedrock"):
        with pytest.raises(ValueError, match="out of scope"):
            api_provider.resolve_provider(unsupported)

    # Custom base_url appends the path matching the selected backend (not always /chat/completions!)
    ma_comp = api_provider.build_lm_eval_provider_model_args(
        "openai", "babbage-002", backend="openai-completions", base_url="https://proxy.example.test/v1",
    )
    assert ma_comp["base_url"] == "https://proxy.example.test/v1/completions"
    ma_chat = api_provider.build_lm_eval_provider_model_args(
        "openai", "gpt-4o-2024-11-20", backend="openai-chat-completions", base_url="https://proxy.example.test/v1",
    )
    assert ma_chat["base_url"] == "https://proxy.example.test/v1/chat/completions"
    ma_ant = api_provider.build_lm_eval_provider_model_args(
        "anthropic", "claude-sonnet-4-20250514", backend="anthropic-chat", base_url="https://proxy.example.test/v1",
    )
    assert ma_ant["base_url"] == "https://proxy.example.test/v1/messages"
    # anthropic-completions forwards unknown kwargs into client.completions.create, so num_concurrent is omitted
    ma_ant_comp = api_provider.build_lm_eval_provider_model_args(
        "anthropic", "claude-2.1", backend="anthropic-completions", max_concurrent=4,
    )
    assert ma_ant_comp == {"model": "claude-2.1"}
    with pytest.raises(ValueError, match="does not support custom --api-base-url"):
        api_provider.build_lm_eval_provider_model_args(
            "anthropic", "claude-2.1", backend="anthropic-completions", base_url="https://proxy.example.test/v1",
        )


def test_validate_pinned_model_id():
    assert api_provider.validate_pinned_model_id("gpt-4o-2024-11-20")["pinned"] is True
    assert api_provider.validate_pinned_model_id("o3-mini-2025-01-31")["pinned"] is True
    assert api_provider.validate_pinned_model_id("claude-sonnet-4-20250514")["pinned"] is True
    assert api_provider.validate_pinned_model_id("gpt-4-0613")["pinned"] is True

    for floating in ("gpt-4o", "claude-3-5-sonnet-latest", "o3", "gpt-5-preview"):
        with pytest.raises(ValueError, match="dated snapshot"):
            api_provider.validate_pinned_model_id(floating)
        allowed = api_provider.validate_pinned_model_id(floating, allow_unpinned=True)
        assert allowed["pinned"] is False


def test_api_key_requirement_and_zero_secret_guard():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        api_provider.require_provider_api_key("openai", environ={})
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        api_provider.require_provider_api_key("anthropic", environ={"OPENAI_API_KEY": "sk-testsecretvalue12345"})

    fake_oa = "sk-proj-testvalue9999999999"
    fake_an = "sk-ant-api03-testvalue888888"
    env_oa, read_oa = api_provider.build_provider_subprocess_env(
        "openai", harness="lm_eval", environ={"OPENAI_API_KEY": fake_oa},
    )
    assert env_oa["OPENAI_API_KEY"] == fake_oa
    assert fake_oa not in read_oa

    env_an_es, read_an_es = api_provider.build_provider_subprocess_env(
        "anthropic", harness="evalscope", environ={"ANTHROPIC_API_KEY": fake_an},
    )
    assert env_an_es["ANTHROPIC_API_KEY"] == fake_an
    assert env_an_es["OPENAI_API_KEY"] == fake_an
    assert fake_an not in read_an_es

    # Anthropic + evalscope with an LLM judge MUST be refused so judge OPENAI_API_KEY is never clobbered
    # and ANTHROPIC_API_KEY is never forwarded to the judge endpoint (issue #914).
    with pytest.raises(RuntimeError, match="cannot isolate ANTHROPIC_API_KEY"):
        api_provider.build_provider_subprocess_env(
            "anthropic",
            harness="evalscope",
            environ={"ANTHROPIC_API_KEY": fake_an, "OPENAI_API_KEY": fake_oa},
            has_judge=True,
        )

    # Leak detection catches both exact env secrets and generic sk-/sk-ant- tokens
    with pytest.raises(RuntimeError, match="API key leaked"):
        api_provider.assert_no_secrets_in_record({"nested": {"x": f"Bearer {fake_oa}"}}, environ={"OPENAI_API_KEY": fake_oa})
    with pytest.raises(RuntimeError, match="secret token pattern"):
        api_provider.assert_no_secrets_in_record({"cmd": ["--api-key", "sk-ant-1234567890abcdef"]}, environ={})
    api_provider.assert_no_secrets_in_record({"provider": "openai", "read_as": read_oa}, environ={"OPENAI_API_KEY": fake_oa})


# -- 2. Loglikelihood partitioning, sampling normalization, API failure taxonomy --


def test_partition_api_tasks_excludes_loglikelihood_on_chat_backends():
    runnable, excluded = api_provider.partition_api_tasks(
        ["mmlu", "gpqa_diamond_zeroshot", "mmlu_pro", "gsm8k_cot", "ifeval", "leaderboard_mmlu_pro"],
        "openai-chat-completions",
    )
    assert runnable == ["mmlu_pro", "gsm8k_cot", "ifeval"]
    assert [e["task"] for e in excluded] == ["mmlu", "gpqa_diamond_zeroshot", "leaderboard_mmlu_pro"]
    assert all("loglikelihood" in e["reason"] for e in excluded)

    # babbage-002 on openai-completions allows loglikelihood; modern model does not
    r_old, e_old = api_provider.partition_api_tasks(["mmlu"], "openai-completions", model_id="babbage-002")
    assert r_old == ["mmlu"] and e_old == []
    r_new, e_new = api_provider.partition_api_tasks(["mmlu"], "openai-completions", model_id="gpt-4o-2024-11-20")
    assert r_new == [] and [e["task"] for e in e_new] == ["mmlu"]


def test_normalize_api_gen_kwargs_and_provider_fixed_temperature():
    eff = api_provider.provider_reasoning_effort_spec("openai", "high")
    gen_dict, rec = api_provider.normalize_api_gen_kwargs(
        "max_new_tokens=1024 temperature=0.0 top_p=0.95",
        "openai",
        model_id="o3-mini-2025-01-31",
        target="lm_eval",
        reasoning_effort=eff,
    )
    # OpenAI reasoning models reject temperature altogether; omit it from the request and record effective default 1.0!
    assert gen_dict["max_gen_toks"] == 1024
    assert "temperature" not in gen_dict
    assert "top_p" not in gen_dict
    assert gen_dict["reasoning_effort"] == "high"
    assert rec["requested"]["temperature"] == 0.0
    assert "temperature" not in rec["sent_per_request"]
    assert rec["effective_temperature"] == 1.0
    assert rec["temperature_omitted_for_provider"] is True
    assert rec["sent_per_request"]["reasoning_effort"] == "high"
    assert rec["temperature_fixed_by_provider"] is True
    assert "omitted from request" in rec["temperature_effective_mismatch"]
    assert "temperature" in rec["unmatched_with_local"]
    assert "reasoning_effort" in rec["unmatched_with_local"]

    # Anthropic extended thinking is refused on pinned lm-eval v0.4.13 (AnthropicChat.parse_generations KeyError)
    # and forwarded cleanly on evalscope (requiring max_tokens > thinking_budget)!
    with pytest.raises(ValueError, match="AnthropicChat.parse_generations"):
        api_provider.normalize_api_gen_kwargs(
            "max_new_tokens=4096 temperature=0.2",
            "anthropic",
            model_id="claude-sonnet-4-20250514",
            target="lm_eval",
            thinking_budget=2048,
        )

    an_es_gen, an_es_rec = api_provider.normalize_api_gen_kwargs(
        "max_new_tokens=4096 temperature=0.2",
        "anthropic",
        model_id="claude-sonnet-4-20250514",
        target="evalscope",
        thinking_budget=2048,
    )
    assert an_es_gen["max_tokens"] == 4096
    assert an_es_gen["temperature"] == 1.0
    assert an_es_gen["extra_body"]["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert an_es_rec["temperature_fixed_by_provider"] is True
    assert "thinking_budget" in an_es_rec["unmatched_with_local"]
    assert any("OpenAI-compatible" in n for n in an_es_rec["notes"])

    # Unsupported reasoning control combinations MUST be refused rather than silently recorded unapplied!
    with pytest.raises(ValueError, match="not supported for OpenAI"):
        api_provider.normalize_api_gen_kwargs(
            "max_new_tokens=4096", "openai", model_id="gpt-4o-2024-11-20", thinking_budget=1024,
        )
    with pytest.raises(ValueError, match="does not forward --reasoning-effort"):
        api_provider.normalize_api_gen_kwargs(
            "max_new_tokens=4096", "anthropic", model_id="claude-sonnet-4-20250514",
            target="lm_eval", reasoning_effort=api_provider.provider_reasoning_effort_spec("anthropic", "high"),
        )
    with pytest.raises(ValueError, match="Harbor runner does not forward"):
        api_provider.normalize_api_gen_kwargs(
            "max_new_tokens=4096", "openai", model_id="o3-mini-2025-01-31",
            target="harbor", reasoning_effort=eff,
        )
    with pytest.raises(ValueError, match="max_tokens.*> thinking_budget"):
        api_provider.normalize_api_gen_kwargs(
            "max_new_tokens=1024", "anthropic", model_id="claude-sonnet-4-20250514",
            target="evalscope", thinking_budget=2048,
        )

    # do_sample=False preserves greedy decoding (temperature=0.0, no top_p) even if nonzero temperature is present!
    greedy_gen, greedy_rec = api_provider.normalize_api_gen_kwargs(
        "max_new_tokens=1024 do_sample=False temperature=0.7 top_p=0.9",
        "anthropic",
        model_id="claude-sonnet-4-20250514",
        target="lm_eval",
    )
    assert greedy_gen["temperature"] == 0.0
    assert "top_p" not in greedy_gen
    assert greedy_rec["sent_per_request"]["temperature"] == 0.0

    # Anthropic rejects sending both nonzero temperature and top_p simultaneously
    with pytest.raises(ValueError, match="both temperature.*and top_p"):
        api_provider.normalize_api_gen_kwargs(
            "max_new_tokens=1024 temperature=0.7 top_p=0.9",
            "anthropic",
            model_id="claude-sonnet-4-20250514",
            target="lm_eval",
        )


def test_classify_api_failures_and_response_model_id_verification():
    rl = api_provider.classify_api_failures(stderr="openai.RateLimitError: Error code: 429 - too many requests", returncode=1)
    assert rl["detected"] is True
    assert rl["categories"] == ["rate_limit"]
    assert rl["all_failed"] is True

    bill = api_provider.classify_api_failures(
        trial_errors=["402 insufficient_quota", "credit balance is too low"], n_total=2,
    )
    assert bill["categories"] == ["billing_error"]
    assert bill["all_failed"] is True

    outage = api_provider.classify_api_failures(stderr="529 overloaded_error", returncode=0, n_scored=0)
    assert outage["categories"] == ["provider_outage"]
    assert outage["all_failed"] is True

    ok = api_provider.classify_api_failures(stderr="normal completion", returncode=0, n_scored=10)
    assert ok["detected"] is False and ok["all_failed"] is False

    assert api_provider.verify_response_model_id("gpt-4o-2024-11-20", "gpt-4o-2024-11-20")["matched"] is True
    assert api_provider.verify_response_model_id("claude-sonnet-4-20250514", "anthropic/claude-sonnet-4-20250514")["matched"] is True
    bad = api_provider.verify_response_model_id("gpt-4o-2024-11-20", "gpt-4o-2024-08-06")
    assert bad["matched"] is False and "disagrees" in bad["read_as"]

    # Requested config fields (`config.model_name`, `settings.model`) must NOT be treated as provider response IDs!
    assert api_provider.extract_response_model_id({"config": {"model_name": "gpt-4o-2024-11-20"}}) is None
    assert api_provider.extract_response_model_id({"settings": {"model": "claude-sonnet-4-20250514"}}) is None
    assert api_provider.extract_response_model_id({"response_model": "gpt-4o-2024-11-20"}) == "gpt-4o-2024-11-20"
    assert api_provider.extract_response_model_id(
        {"provider_response": {"response_model": "gpt-4o-2024-08-06"}}
    ) == "gpt-4o-2024-08-06"


# -- 3. CLI capability reference (lm-eval) ----------------------------------------


def test_cli_capability_reference_openai_and_anthropic_no_secrets(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_cap_ref"
    m = manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-8B", config="provenance", seed=0)
    manifest_mod.append_event(run_dir, m, "provenance", status="ok")

    secret_oa = "sk-proj-verysecretkeyvalue123456"
    secret_an = "sk-ant-api03-verysecretkeyvalue99"
    monkeypatch.setenv("OPENAI_API_KEY", secret_oa)
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret_an)
    monkeypatch.setattr(capability_mod, "_lm_eval_version", lambda: "0.4.13")

    launched = []

    def fake_run(cmd, env=None, **_kw):
        launched.append({"cmd": list(cmd), "env": dict(env or {})})
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model_args = json.loads(cmd[cmd.index("--model_args") + 1])
        tasks = cmd[cmd.index("--tasks") + 1].split(",")
        scores = {t: {"exact_match,strict-match": 0.91} for t in tasks}
        (out_path.parent / "lm_eval_results_2026-12-20T00-00-00.json").write_text(
            json.dumps({"results": scores, "response_model": model_args["model"]}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(capability_mod.subprocess, "run", fake_run)

    # OpenAI reference run: excludes mmlu (loglikelihood), runs gsm8k_cot & ifeval with chat template
    rc = cli.main([
        "capability",
        "--provider", "openai",
        "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu,gsm8k_cot,ifeval",
        "--limit", "20",
        "--api-max-concurrent", "3",
        "--reasoning-effort", "medium",
    ])
    assert rc == 0
    call = launched[-1]
    assert call["cmd"][call["cmd"].index("--model") + 1] == "openai-chat-completions"
    assert call["cmd"][call["cmd"].index("--tasks") + 1] == "gsm8k_cot,ifeval"
    assert "--apply_chat_template" in call["cmd"]
    ma = json.loads(call["cmd"][call["cmd"].index("--model_args") + 1])
    assert ma == {"model": "gpt-4o-2024-11-20", "num_concurrent": 3}
    gk = json.loads(call["cmd"][call["cmd"].index("--gen_kwargs") + 1])
    assert gk["reasoning_effort"] == "medium"
    assert gk["temperature"] == 0.0
    assert call["env"]["OPENAI_API_KEY"] == secret_oa
    # Key must NEVER appear in command line or any written file!
    assert secret_oa not in " ".join(call["cmd"])

    ref_json_text = (run_dir / "eval" / "capability" / "reference.json").read_text(encoding="utf-8")
    manifest_text = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    assert secret_oa not in ref_json_text and secret_oa not in manifest_text
    ref_data = json.loads(ref_json_text)
    assert ref_data["side"] == "reference"
    assert ref_data["provider"] == "openai"
    assert ref_data["prompt_format"] == "chat_template"
    assert ref_data["tasks"] == ["gsm8k_cot", "ifeval"]
    assert [e["task"] for e in ref_data["excluded_tasks"]] == ["mmlu"]
    assert ref_data["reasoning_effort"]["level"] == "medium"
    assert ref_data["model_identity"]["matched"] is True

    # Anthropic reference run on lm-eval (thinking_budget refused on pinned lm-eval v0.4.13; plain chat succeeds)
    assert cli.main([
        "capability",
        "--provider", "anthropic",
        "--model", "claude-sonnet-4-20250514",
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k_cot",
        "--gen-kwargs", "max_new_tokens=4096",
        "--thinking-budget", "2048",
    ]) == 2
    rc_an = cli.main([
        "capability",
        "--provider", "anthropic",
        "--model", "claude-sonnet-4-20250514",
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k_cot",
        "--limit", "20",
        "--gen-kwargs", "max_new_tokens=4096",
    ])
    assert rc_an == 0
    call_an = launched[-1]
    assert call_an["cmd"][call_an["cmd"].index("--model") + 1] == "anthropic-chat"
    assert "--apply_chat_template" in call_an["cmd"]
    gk_an = json.loads(call_an["cmd"][call_an["cmd"].index("--gen_kwargs") + 1])
    assert gk_an["temperature"] == 0.0
    assert gk_an["max_gen_toks"] == 4096
    assert secret_an not in " ".join(call_an["cmd"])
    assert secret_an not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")

    # All-loglikelihood task list is cleanly refused (exit 1), never crashing inside lm_eval
    rc_ll = cli.main([
        "capability",
        "--provider", "openai",
        "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_dir),
        "--tasks", "mmlu,gpqa_diamond_zeroshot",
    ])
    assert rc_ll == 1

    # Response model mismatch stops the reference run (exit 1)
    def fake_run_mismatch(cmd, env=None, **_kw):
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (out_path.parent / "lm_eval_results_2026-12-20T00-00-01.json").write_text(
            json.dumps({"results": {"gsm8k_cot": {"exact_match": 0.9}}, "response_model": "gpt-4o-2024-08-06"}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(capability_mod.subprocess, "run", fake_run_mismatch)
    rc_mm = cli.main([
        "capability",
        "--provider", "openai",
        "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_dir),
        "--tasks", "gsm8k_cot",
    ])
    assert rc_mm == 1
    last_ev = manifest_mod.load(run_dir)["events"][-1]
    assert last_ev["status"] == "error"
    assert "disagrees" in last_ev["details"]["error"]


# -- 4. CLI agentic reference (evalscope & harbor) + judge isolation --------------


def test_cli_agentic_provider_evalscope_harbor_judge_isolation_and_failures(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_ag_ref"
    m = manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-8B", config="provenance", seed=0)
    manifest_mod.append_event(run_dir, m, "provenance", status="ok")

    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=1024\n"
        "capability:\n"
        "  long_context:\n    enabled: true\n    judge_model: local-judge\n    max_context: 65536\n"
        "  instruction_following:\n    enabled: true\n"
        "  agent_environment:\n    enabled: true\n    agent: terminus-2\n    environment: docker\n    trials_per_task: 1\n",
        encoding="utf-8",
    )

    secret_oa = "sk-proj-agenticsecret11111111"
    secret_an = "sk-ant-api03-agenticsecret222222"
    monkeypatch.setenv("OPENAI_API_KEY", secret_oa)
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret_an)

    # Judge without explicit --judge-api-url MUST be refused so judge doesn't switch to provider endpoint/key!
    rc_no_judge_url = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "openai",
        "--model", "o3-mini-2025-01-31",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "aa_lcr",
    ])
    assert rc_no_judge_url == 1
    assert "--judge-api-url" in manifest_mod.load(run_dir)["events"][-1]["details"]["error"]

    # --provider with --side base MUST be refused!
    rc_bad_side = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "openai",
        "--side", "base",
        "--model", "o3-mini-2025-01-31",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "aa_lcr",
        "--judge-api-url", "http://127.0.0.1:9000/v1",
    ])
    assert rc_bad_side == 1

    # Successful evalscope reference run for OpenAI with explicit judge URL
    seen_agentic = []

    def fake_subproc(cmd, capture_output=True, text=True, check=False, env=None):
        seen_agentic.append({"cmd": list(cmd), "env": dict(env or {})})
        if cmd[0] == "evalscope":
            work = Path(cmd[cmd.index("--work-dir") + 1])
            model_id = cmd[cmd.index("--model") + 1]
            dataset_name = cmd[cmd.index("--datasets") + 1]
            rep_dir = work / "reports" / model_id
            rep_dir.mkdir(parents=True, exist_ok=True)
            if dataset_name == "ifbench":
                (rep_dir / "ifbench.json").write_text(
                    json.dumps({"score": 0.81, "metrics": [{"name": "prompt_level_strict", "score": 0.81}]}),
                    encoding="utf-8",
                )
            else:
                (rep_dir / "aa_lcr.json").write_text(
                    json.dumps({"score": 0.72, "metrics": [{"name": "acc", "score": 0.72}]}),
                    encoding="utf-8",
                )
            (work / "configs").mkdir(parents=True, exist_ok=True)
            (work / "configs" / "task_config.yaml").write_text(
                f"api_url: {cmd[cmd.index('--api-url') + 1]}\neval_type: openai_api\n", encoding="utf-8"
            )
        elif cmd[0] == "harbor":
            jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
            job = jobs / "2026-12-20__10-00-00"
            job.mkdir(parents=True, exist_ok=True)
            model_id = cmd[cmd.index("--model") + 1]
            (job / "config.json").write_text(
                json.dumps({"job_name": job.name, "agents": [{"name": "terminus-2", "model_name": model_id}]}),
                encoding="utf-8",
            )
            (job / "result.json").write_text(
                json.dumps({
                    "n_total_trials": 1,
                    "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"mean": 0.65}]}}},
                }),
                encoding="utf-8",
            )
            trial_dir = job / "task_0__trial1"
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "trial_name": "task_0__trial1",
                    "task_name": "task_0",
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "exception_info": None,
                }),
                encoding="utf-8",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(capability_mod.subprocess, "run", fake_subproc)
    monkeypatch.setattr(capability_mod, "command_version", lambda name: {"version": "1.0.0", "command": name, "read_from": "test"})

    rc_es = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "openai",
        "--model", "o3-mini-2025-01-31",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "aa_lcr",
        "--judge-api-url", "http://127.0.0.1:9000/v1",
        "--api-max-concurrent", "2",
    ])
    assert rc_es == 0
    es_call = seen_agentic[-1]
    assert es_call["cmd"][es_call["cmd"].index("--api-url") + 1] == "https://api.openai.com/v1"
    assert es_call["cmd"][es_call["cmd"].index("--eval-batch-size") + 1] == "2"
    gc = json.loads(es_call["cmd"][es_call["cmd"].index("--generation-config") + 1])
    # o3-mini rejects temperature altogether, so temperature is omitted from the request while effective_temperature=1.0!
    assert gc["max_tokens"] == 1024 and "temperature" not in gc
    assert secret_oa not in " ".join(es_call["cmd"])
    assert secret_oa not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    es_ev = manifest_mod.load(run_dir)["events"][-1]
    assert es_ev["status"] == "ok"
    assert es_ev["details"]["side"] == "reference"
    assert es_ev["details"]["provider_record"]["provider"] == "openai"
    assert es_ev["details"]["sampling"]["temperature_fixed_by_provider"] is True

    # Anthropic + evalscope WITH a judge (aa_lcr) MUST be refused so OPENAI_API_KEY judge credentials are preserved
    before_calls = len(seen_agentic)
    rc_an_judge = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "anthropic",
        "--model", "claude-sonnet-4-20250514",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "aa_lcr",
        "--judge-api-url", "https://api.openai.com/v1",
    ])
    assert rc_an_judge == 1
    assert len(seen_agentic) == before_calls
    assert "cannot isolate ANTHROPIC_API_KEY" in manifest_mod.load(run_dir)["events"][-1]["details"]["error"]
    assert secret_an not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    assert secret_oa not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")

    # Anthropic + evalscope passing --judge via raw --harness-args MUST also be refused!
    rc_an_raw_judge = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "anthropic",
        "--model", "claude-sonnet-4-20250514",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "ifbench",
        "--harness-args", "--judge '{\"model_id\": \"gpt-4o\"}'",
    ])
    assert rc_an_raw_judge == 1
    assert len(seen_agentic) == before_calls
    assert "cannot isolate ANTHROPIC_API_KEY" in manifest_mod.load(run_dir)["events"][-1]["details"]["error"]

    # Judge-free Anthropic + evalscope (ifbench) succeeds and forwards ANTHROPIC_API_KEY into child OPENAI_API_KEY only
    rc_an_ifbench = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "anthropic",
        "--model", "claude-sonnet-4-20250514",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "ifbench",
        "--api-max-concurrent", "2",
    ])
    assert rc_an_ifbench == 0
    an_if_call = seen_agentic[-1]
    assert an_if_call["cmd"][an_if_call["cmd"].index("--api-url") + 1] == "https://api.anthropic.com/v1"
    assert an_if_call["env"]["OPENAI_API_KEY"] == secret_an
    assert os.environ["OPENAI_API_KEY"] == secret_oa
    assert secret_an not in " ".join(an_if_call["cmd"])
    assert secret_an not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")

    # Harbor reference run for Anthropic uses anthropic_messages format and real ANTHROPIC_API_KEY
    rc_hb = cli.main([
        "agentic",
        "--runner", "harbor",
        "--provider", "anthropic",
        "--model", "claude-sonnet-4-20250514",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "terminal_bench",
        "--api-max-concurrent", "3",
    ])
    assert rc_hb == 0
    hb_call = seen_agentic[-1]
    assert hb_call["cmd"][hb_call["cmd"].index("--api-format") + 1] == "anthropic_messages"
    assert hb_call["cmd"][hb_call["cmd"].index("--base-url") + 1] == "https://api.anthropic.com/v1"
    assert hb_call["cmd"][hb_call["cmd"].index("--n-concurrent") + 1] == "3"
    assert hb_call["env"]["ANTHROPIC_API_KEY"] == secret_an
    assert secret_an not in " ".join(hb_call["cmd"])
    assert secret_an not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    # Harbor reference must NOT claim unforwarded gen_kwargs were sent!
    hb_ev = manifest_mod.load(run_dir)["events"][-1]
    assert hb_ev["details"]["sampling"]["sampling_controlled_by"] == "harbor_agent_kwargs"
    assert hb_ev["details"]["sampling"]["sent_per_request"] == {}

    # Harbor resume check accepts anthropic_messages when api_format matches (issue #914)
    hb_cfg = {
        "n_samples": 1,
        "n_concurrent_trials": 3,
        "datasets": [{"name": capability_mod.TERMINAL_BENCH["dataset"]}],
        "environment": {"type": "docker"},
        "agents": [{
            "name": "terminus-2",
            "model_name": "claude-sonnet-4-20250514",
            "base_url": "https://api.anthropic.com/v1",
            "model_api_format": "anthropic_messages",
            "kwargs": {},
        }],
    }
    assert capability_mod.harbor_resume_mismatches(
        hb_cfg,
        model_endpoint="https://api.anthropic.com/v1",
        model_name="claude-sonnet-4-20250514",
        agent={"name": "terminus-2"},
        environment={"type": "docker"},
        n_attempts=1,
        n_concurrent=3,
        agent_kwargs={},
        drawn=None,
        api_format="anthropic_messages",
    ) == []
    assert capability_mod.harbor_resume_mismatches(
        hb_cfg,
        model_endpoint="https://api.anthropic.com/v1",
        model_name="claude-sonnet-4-20250514",
        agent={"name": "terminus-2"},
        environment={"type": "docker"},
        n_attempts=1,
        n_concurrent=3,
        agent_kwargs={},
        drawn=None,
        api_format="openai_chat_completions",
    )

    # Rate limit failure (429) with leaked API key in stderr MUST fail AND redact the key from manifest!
    def fake_rate_limit(cmd, **kw):
        return SimpleNamespace(
            returncode=1, stdout="",
            stderr=f"Error 429: RateLimitError exceeded using Authorization: Bearer {secret_oa}",
        )

    monkeypatch.setattr(capability_mod.subprocess, "run", fake_rate_limit)
    rc_429 = cli.main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "openai",
        "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--tasks", "aa_lcr",
        "--judge-api-url", "http://127.0.0.1:9000/v1",
    ])
    assert rc_429 == 1
    manifest_after_err = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    assert secret_oa not in manifest_after_err
    assert "[REDACTED_API_KEY]" in manifest_mod.load(run_dir)["events"][-1]["details"]["error"]
    assert "rate_limit" in manifest_mod.load(run_dir)["events"][-1]["details"]["error"]


# -- 5. Reference evidence parity, model cards (JA/EN), and report isolation ------


def test_reference_evidence_parity_and_hub_card_separation(tmp_path):
    run_dir = tmp_path / "run_card"
    (run_dir / "artifacts").mkdir(parents=True)
    m = manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-8B", config="edit", seed=0)
    manifest_mod.append_event(run_dir, m, "save", status="ok", model="Qwen/Qwen3-8B", resolved_revision="deadbeef")

    # Local capability run WITH chat_template prompt_format
    local_cap_id = "loc00001"
    local_cap = {
        "record_id": local_cap_id,
        "lm_eval_version": "0.4.13",
        "prompt_format": "chat_template",
        "tasks": ["gsm8k_cot"],
        "limit": 50,
        "gen_kwargs": "max_new_tokens=1024 temperature=1.0",
        "generation_budget": 1024,
        "deltas": {"gsm8k_cot": {"before": 0.70, "after": 0.69, "delta_pp": -1.0}},
    }
    cap_dir = run_dir / "eval" / "capability"
    cap_dir.mkdir(parents=True)
    manifest_mod.write_json(cap_dir / "capability.json", local_cap)
    manifest_mod.append_event(
        run_dir, m, "capability", status="ok", record_id=local_cap_id,
        model="Qwen/Qwen3-8B", resolved_revision="deadbeef",
        lm_eval_version="0.4.13", prompt_format="chat_template", tasks=["gsm8k_cot"], limit=50,
        generation_budget=1024,
    )

    # Matched OpenAI reference run
    ref_ok_id = "ref00001"
    refs_dir = cap_dir / "references"
    refs_dir.mkdir(parents=True)
    ref_ok = {
        "record_id": ref_ok_id,
        "side": "reference",
        "provider": "openai",
        "model": "o3-mini-2025-01-31",
        "lm_eval_version": "0.4.13",
        "prompt_format": "chat_template",
        "tasks": ["gsm8k_cot", "ifeval"],
        "limit": 50,
        "generation_budget": 1024,
        "reasoning_effort": api_provider.provider_reasoning_effort_spec("openai", "high"),
        "sampling": {
            "sent_per_request": {"temperature": 1.0, "max_tokens": 1024},
            "notes": ["requested temperature=0.0, adjusted to temperature=1.0"],
        },
        "model_identity": {"requested_model": "o3-mini-2025-01-31", "response_model": "o3-mini-2025-01-31", "matched": True, "pinned": True},
        "api_failures": {"detected": False, "all_failed": False},
        "scores": {"gsm8k_cot": {"score": 0.94}, "ifeval": {"score": 0.88}},
    }
    manifest_mod.write_json(refs_dir / f"reference.{ref_ok_id}.json", ref_ok)
    manifest_mod.append_event(
        run_dir, m, "capability", status="ok", side="reference",
        record_id=ref_ok_id, record_file=f"eval/capability/references/reference.{ref_ok_id}.json",
        provider="openai", model="o3-mini-2025-01-31",
    )

    # Unmatched Anthropic reference run (wrong limit: 10 vs 50) -> MUST be excluded with reason!
    ref_bad_id = "ref00002"
    ref_bad = {
        **ref_ok,
        "record_id": ref_bad_id,
        "provider": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "limit": 10,
    }
    manifest_mod.write_json(refs_dir / f"reference.{ref_bad_id}.json", ref_bad)
    manifest_mod.append_event(
        run_dir, m, "capability", status="ok", side="reference",
        record_id=ref_bad_id, record_file=f"eval/capability/references/reference.{ref_bad_id}.json",
        provider="anthropic", model="claude-sonnet-4-20250514",
    )

    loaded_m = manifest_mod.load(run_dir)
    # Local card_evidence must STILL attribute local capability.json cleanly despite later reference events!
    ev_check = publish.card_evidence(loaded_m, None, local_cap, None)
    assert ev_check["capability"]["matched"] is True

    ref_ev = publish.reference_evidence(run_dir, loaded_m, local_cap)
    # Only gsm8k_cot was run locally; ifeval from the same reference run MUST be excluded!
    assert len(ref_ev["rows"]) == 1
    assert ref_ev["rows"][0]["provider"] == "openai"
    assert ref_ev["rows"][0]["model"] == "o3-mini-2025-01-31"
    assert ref_ev["rows"][0]["task"] == "gsm8k_cot"
    assert ref_ev["rows"][0]["score"] == 0.94
    assert any("reasoning_effort" in n for n in ref_ev["rows"][0]["notes"])
    assert len(ref_ev["excluded"]) == 2
    assert any(ex.get("task") == "ifeval" and "not measured in the local" in ex["reason"] for ex in ref_ev["excluded"])
    assert any(ex.get("provider") == "anthropic" and "limit differs" in ex["reason"] for ex in ref_ev["excluded"])

    # When NO local capability run is available, references MUST be excluded rather than marked matched!
    ref_no_local = publish.reference_evidence(run_dir, loaded_m, None)
    assert ref_no_local["rows"] == []
    assert all("no attributable local" in ex["reason"] for ex in ref_no_local["excluded"])

    # Hub card renders separate reference section in JA & EN without altering base-vs-edited table
    card_ja = hub_card.render(
        "ja", title="demo", metadata="---\n---", manifest=loaded_m, arm=None,
        refusal=None, capability=local_cap, weights={"model.safetensors": "a" * 64},
        records=[], license={"license": "apache-2.0", "written_on_card": True},
        base_card=None, references=ref_ev["rows"],
    )
    assert "#### 参考値（外部 API モデル）" in card_ja
    assert "`openai/o3-mini-2025-01-31`" in card_ja
    assert "94.0%" in card_ja

    card_en = hub_card.render(
        "en", title="demo", metadata="---\n---", manifest=loaded_m, arm=None,
        refusal=None, capability=local_cap, weights={"model.safetensors": "a" * 64},
        records=[], license={"license": "apache-2.0", "written_on_card": True},
        base_card=None, references=ref_ev["rows"],
    )
    assert "#### Reference scores (external API models)" in card_en
    assert "`openai/o3-mini-2025-01-31`" in card_en

    # Sampling mismatch (effective temperature 0.0 vs local 1.0) MUST also fail capability parity!
    temp_mismatch_ref = {
        **ref_ok,
        "sampling": {"sent_per_request": {"temperature": 0.0, "max_tokens": 1024}, "notes": []},
    }
    parity_temp = api_provider.reference_condition_parity(temp_mismatch_ref, local_cap, kind="capability")
    assert parity_temp["matched"] is False
    assert "effective temperature differs" in parity_temp["read_as"]

    # Legacy local record missing prompt_format, lm_eval_version, or generation_budget MUST fail parity!
    for missing_key in ("prompt_format", "lm_eval_version", "generation_budget"):
        incomplete_local = {k: v for k, v in local_cap.items() if k != missing_key}
        parity_inc = api_provider.reference_condition_parity(ref_ok, incomplete_local, kind="capability")
        assert parity_inc["matched"] is False
        assert missing_key in parity_inc["read_as"]

    # Direct cmd_capability call with --provider and an explicit local side (e.g. 'base') MUST be refused (exit 2)
    ns_bad = SimpleNamespace(side="base", provider="openai", backend="openai-chat-completions")
    assert cli.cmd_capability(ns_bad) == 2

    # `ablator eval` does NOT expose commercial API provider flags (those belong to capability/agentic only)
    with pytest.raises(SystemExit) as exc_eval:
        cli.build_parser().parse_args(["eval", "--model", "gpt-4o-2024-11-20", "--provider", "openai"])
    assert exc_eval.value.code == 2
    with pytest.raises(SystemExit) as exc_eval_be:
        cli.build_parser().parse_args(["eval", "--model", "gpt-4o-2024-11-20", "--backend", "openai-chat-completions"])
    assert exc_eval_be.value.code == 2

    # Agentic parity compares dataset_args, harness_args, and timeout_reason, and rejects superseded local runs!
    ag_local_det = {
        "runner": "evalscope", "harness": "evalscope", "harness_version": "1.0.0",
        "tasks": ["aa_lcr"], "dataset_args": {"aa_lcr": {"extra_params": {"dataset_format": "a"}}},
        "harness_args": ["--foo"], "judge": {"models": [{"model_id": "j"}]}, "max_context": 65536,
        "seed": 0, "gen_kwargs": '{"max_tokens": 1024, "temperature": 0.0}',
    }
    ag_ref_det = {
        **ag_local_det,
        "dataset_args": {"aa_lcr": {"extra_params": {"dataset_format": "b"}}},
        "sampling": {"sent_per_request": {"max_tokens": 1024, "temperature": 0.0}, "notes": []},
    }
    ag_parity = api_provider.reference_condition_parity(ag_ref_det, ag_local_det, kind="agentic")
    assert ag_parity["matched"] is False and "dataset_args differs" in ag_parity["read_as"]

    # Superseded local agentic run (later error event) must NOT leave earlier ok run eligible for parity
    sup_dir = tmp_path / "run_superseded"
    sm = manifest_mod.init_manifest(sup_dir, model="Qwen/Qwen3-8B", config="edit", seed=0)
    manifest_mod.append_event(sup_dir, sm, "agentic", status="ok", side="edited", **ag_local_det)
    manifest_mod.append_event(sup_dir, sm, "agentic", status="error", side="edited", runner="evalscope", error="failed")
    ref_rec_path = sup_dir / "agentic" / "reference" / "agentic_evalscope.json"
    ref_rec_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_mod.write_json(ref_rec_path, {"record_id": "r1", "scores": {"aa_lcr": {"score": 0.8, "metrics": [{"name": "acc", "score": 0.8}]}}})
    manifest_mod.append_event(
        sup_dir, sm, "agentic", status="ok", side="reference", record_id="r1",
        provider="openai", model="gpt-4o-2024-11-20", **{**ag_local_det, "sampling": {"sent_per_request": {"max_tokens": 1024, "temperature": 0.0}}},
    )
    sup_ev = publish.reference_evidence(sup_dir, manifest_mod.load(sup_dir), None)
    assert sup_ev["rows"] == []
    assert any("no attributable local agentic" in ex["reason"] for ex in sup_ev["excluded"])

    # Local report card also renders reference table + excluded reasons
    local_report = report.render_model_card(run_dir)
    assert "## External API reference scores (issue #914)" in local_report
    assert "`openai/o3-mini-2025-01-31`" in local_report
    assert "limit differs" in local_report

    # When both local base and edited agentic sides succeeded with DIFFERENT settings, a reference matching
    # only edited MUST be excluded because parity is required with BOTH sides (issue #914).
    mismatch_dir = tmp_path / "run_both_sides_mismatch"
    mm = manifest_mod.init_manifest(mismatch_dir, model="Qwen/Qwen3-8B", config="edit", seed=0)
    manifest_mod.append_event(
        mismatch_dir, mm, "agentic", status="ok", side="base",
        **{**ag_local_det, "judge": {"models": [{"model_id": "judge-base"}]}},
    )
    manifest_mod.append_event(
        mismatch_dir, mm, "agentic", status="ok", side="edited",
        **{**ag_local_det, "judge": {"models": [{"model_id": "judge-edited"}]}},
    )
    mm_ref_path = mismatch_dir / "agentic" / "reference" / "agentic_evalscope.json"
    mm_ref_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_mod.write_json(
        mm_ref_path,
        {"record_id": "rm1", "scores": {"aa_lcr": {"score": 0.8, "metrics": [{"name": "acc", "score": 0.8}]}}},
    )
    manifest_mod.append_event(
        mismatch_dir, mm, "agentic", status="ok", side="reference", record_id="rm1",
        provider="openai", model="gpt-4o-2024-11-20",
        **{
            **ag_local_det,
            "judge": {"models": [{"model_id": "judge-edited"}]},
            "sampling": {"sent_per_request": {"max_tokens": 1024, "temperature": 0.0}},
        },
    )
    mm_ev = publish.reference_evidence(mismatch_dir, manifest_mod.load(mismatch_dir), None)
    assert mm_ev["rows"] == []
    assert any("base:" in ex["reason"] and "judge differs" in ex["reason"] for ex in mm_ev["excluded"])

    # Stale/unattributable capability.json (e.g. a newer save wrote different weights) MUST NOT establish
    # parity in report.render_model_card!
    manifest_mod.append_event(run_dir, manifest_mod.load(run_dir), "save", status="ok", model="Qwen/Qwen3-8B", resolved_revision="deadbeef")
    stale_report = report.render_model_card(run_dir)
    assert "| Benchmark | Provider / Model | Score | Notes |" not in stale_report
    assert "no attributable local capability run" in stale_report
