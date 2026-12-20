"""issue #1115: deterministic audit mode and batch-determinism provenance for local greedy generation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ablator import cli, generation


class _StubTok:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 7

    def __call__(self, texts, **kwargs):
        class _Batch(dict):
            def to(self, device):
                self["device"] = device
                return self

        return _Batch({"input_ids": torch.full((len(texts), 2), 9, dtype=torch.long)})

    def decode(self, ids, **kwargs):
        return "x" * len(ids)

    def batch_decode(self, rows, **kwargs):
        return ["x" * len(r) for r in rows]


class _StubModel:
    def __init__(self):
        self.generate_calls = 0

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, input_ids, **kwargs):
        self.generate_calls += 1
        return torch.cat([input_ids, torch.full((input_ids.shape[0], 2), 4, dtype=torch.long)], dim=1)


def _spy_compacted(monkeypatch):
    calls: list[dict] = []

    def fake_compacted(model, inputs, *, max_new_tokens, eos_ids, pad_token_id):
        calls.append({
            "batch_size": int(inputs["input_ids"].shape[0]),
            "max_new_tokens": max_new_tokens,
            "eos_ids": set(eos_ids),
            "pad_token_id": pad_token_id,
        })
        return torch.full((int(inputs["input_ids"].shape[0]), max_new_tokens), 5, dtype=torch.long)

    monkeypatch.setattr(generation, "_greedy_generate_compacted", fake_compacted)
    return calls


def _clear_compact_envs(monkeypatch):
    monkeypatch.delenv("ABLATOR_COMPACT_GENERATE", raising=False)
    monkeypatch.delenv("ABULATOR_COMPACT_GENERATE", raising=False)


@pytest.mark.parametrize("env_val", [None, "1"])
def test_compact_false_bypasses_compaction_even_when_env_is_unset_or_one(monkeypatch, env_val):
    _clear_compact_envs(monkeypatch)
    if env_val is not None:
        monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", env_val)
    compacted_calls = _spy_compacted(monkeypatch)
    model = _StubModel()

    out = generation.generate_responses(model, _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                        device="cpu", pad_token_id=0, compact=False)
    assert compacted_calls == []
    assert model.generate_calls == 1
    assert out.provenance["compact_active_rows"] is False
    assert out.provenance["batch_size"] == 2
    assert out.provenance["env_compact_generate"] == env_val


def test_compact_true_enables_compaction_even_when_env_is_zero(monkeypatch):
    _clear_compact_envs(monkeypatch)
    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "0")
    compacted_calls = _spy_compacted(monkeypatch)
    model = _StubModel()

    out = generation.generate_responses(model, _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                        device="cpu", pad_token_id=0, compact=True)
    assert len(compacted_calls) == 1
    assert compacted_calls[0]["batch_size"] == 2
    assert model.generate_calls == 0
    assert out.provenance["compact_active_rows"] is True
    assert out.provenance["env_compact_generate"] == "0"


@pytest.mark.parametrize("env_val,expect_compact", [(None, False), ("0", False), ("1", True)])
def test_compact_none_follows_env_var(monkeypatch, env_val, expect_compact):
    _clear_compact_envs(monkeypatch)
    if env_val is not None:
        monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", env_val)
    compacted_calls = _spy_compacted(monkeypatch)
    model = _StubModel()

    list(generation.generate_batches(model, _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                     device="cpu", pad_token_id=0, compact=None))
    assert (len(compacted_calls) == 1) is expect_compact
    assert (model.generate_calls == 0) is expect_compact


def test_canonical_env_takes_precedence_over_legacy_env(monkeypatch):
    _clear_compact_envs(monkeypatch)
    monkeypatch.setenv("ABULATOR_COMPACT_GENERATE", "1")
    assert generation.resolve_compact() is True

    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "0")
    assert generation.resolve_compact() is False
    assert generation.generation_provenance(batch_size=4) == {
        "compact_active_rows": False,
        "deterministic_audit": False,
        "batch_size": 4,
        "env_compact_generate": "0",
    }


def test_deterministic_audit_disables_compaction_and_records_provenance(monkeypatch):
    _clear_compact_envs(monkeypatch)
    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "1")
    compacted_calls = _spy_compacted(monkeypatch)
    model = _StubModel()

    out = generation.generate_responses(model, _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                        device="cpu", pad_token_id=0, deterministic_audit=True)
    assert compacted_calls == []
    assert model.generate_calls == 1
    assert out.provenance == {
        "compact_active_rows": False,
        "deterministic_audit": True,
        "batch_size": 2,
        "env_compact_generate": "1",
    }
    rec = out.record()
    assert rec["deterministic_audit"] is True
    assert rec["compact_active_rows"] is False


def test_deterministic_audit_mode_context_manager_overrides_env_and_restores(monkeypatch):
    _clear_compact_envs(monkeypatch)
    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "1")
    compacted_calls = _spy_compacted(monkeypatch)
    model = _StubModel()

    assert generation.is_deterministic_audit() is False
    with generation.deterministic_audit_mode(True):
        assert generation.is_deterministic_audit() is True
        prov = generation.generation_provenance(batch_size=8)
        assert prov == {
            "compact_active_rows": False,
            "deterministic_audit": True,
            "batch_size": 8,
            "env_compact_generate": "1",
        }
        list(generation.generate_batches(model, _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                         device="cpu", pad_token_id=0))
        # Explicit compact=True still takes precedence over the context manager.
        assert generation.generation_provenance(batch_size=8, compact=True)["compact_active_rows"] is True
        assert generation.generation_provenance(batch_size=8, compact=True)["deterministic_audit"] is False
    assert generation.is_deterministic_audit() is False
    assert compacted_calls == []
    assert model.generate_calls == 1


def test_deterministic_audit_rejects_explicit_compact_true():
    with pytest.raises(ValueError, match="deterministic_audit=True cannot be combined with compact=True"):
        generation.resolve_compact(compact=True, deterministic_audit=True)
    with pytest.raises(ValueError, match="deterministic_audit=True cannot be combined with compact=True"):
        generation.generation_provenance(batch_size=4, compact=True, deterministic_audit=True)
    with pytest.raises(ValueError, match="deterministic_audit=True cannot be combined with compact=True"):
        list(generation.generate_batches(_StubModel(), _StubTok(), ["a", "b"], max_new_tokens=2, batch_size=2,
                                         device="cpu", pad_token_id=0, compact=True, deterministic_audit=True))


def test_cli_deterministic_audit_flag_and_batch_provenance(monkeypatch):
    _clear_compact_envs(monkeypatch)
    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "1")

    seen: list[bool] = []
    parser = cli.build_parser()
    args = parser.parse_args(["eval", "--model", "m", "--run-dir", "/tmp/r", "--deterministic-audit"])
    assert args.deterministic_audit is True

    monkeypatch.setattr(cli, "cmd_eval", lambda parsed: (seen.append(generation.is_deterministic_audit()), 0)[1])
    rc = cli.main(["eval", "--model", "m", "--run-dir", "/tmp/r", "--deterministic-audit"])
    assert rc == 0
    assert seen == [True]
    assert generation.is_deterministic_audit() is False

    # _resolve_batch records generation_provenance for kind="generation".
    ns = SimpleNamespace(batch_size="4", max_new_tokens=16, batch_search_limit=8, batch_search_warmup=1,
                         batch_search_sample=4, batch_search_cache=None, model="m", deterministic_audit=True)
    rec = cli._resolve_batch(ns, None, None, [], "generation", "flag", 0, "default")
    assert rec["generation_provenance"] == {
        "compact_active_rows": False,
        "deterministic_audit": True,
        "batch_size": 4,
        "env_compact_generate": "1",
    }

    # CLI refuses --deterministic-audit combined with --generation-server or --trial-generation-server.
    with pytest.raises(SystemExit, match="cannot be combined with --generation-server"):
        cli.main(["extract", "--model", "m", "--run-dir", "/tmp/r",
                  "--generation-server", "http://127.0.0.1:8000", "--deterministic-audit"])
    with pytest.raises(SystemExit, match="cannot be combined with --trial-generation-server"):
        cli.main(["edit", "--model", "m", "--run-dir", "/tmp/r",
                  "--trial-generation-server", "http://127.0.0.1:8000", "--deterministic-audit"])


def test_served_generation_distinguishes_provenance_and_rejects_deterministic_audit(monkeypatch):
    _clear_compact_envs(monkeypatch)

    class _FakeServed:
        served_generation = True

        def complete(self, prompt_ids, max_new_tokens, tokenizer):
            return [SimpleNamespace(ids=[4, 5], ids_from="server", text="ok") for _ in prompt_ids]

    tok = _StubTok()
    # Non-audit served generation records served backend with uncontrolled batch determinism.
    out = generation.generate_responses(_FakeServed(), tok, ["a", "b"], max_new_tokens=2, batch_size=2,
                                        device="cpu", pad_token_id=0)
    assert out.provenance == {
        "compact_active_rows": None,
        "deterministic_audit": False,
        "batch_size": 2,
        "env_compact_generate": None,
        "backend": "served",
        "batch_determinism_enforced": False,
    }
    assert "deterministic_audit" not in out.record()

    # Served generation rejects deterministic_audit both via kwarg and context manager.
    with pytest.raises(ValueError, match="cannot be enforced with served generation"):
        generation.generate_responses(_FakeServed(), tok, ["a", "b"], max_new_tokens=2, batch_size=2,
                                      device="cpu", pad_token_id=0, deterministic_audit=True)
    with generation.deterministic_audit_mode(True):
        with pytest.raises(ValueError, match="cannot be enforced with served generation"):
            list(generation.generate_batches(_FakeServed(), tok, ["a", "b"], max_new_tokens=2, batch_size=2,
                                             device="cpu", pad_token_id=0))


def test_resolve_batch_cache_conditions_include_effective_compaction_mode(monkeypatch, tmp_path):
    _clear_compact_envs(monkeypatch)
    monkeypatch.setenv("ABLATOR_COMPACT_GENERATE", "1")
    cache_path = tmp_path / "batch_cache.json"
    model = _StubModel()
    tok = _StubTok()

    from ablator import batch

    def fake_trial(sample, size):
        return {**batch.trial_rate(16 * size, 0.1), "items_the_trial_read": size}

    ns_compact = SimpleNamespace(batch_size="auto", max_new_tokens=8, batch_search_limit=2, batch_search_warmup=0,
                                 batch_search_sample=2, batch_search_cache=str(cache_path), model="m",
                                 deterministic_audit=False)
    rec1 = cli._resolve_batch(ns_compact, model, tok, ["a", "b"], "generation", "flag", 0, "default",
                              run_trial=fake_trial)
    assert rec1["cache_conditions"]["compact_active_rows"] is True
    assert rec1["generation_provenance"]["compact_active_rows"] is True

    # A deterministic-audit run has compact_active_rows=False and must NOT reuse the compacted cache entry.
    audit_trials: list[int] = []
    ns_audit = SimpleNamespace(batch_size="auto", max_new_tokens=8, batch_search_limit=2, batch_search_warmup=0,
                               batch_search_sample=2, batch_search_cache=str(cache_path), model="m",
                               deterministic_audit=True)
    rec2 = cli._resolve_batch(ns_audit, model, tok, ["a", "b"], "generation", "flag", 0, "default",
                              run_trial=lambda sample, size: (audit_trials.append(size), fake_trial(sample, size))[1])
    assert rec2["cache_conditions"]["compact_active_rows"] is False
    assert rec2["generation_provenance"]["compact_active_rows"] is False
    assert rec2["generation_provenance"]["deterministic_audit"] is True
    assert audit_trials  # re-measured instead of reusing the compacted cache entry


