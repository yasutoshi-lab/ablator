"""issue #484: the edit measures its gates again on the model it saves, after the transplant blended.

The real CLI runs on a tiny random Qwen2-MoE (2 layers, hidden 32, 4 routed experts, 2 per token, vocabulary 300,
seed 0) saved with the suite's tiny tokenizer, on CPU: provenance, extract (8 contrast items) and an edit with a
static-projection transplant at blend 0.5.
"""
import shutil

import pytest
import torch
import yaml

from ablator import cli
from ablator.edit import transplant as transplant_mod
from ablator.evaluate import divergence


@pytest.fixture
def tiny_moe(tiny_model_and_tokenizer, tmp_path):
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    out = tmp_path / "tiny-moe"
    out.mkdir()
    for f in tiny_model_and_tokenizer.iterdir():
        if f.name.startswith("tokenizer") or f.name in ("special_tokens_map.json", "chat_template.jinja"):
            shutil.copy(f, out / f.name)
    torch.manual_seed(0)
    Qwen2MoeForCausalLM(Qwen2MoeConfig(vocab_size=300, hidden_size=32, intermediate_size=64,
                                       moe_intermediate_size=16, shared_expert_intermediate_size=16,
                                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                       num_experts=4, num_experts_per_tok=2, max_position_embeddings=256)
                        ).save_pretrained(out)
    return out


def run_edit(model_dir, run_dir, *flags):
    common = ["--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    # The fixture has two layers, so layer 0 is the one residual row a direction is read on (issue #582).
    # Nothing here reads the generation budget, so the extract leaves the probe out: on the fixture it generates the
    # full 256 tokens for every held-out prompt and was most of the test's time (issue #632).
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "0", "--no-probe-budget"]) == 0
    assert cli.main(["edit", "--target-miss", "save", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1", "--transplant-classification",
                     "static_projection", "--transplant-blend", "0.5", *flags]) == 0
    return yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]


def test_the_recheck_reads_the_model_after_the_blend(tiny_moe, tmp_path, monkeypatch):
    blended = {"done": False}
    seen = []
    apply = transplant_mod.apply_transplant
    kl = divergence.first_token_kl

    def apply_and_mark(*a, **k):
        out = apply(*a, **k)
        blended["done"] = bool(out.get("blended"))
        return out

    def kl_and_note(*a, **k):
        seen.append(blended["done"])
        return kl(*a, **k)

    monkeypatch.setattr(transplant_mod, "apply_transplant", apply_and_mark)
    monkeypatch.setattr(divergence, "first_token_kl", kl_and_note)
    edit = run_edit(tiny_moe, tmp_path / "run", "--router-recheck-gates")
    record = edit["transplant_arm"]
    assert record["blended"], record
    assert seen and seen[-1] is True, seen
    assert record["gates_rechecked"]["measured_after"] == ["the transplant"], record["gates_rechecked"]
    assert "measured again on the model after them" in record["gates_read_before_the_blend"]
    assert record["gates_rechecked"]["save_requested"] is False
    assert "edited in memory" in record["gates_rechecked"]["read_as"]
    manifest = yaml.safe_load((tmp_path / "run" / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e.get("event") == "edit"][-1]
    assert event["details"]["gates_rechecked"]["kl_after_the_arm"] == record["gates_rechecked"]["kl_after_the_arm"]


def test_a_transplant_without_the_recheck_names_its_gates_as_read_before_the_blend(tiny_moe, tmp_path):
    edit = run_edit(tiny_moe, tmp_path / "run")
    record = edit["transplant_arm"]
    assert record["blended"] and "gates_rechecked" not in record, record
    assert "before the transplant wrote" in record["gates_read_before_the_blend"], record
    assert "no arm ran" not in edit["router_arm"]["gates_read_before_the_arm"], edit["router_arm"]
