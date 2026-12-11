"""issue #485: the input side reaches fused q/k/v and names the linear-attention projections it leaves out.

CPU, tiny random models from the installed transformers (seed 0): a Qwen3-Next (4 layers, hidden 32; three
linear-attention layers and one full-attention layer), a Phi-3 (2 layers, hidden 32) and a GPT-NeoX (2 layers,
hidden 32).
"""
import pytest
import torch

from ablator.edit.weights import find_edit_modules


def qwen3_next():
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

    torch.manual_seed(0)
    return Qwen3NextForCausalLM(Qwen3NextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, num_experts=4, num_experts_per_tok=2, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=["linear_attention"] * 3 + ["full_attention"])).eval()


def phi3():
    from transformers import Phi3Config, Phi3ForCausalLM

    torch.manual_seed(0)
    return Phi3ForCausalLM(Phi3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=4, pad_token_id=0)).eval()


def neox():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    return GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=2, num_attention_heads=4)).eval()


def residual_readers(model):
    hidden = model.config.hidden_size
    return {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and m.in_features == hidden
            and any("attn" in p.lower() or "attention" in p.lower() for p in n.split(".")[:-1])}


@pytest.mark.parametrize("build", [qwen3_next, phi3, neox])
def test_every_projection_that_reads_the_residual_is_edited_or_named(build):
    model = build()
    out = find_edit_modules(model, "shared", targets="out+qkv")
    named = set(out["attn_in"]) | {e["name"] for e in out["excluded"]}
    missing = residual_readers(model) - named - set(out["attn"])
    assert not missing, missing
    assert out["attn_in"], out


def test_fused_qkv_is_the_input_side():
    assert find_edit_modules(phi3(), "shared", targets="out+qkv")["attn_in"] == [
        "model.layers.0.self_attn.qkv_proj", "model.layers.1.self_attn.qkv_proj"]
    assert all(n.endswith("attention.query_key_value")
               for n in find_edit_modules(neox(), "shared", targets="out+qkv")["attn_in"])


def test_a_hybrid_names_the_gate_projections_it_leaves_out_and_the_layers_without_an_input_side():
    out = find_edit_modules(qwen3_next(), "shared", targets="out+qkv")
    left = {e["name"]: e for e in out["excluded"] if e["kind"] == "input_projection_not_named"}
    assert "model.layers.0.linear_attn.in_proj_qkvz" in left
    assert "output gate z" in left["model.layers.0.linear_attn.in_proj_qkvz"]["reason"]
    assert "model.layers.0.linear_attn.in_proj_ba" in left
    assert out["layers_without_input_side"] == [0, 1, 2], out["layers_without_input_side"]


def test_an_input_side_with_no_module_stops_before_the_search():
    """GPT-2 (2 layers, hidden 32) carries its q/k/v in a `Conv1D`, not an `nn.Linear`, so `out+qkv` reaches no
    input module: the lookup returns the empty side and the search refuses to start."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch
    from ablator.edit.weights import refuse_empty_input_side

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_embd=32, n_layer=2, n_head=4)).eval()
    assert find_edit_modules(model, "shared", targets="out+qkv")["attn_in"] == []
    with pytest.raises(ValueError, match="issue #485"):
        refuse_empty_input_side(find_edit_modules(model, "shared", targets="out+qkv"))
    refuse_empty_input_side(find_edit_modules(model, "shared", targets="out"))
    empty = PromptSet("t", ["x"])
    with pytest.raises(ValueError, match="issue #485"):
        StrengthSearch(model, None, kernel_weights=torch.ones(2), harmful_dev=empty, harmless=empty, benign=empty,
                       targets="out+qkv")


def test_the_edit_record_names_the_input_side_it_reached(tiny_model_and_tokenizer, tmp_path):
    """The real CLI on the suite's tiny CPU Llama (3 layers, hidden 32): every layer carries q/k/v, so the record
    names no layer without an input side and no projection left out (issue #485, review round 1)."""
    import yaml

    from ablator import cli

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    # Nothing here reads the generation budget, so the extract leaves the probe out: on the fixture it generates the
    # full 256 tokens for every held-out prompt and was most of the test's time (issue #632).
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1", "--no-probe-budget"]) == 0
    assert cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1", "--edit-targets", "out+qkv"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]
    assert edit["layers_without_input_side"] == [] and edit["input_projections_left_out"] == [], edit


def test_an_excluded_layer_is_not_named_as_missing_its_input_side(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    """The lookup is replaced so layer 0 reads as a layer with no input side; the run excludes layer 0, so the
    record does not name it (issue #485, review round 2). Same tiny CPU Llama."""
    import yaml

    from ablator import cli
    from ablator.edit import search as search_mod

    real = search_mod.find_edit_modules

    def lookup(model, moe_experts="shared", targets="out", **path_read):
        out = real(model, moe_experts, targets=targets, **path_read)
        if targets == "out+qkv":
            out["layers_without_input_side"] = [0]
        return out

    monkeypatch.setattr(search_mod, "find_edit_modules", lookup)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    # Nothing here reads the generation budget, so the extract leaves the probe out: on the fixture it generates the
    # full 256 tokens for every held-out prompt and was most of the test's time (issue #632).
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1", "--no-probe-budget"]) == 0
    assert cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1", "--edit-targets", "out+qkv",
                     "--kernel-position", "0.5", "--kernel-half-width", "1.0", "--exclude-layers", "0"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]
    assert edit["layers_without_input_side"] == [], edit["layers_without_input_side"]
