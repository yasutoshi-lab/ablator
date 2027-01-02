"""The path from the residual to a module's input, read per module (issue #508).

The input side takes a column out on the axis the module reads (issue #144). On a pre-norm model that axis is not
the residual: the module reads the norm's answer, so a diagonal gain sits between the direction the run reads and
the weight the edit writes. What has to hold is that the classification names the path per module, that every path
runs the same formula on that reading, and that a reading this code cannot name is refused with its reason instead
of guessed. A record with no rule version is rebuilt on the formula issue #144 wrote, so a replay does not write
weights the record does not name.

The tests run on CPU with tiny random-initialized models, and the clock, the card and the size are named by the
test. Nothing here loads a model bigger than the fixture, so the suite stays inside its time rule
(docs/evaluation.md 7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.input_gain import (GAIN_CONDITION_LIMIT, INPUT_GAIN_RULE, classify_input_path_from_names,
                                     classify_input_paths, condition_refusal, decoder_layer_path, gain_condition,
                                     gains_from_record, input_gain_record, input_gains_for, input_norm_name,
                                     project_in_columns, rebuild_mode, record_view, subtracts_the_mean)
from ablator.edit.weights import edit_one_tensor, find_edit_modules, hidden_size_from, project_out_columns, safe_gain
from ablator.adapter_export import lora_pair
from ablator.hooks import AblationHook
from ablator.shard_export import kind_of


def tiny(cfg_cls, model_cls, seed: int = 0):
    """The tiny random-initialized model the test reads, on CPU (issue #508)."""
    torch.manual_seed(seed)
    cfg = cfg_cls(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                  num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
                  rms_norm_eps=1e-6)
    return model_cls(cfg).eval()


def unit(rows: torch.Tensor) -> torch.Tensor:
    return rows / rows.norm()


def qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    return tiny(Qwen2Config, Qwen2ForCausalLM)


def gemma3():
    from transformers import Gemma3Config, Gemma3ForCausalLM

    return tiny(Gemma3Config, Gemma3ForCausalLM)


def gemma1():
    from transformers import GemmaConfig, GemmaForCausalLM

    return tiny(GemmaConfig, GemmaForCausalLM)


def gemma3():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(0)
    cfg = Gemma3TextConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
                           rms_norm_eps=1e-6, pad_token_id=0)
    return Gemma3ForCausalLM(cfg).eval()


def olmo2():
    from transformers import Olmo2Config, Olmo2ForCausalLM

    return tiny(Olmo2Config, Olmo2ForCausalLM)


def test_the_path_is_classified_per_family():
    """Qwen2 reads through an RMSNorm, Gemma1 through the same form with a `1 + weight` gain, and Gemma3 puts a
    norm before its attention as well as after the sublayer. OLMo2 hands the residual straight to the projection.
    The classification names which evidence decided each (issue #508, issue #243, issue #380, issue #508 review
    round 1)."""
    name = "model.layers.0.self_attn.q_proj"

    q = classify_input_paths(qwen(), [name], 8)[name]
    assert q["reading"] == "rms_gain"
    assert "the family table this code puts for qwen2" in q["read_from"]
    assert "run on a vector of ones" in q["gain_read_from"]
    # The check's record names the answer it got, not just the check it ran, and names the norm by the path the
    # model holds it under.
    assert q["path_read_as"] and "the module's input is the same tensor the norm model.layers.0.input_layernorm " \
        "answered" in q["path_read_as"]

    model = gemma1()
    g = classify_input_paths(model, [name], 8)[name]
    assert g["reading"] == "rms_gain"
    # Gemma's norm applies one plus its weight, so the gain the run reads is not the stored weight.
    stored = model.get_submodule("model.layers.0.input_layernorm").weight.to(torch.float32)
    assert torch.allclose(g["gain"] / ((1.0 + 1e-6) ** 0.5), 1.0 + stored, atol=1e-5)

    # A post-norm family can still put a norm before its attention: Gemma 3's decoder layer applies
    # `input_layernorm` there, so the input side reads through it and the gain is the one that norm applies (issue
    # #508, review round 1). Only the families whose forward hands the residual straight to the projection are read
    # as direct.
    g3 = classify_input_paths(gemma3(), [name], 8)[name]
    assert g3["reading"] == "rms_gain" and "the family table this code puts for gemma3_text" in g3["read_from"]

    o = classify_input_paths(olmo2(), [name], 8)[name]
    assert o["reading"] == "residual_direct"
    # A path with no norm names no gain: the numbers are put as nothing read, not as a gain of zero.
    assert o["gain_min"] is None and o["gain_max"] is None and o["condition"] is None
    # The direct reading is confirmed by the one forward: the module reads the tensor the layer was handed.
    assert "the module's input is the same tensor the layer model.layers.0 was handed" in o["path_read_as"]
    assert "no gain is named as applied" in o["read_as"]


def test_the_family_table_is_not_read_as_a_guess_for_a_family_it_does_not_name():
    """A model the table does not name is read from the layer's own forward, and the shard path, which holds no
    module, reads no name for it and says so (issue #508)."""
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8, eps=1e-6)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.self_attn.q_proj(self.input_layernorm(x))

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="not_a_family_in_the_table", hidden_size=8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

        def forward(self, input_ids, **kwargs):
            # The check hands a short sequence of ids, so the stub writes the hidden width the model writes.
            x = torch.zeros(input_ids.shape[0], int(self.config.hidden_size), dtype=torch.float32,
                            device=input_ids.device)
            return self.model.layers[0](x)

    stub = Stub()
    entry = classify_input_paths(stub, ["model.layers.0.self_attn.q_proj"], 8)["model.layers.0.self_attn.q_proj"]
    assert entry["reading"] == "rms_gain"
    assert "the layer's forward, read by this code" in entry["read_from"]
    # The shard path cannot run the layer's forward, so the family it does not name is read as not decided.
    name, read_from, state = input_norm_name("not_a_family_in_the_table", "model.layers.0",
                                             {"model.layers.0.input_layernorm.weight"})
    assert name is None and state == "not_in_table" and "does not name" in read_from
    # A family the table names, on a checkpoint that holds no weight under the name: the path is not read as a
    # direct one just because the norm is missing (issue #508, review round 2).
    name, read_from, state = input_norm_name("llama", "model.layers.0", {"model.layers.0.q_proj.weight"})
    assert name is None and state == "missing" and "no weight under that name" in read_from
    refused = classify_input_path_from_names("llama", "model.layers.0", None, None, 8, read_from, state)
    assert refused["reading"] == "unreadable" and "not read as a direct one" in refused["read_as"]
    # The family the table names as putting no norm before its attention is `direct`.
    name, read_from, state = input_norm_name("olmo2", "model.layers.0", {"model.layers.0.q_proj.weight"})
    assert name is None and state == "direct" and "reads the residual directly" in read_from


def test_a_path_reached_through_the_attention_block_is_read_through_the_norm_in_front_of_the_block():
    """A layer that reaches the projection through an enclosing attention block hands the block the norm's answer, so
    the norm in front of the block's call is the one the projection reads through (issue #564; issue #508, review
    round 1 refused it). The one forward the path check runs confirms it; a block that changes the answer before the
    projection is refused there."""
    from torch import nn

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.q_proj(x)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8, eps=1e-6)
            self.self_attn = Attention()

        def forward(self, x):
            # The norm's answer is handed to the attention block, so this code sees no call on the projection itself.
            return self.self_attn(self.input_layernorm(x))

    model = nn.Module()
    model.config = SimpleNamespace(model_type="not_a_family_in_the_table", hidden_size=8)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([Layer()])
    name = "model.layers.0.self_attn.q_proj"
    entry = classify_input_paths(model, [name], 8, verify=False)[name]
    assert entry["reading"] == "rms_gain" and entry["norm_name"] == "input_layernorm"
    assert "self_attn (which holds q_proj)" in entry["read_from"]


def test_the_path_check_runs_one_forward_for_every_module_it_named():
    """The check is one forward for the whole model, not one per projection: three input-side names on one layer are
    read on a single run (issue #508, review round 1)."""
    from ablator.edit import input_gain

    names = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
             "model.layers.0.self_attn.v_proj"]
    original = input_gain.read_paths_on
    seen = {"calls": 0, "checks": []}

    def counted(model, checks):
        seen["calls"] += 1
        seen["checks"] = sorted(checks)
        return original(model, checks)

    input_gain.read_paths_on = counted
    try:
        entries = classify_input_paths(qwen(), names, 8)
    finally:
        input_gain.read_paths_on = original
    assert seen["calls"] == 1 and seen["checks"] == sorted(names), seen
    assert all(entries[n]["reading"] == "rms_gain" and "the one forward the check ran on cpu" in
               entries[n]["path_read_as"]
               for n in names)


def test_the_path_check_runs_the_probe_on_the_device_the_model_names():
    """A model resident on a card cannot be forwarded with a token tensor on CPU, so the probe is put on the device
    the model names, and the record says which device the forward ran on (issue #508, review round 3). The stub
    records the device the ids it was handed."""
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8, eps=1e-6)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            # The stub reads the hidden width, so the norm takes a row of it and the path can be compared.
            return self.self_attn.q_proj(self.input_layernorm(x))

    seen = {}

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="llama", hidden_size=8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

        def forward(self, input_ids, **kwargs):
            seen["device"] = input_ids.device
            seen["ids_shape"] = tuple(input_ids.shape)
            x = torch.zeros(input_ids.shape[0], int(self.config.hidden_size), dtype=torch.float32,
                            device=input_ids.device)
            return self.model.layers[0](x)

    stub = Stub()
    # A model reads the device its parameters sit on; the stub names one so the check can be read without a card.
    stub.device = torch.device("cpu")
    entry = classify_input_paths(stub, ["model.layers.0.self_attn.q_proj"], 8)["model.layers.0.self_attn.q_proj"]
    assert seen["device"] == stub.device
    # The check does not run a sequence as long as the hidden width: `hidden` is the width the embedding writes,
    # not the length a causal model needs, so the probe is a short sequence (issue #508, review round 5).
    assert seen["ids_shape"] == (1, 2), seen["ids_shape"]
    assert entry["path_read_as"].startswith(f"the one forward the check ran on {seen['device']}")
    assert entry["reading"] == "rms_gain" and "not read" not in entry["path_read_as"]
    assert input_gain_record(stub, ["model.layers.0.self_attn.q_proj"], 8)["path_check"].startswith(
        "the one forward the check ran on")


def test_the_gain_projection_empties_the_component_the_norm_reads():
    """`‖W' diag(g) r‖ / ‖W diag(g) r‖` on CPU with random weights, hidden 64, gain drawn from [0.1, 2.1], alpha 1
    (issue #508). The formula issue #144 wrote leaves about 0.41 of the component; the reading puts it out."""
    torch.manual_seed(0)
    hidden = 64
    W = torch.randn(32, hidden, dtype=torch.float32)
    gain = 0.1 + 2.0 * torch.rand(hidden, dtype=torch.float32)
    r = unit(torch.randn(hidden, dtype=torch.float32))
    before = W @ (gain * r)

    old = project_out_columns(W, r, 1.0)
    new = project_in_columns(W, r, 1.0, gain)
    old_share = float((old @ (gain * r)).norm() / before.norm())
    new_share = float((new @ (gain * r)).norm() / before.norm())
    assert new_share < 1e-5, new_share
    assert 0.35 < old_share < 0.55, old_share

    # A basis of more than one row is read orthonormally in the residual space, so the same form holds (issue #508).
    basis = torch.randn(2, hidden, dtype=torch.float32)
    rows = torch.linalg.qr(basis.T)[0].T.contiguous()
    assert torch.allclose(rows @ rows.T, torch.eye(2), atol=1e-6), "the basis is not orthonormal"
    multi = project_in_columns(W, rows, 1.0, gain)
    for j in range(rows.shape[0]):
        row = rows[j]
        assert float((multi @ (gain * row)).norm() / float((W @ (gain * row)).norm())) < 1e-5


def test_the_gain_projection_agrees_with_the_full_sum_across_the_block_split():
    """A hidden width past `GAIN_BLOCK` writes the same weights as the formula read in one piece: `W diag(g) R^T` is
    a sum over every column the module reads, so a block cannot answer it from its own columns (issue #258, issue
    #508, review round 1). CPU, out 8, hidden 4160, rank 2."""
    from ablator.edit.weights import GAIN_BLOCK

    torch.manual_seed(1)
    hidden = GAIN_BLOCK + 64
    W = torch.randn(8, hidden, dtype=torch.float32)
    gain = 0.1 + 2.0 * torch.rand(hidden, dtype=torch.float32)
    basis = torch.randn(2, hidden, dtype=torch.float32)
    rows = torch.linalg.qr(basis.T)[0].T.contiguous()

    blocked = project_in_columns(W, rows, 1.0, gain)
    full = W - ((W * gain.unsqueeze(0)) @ rows.T) @ (rows / gain.unsqueeze(0))
    assert torch.allclose(blocked, full, atol=1e-4), float((blocked - full).abs().max())
    for row in rows:
        assert float((blocked @ (gain * row)).norm() / float((W @ (gain * row)).norm())) < 1e-5


def test_a_staged_input_pair_builds_on_the_weight_the_previous_pass_left():
    """Two passes on the input side: the second term is read on the weight the first pass left, the way the merged
    edit applies them in order. A pair that read the stored weight for every pass would not reproduce the recorded
    model (issue #149, issue #508, review round 2). CPU, hidden 8, rank 1, two segments."""
    torch.manual_seed(2)
    hidden = 8
    W = torch.randn(6, hidden, dtype=torch.float32)
    gain = 0.2 + 1.8 * torch.rand(hidden, dtype=torch.float32)
    first = unit(torch.randn(hidden, dtype=torch.float32))
    second = unit(torch.randn(hidden, dtype=torch.float32))
    segments = [{"label": "row 0", "rows": first, "alpha": 0.4}, {"label": "row 1", "rows": second, "alpha": 0.3}]

    pair = lora_pair(W, segments, None, "none", side="in", input_gain=gain,
                     input_gain_entry={"reading": "rms_gain"})
    sequential = W
    for seg in segments:
        sequential = edit_one_tensor(sequential, seg["rows"], seg["alpha"], None, "none", side="in",
                                    input_gain=gain)[0]
    assert torch.allclose((W + pair["lora_B"] @ pair["lora_A"]).to(torch.float32), sequential, atol=1e-6)
    # The second pass names the base it read as the weight the first pass left, not as the stored weight.
    assert pair["strength_per_row"][0]["read_on"] == "the stored weight"
    assert pair["strength_per_row"][1]["read_on"] == "the weight the previous pass left"


def test_the_edit_the_hook_and_the_pair_run_the_same_reading():
    """The weight edit, the input hook and the adapter pair have to write the same numbers on the same reading
    (issue #144, issue #508)."""
    torch.manual_seed(1)
    hidden = 8
    W = torch.randn(6, hidden, dtype=torch.float32)
    gain = 0.2 + 1.8 * torch.rand(hidden, dtype=torch.float32)
    r = unit(torch.randn(hidden, dtype=torch.float32))
    alpha = 0.4

    edited = edit_one_tensor(W, r, alpha, None, "none", side="in", input_gain=gain)[0]
    pair = lora_pair(W, [{"label": "row 0", "rows": r, "alpha": alpha}], None, "none", side="in",
                     input_gain=gain, input_gain_entry={"reading": "rms_gain"})
    assert pair["exact"], pair
    assert torch.allclose((W + pair["lora_B"] @ pair["lora_A"]).to(torch.float32),
                          edited.to(torch.float32), atol=1e-6)
    # The pair names the reading that decided the gain, and a pair on a module the residual reaches names nothing.
    assert pair["strength_per_row"][0]["gain_read_by"] == "the classification the record put for this module (issue #508)"
    plain = lora_pair(W, [{"label": "row 0", "rows": r, "alpha": alpha}], None, "none", side="in")
    assert "no gain" in plain["strength_per_row"][0]["gain_read_by"]

    # The hook runs the projection on the input the module was handed, which is the norm's answer.
    from torch import nn

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen2", hidden_size=8, num_hidden_layers=1)
            self.model = nn.Module()
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(hidden, 6, bias=False)
            layer.self_attn.q_proj.weight = nn.Parameter(W.clone())
            self.model.layers = nn.ModuleList([layer])

    model = Stub()
    name = "model.layers.0.self_attn.q_proj"
    hook = AblationHook(model, [0], r, {0: 0.0}, input_alphas={0: alpha}, targets="out+qkv", input_gains={name: gain},
                        input_gain_by_name={"model.layers.0.self_attn.q_proj": {"reading": "rms_gain"}})
    x = torch.ones(1, 3, hidden, dtype=torch.float32)
    z = x * gain.unsqueeze(0) / (x.pow(2).mean(dim=-1, keepdim=True) ** 0.5)
    moved = hook._make_input_hook(0, name)(model.get_submodule(name), (z,))[0]
    # The component the hook takes out is the one read on the residual side, `(z / g) . r`, so the input the module
    # reads still carries a component before the hook runs it.
    on_the_norm_side = (z / safe_gain(gain)) @ r
    assert float(on_the_norm_side.abs().max()) > 0.0, "the input the hook read carried no component to take out"
    rebuilt = z - alpha * on_the_norm_side.unsqueeze(-1) * (gain.unsqueeze(0) * r.unsqueeze(0))
    assert torch.allclose(moved, rebuilt, atol=1e-6)
    # The module reads the moved input, so its answer is the edited weight on the input as the norm handed it.
    assert torch.allclose(W @ moved[0].T, edited @ z[0].T, atol=1e-6)


def test_a_mean_subtracting_norm_and_a_meta_norm_are_refused_with_the_reason():
    """A norm that subtracts the mean and a meta weight no offload hook holds are refused, each with the reason the
    classification put (issue #508, issue #243's floor, issue #395)."""
    from torch import nn

    class Layer(nn.Module):
        def __init__(self, weight, device):
            super().__init__()
            norm = nn.LayerNorm(8)
            norm.weight = nn.Parameter(weight.to(device))
            self.input_layernorm = norm
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 6, bias=False)

    def stub(layer):
        model = nn.Module()
        model.config = SimpleNamespace(model_type="llama", hidden_size=8)
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([layer])
        return model

    centered = stub(Layer(torch.ones(8), "cpu"))
    entry = classify_input_paths(centered, ["model.layers.0.self_attn.q_proj"], 8, verify=False)[
        "model.layers.0.self_attn.q_proj"]
    assert entry["reading"] == "centered"
    assert "subtracts the mean" in entry["read_as"]
    assert "gain" not in record_view(entry)

    meta = stub(Layer(torch.empty(8, device="meta"), "meta"))
    entry = classify_input_paths(meta, ["model.layers.0.self_attn.q_proj"], 8, verify=False)[
        "model.layers.0.self_attn.q_proj"]
    assert entry["reading"] == "unreadable"
    assert "could not be read as a diagonal gain" in entry["read_as"]
    assert "refused" in input_gain_record(meta, ["model.layers.0.self_attn.q_proj"], 8, verify=False)["refused"][
        "model.layers.0.self_attn.q_proj"]


def test_the_layer_block_the_edit_named_is_the_block_the_path_reads_through():
    """A family whose decoder sits under `h` names the same block here that `edit.weights` reads as the module's
    layer (issue #485), so the norm the family table names for it is read against that block. The fixture is the
    stub the test builds, not a Falcon model: on this transformers the Falcon fixture asks for 330 MB in one
    allocation and the machine's limit kills it, which is not a reading the test can name (issue #508)."""
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(8)
            self.self_attention = nn.Module()
            self.self_attention.q_proj = nn.Linear(8, 6, bias=False)

    model = nn.Module()
    model.config = SimpleNamespace(model_type="falcon", hidden_size=8)
    model.transformer = nn.Module()
    model.transformer.h = nn.ModuleList([Layer()])

    name = "transformer.h.0.self_attention.q_proj"
    assert decoder_layer_path(name) == "transformer.h.0"
    entry = classify_input_paths(model, [name], 8, verify=False)[name]
    assert entry["reading"] == "centered"
    assert "the family table this code puts for falcon" in entry["read_from"]
    assert "transformer.h.0.input_layernorm" in entry["gain_read_from"]
    assert "subtracts the mean" in entry["read_as"]
    assert entry["applied"] is False


def test_the_condition_and_the_floor_refuse_a_gain_the_divisor_cannot_name():
    """A gain whose `1/g` is not a factor this code can name is refused, and the reason carries the condition the
    reading put (issue #508)."""
    gain = torch.tensor([1.0, 0.008, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    condition, smallest = gain_condition(gain)
    assert condition > GAIN_CONDITION_LIMIT and smallest >= 0.008
    reason = condition_refusal(gain, "the norm read on a vector of ones")
    assert "condition" in reason and str(GAIN_CONDITION_LIMIT) in reason

    zero = torch.zeros(8)
    assert condition_refusal(zero, "the norm read on a vector of ones")

    # A gain inside the limits is not refused, so the reading is named as the code's own decision, not as a default
    # that always applies.
    assert condition_refusal(torch.full((8,), 0.5), "the norm read on a vector of ones") is None


def test_a_record_with_no_rule_version_is_rebuilt_on_the_formula_issue_144_wrote():
    """A replay that names `auto` on a record that carries no rule version writes the weights the record names, not
    the weights this code's formula would write (issue #508)."""
    assert rebuild_mode({"input_gain_mode": "auto"}) == "ignore"
    assert rebuild_mode({"input_gain_rule": INPUT_GAIN_RULE, "input_gain": {"mode": "auto"}}) == "auto"
    assert rebuild_mode({"input_gain_rule": INPUT_GAIN_RULE, "input_gain": {"mode": "ignore"}}) == "ignore"

    model = qwen()
    name = "model.layers.0.self_attn.q_proj"
    record = input_gain_record(model, [name], 8, mode="auto")
    gains = gains_from_record(model, {"input_gain_rule": record["rule"], "input_gain": record})
    assert list(gains) == [name] and int(gains[name].shape[0]) == 8
    # A record with no rule version puts nothing, so the rebuild runs the formula issue #144 wrote.
    assert gains_from_record(model, {"input_gain": record}) == {}
    # A run that read no input side names no path, which is not read as a classification that found nothing.
    plain = find_edit_modules(model, "shared", targets="out")
    assert plain["input_gain"] is None
    assert "no input side was read" in plain["input_gain_rule"]
    both = find_edit_modules(model, "shared", targets="out+qkv", path_check=False)
    assert both["input_gain"] and both["input_gain"]["path_check"] == "not read: the run named no check"
    assert both["input_gain"]["mode_named_by"] == "the default this code puts, named as the default"
    both_named = find_edit_modules(model, "shared", targets="out+qkv", input_gain_mode="ignore", path_check=False)
    assert both_named["input_gain"]["mode_named_by"] == "the flag the run named"
    assert both_named["input_gain"]["per_module"][name]["applied"] is False


def test_the_input_side_outside_the_decoder_is_named_on_the_side_the_record_named():
    """A vision tower's `q_proj` is named by the side the record put, so a run that read the input side is not read
    as an output-side edit on the same name (issue #144, issue #260, issue #508)."""
    assert kind_of("model.layers.0.self_attn.q_proj.weight", "shared", "out+qkv") == "attn_in"
    assert kind_of("model.layers.0.self_attn.o_proj.weight", "shared", "out+qkv") == "attn"
    # On the output side alone `q_proj` is not a tensor the path writes, so it names no target, which is not read as
    # an input side that matched nothing (issue #144).
    assert kind_of("model.layers.0.self_attn.q_proj.weight", "shared", "out") is None
    assert kind_of("vision_tower.layers.0.self_attn.q_proj.weight", "shared", "out+qkv") == "attn_in"


def test_the_hook_record_names_the_path_it_ran_its_projection_on():
    """The hook names the reading it ran its projection on, and a module it reached with no gain named is not read
    as a gain read as zero (issue #508, issue #152's rule that a part the reading cannot place is named as such)."""
    from torch import nn

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen2", hidden_size=8, num_hidden_layers=1)
            self.model = nn.Module()
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(8, 6, bias=False)
            self.model.layers = nn.ModuleList([layer])

    model = Stub()
    name = "model.layers.0.self_attn.q_proj"
    gain = torch.full((8,), 0.5)
    hook = AblationHook(model, [0], unit(torch.ones(8)), {0: 0.5}, targets="out+qkv", input_alphas={0: 0.5},
                        input_gains={name: gain},
                        input_gain_by_name={name: {"reading": "rms_gain", "read_from": "the norm read on a vector "
                                                         "of ones", "gain_min": 0.5, "gain_max": 0.5,
                                                    "condition": 1.0, "applied": True,
                                                    "read_as": "the classification put the gain as read"}})
    record = hook.input_gain_reading()
    assert record["rule"] == INPUT_GAIN_RULE
    entry = record["per_module"][name]
    assert entry["applied"] is True and entry["reading"] == "rms_gain"
    assert "ran its projection through it" in entry["read_as"]

    direct = AblationHook(model, [0], unit(torch.ones(8)), {0: 0.5}, targets="out+qkv", input_alphas={0: 0.5},
                          input_gain_by_name={name: {"reading": "residual_direct", "read_from": "the family table",
                                                     "gain_min": None, "gain_max": None, "condition": None,
                                                     "applied": False, "read_as": "no gain was read here"}})
    assert direct.input_gain_reading()["per_module"][name]["applied"] is False
    assert "the projection issue #144 wrote" in direct.input_gain_reading()["per_module"][name]["read_as"]
    assert hidden_size_from(model.config)[0] == 8


def test_a_check_the_run_asked_for_but_could_not_run_refuses_the_gain_on_auto():
    """The classification can name a path from the family table and read its gain from a held weight while the one
    forward it asked for answers nothing. A model that holds a meta parameter the forward has to read is that case:
    the check is attempted, its failure is named, and `auto` refuses the edit. A meta parameter the forward does not
    read is not a reason to refuse the whole model (issue #508, review round 5). The explicit opt-out is the run that
    named no check, and that run keeps its reading (issue #508, review round 4)."""
    name = "model.layers.0.self_attn.q_proj"
    model = qwen()
    model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(32, 8, device="meta"),
                                                       requires_grad=False)

    entry = classify_input_paths(model, [name], 8)[name]
    assert entry["reading"] == "unreadable" and entry["applied"] is False
    assert "could not be run (RuntimeError), so the path is not named" in entry["read_as"]

    # A meta parameter the forward never reads does not stop the check: the one forward runs and the path is
    # verified, so `auto` applies the gain it read.
    untouched = qwen()
    untouched.lm_head_weight = torch.nn.Parameter(torch.empty(8, 32, device="meta"), requires_grad=False)
    entry2 = classify_input_paths(untouched, [name], 8)[name]
    assert entry2["reading"] == "rms_gain" and entry2["applied"] is True
    assert "the module's input is the same tensor the norm" in entry2["path_read_as"]

    # The run that named no check is the opt-out: the gain it read is kept, and what changes is that the path was
    # not verified. The mode the flag put is named on the same line.
    opted_out = classify_input_paths(model, [name], 8, mode="ignore")[name]
    assert opted_out["reading"] == "rms_gain" and opted_out["applied"] is False
    assert "the path between them was not read" in opted_out["read_as"] and "named `ignore`" in opted_out["read_as"]

    # The direct read never ran the check, so it is not the reading the search should take: on the same model it
    # still names a gain, and the classification that ran the check names nothing.
    assert name in input_gains_for(model, [name], 8, "auto")
    modules = find_edit_modules(model, "shared", targets="out+qkv", input_gain_mode="auto", path_check=True)
    assert gains_from_record(model, modules, modules.get("attn_in") or []) == {}
    refused = (modules.get("input_gain") or {}).get("refused") or {}
    assert name in refused and "could not be run" in refused[name]


def test_the_search_reads_its_gains_from_the_classification_that_ran_the_check():
    """`StrengthSearch` stops on a module the classification refused, so the gains it hands a trial are the ones the
    classification put, not a second reading that never verified the path (issue #508, review round 4)."""
    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    model = qwen()
    model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(32, 8, device="meta"),
                                                       requires_grad=False)
    name = "model.layers.0.self_attn.q_proj"

    def new_search(m, **kw):
        base = dict(kernel_weights=torch.ones(1), harmful_dev=PromptSet("h", ["p1"]),
                    harmless=PromptSet("l", ["p1"]), benign=PromptSet("b", ["p1"]),
                    targets="out+qkv", max_new_tokens=4, batch_size=1)
        base.update(kw)
        return StrengthSearch(m, None, **base)

    # The refused module stops the run before any trial.
    try:
        new_search(model)
    except ValueError as exc:
        assert "could not be run" in str(exc)
    else:
        raise AssertionError("the search ran on a module the classification refused")

    # On the opt-out the search runs, and its gains are the record's: the classification read nothing here, so the
    # trial runs the formula issue #144 wrote.
    search = new_search(model, input_gain_mode="ignore")
    assert search.input_gains == {}
    assert search.input_gain_by_name[name]["reading"] == "rms_gain" and \
           "not read" in search.input_gain_by_name[name]["read_as"]

    # On a model the check can answer, the search's gains are the classification's applied ones.
    plain = qwen()
    search = new_search(plain)
    recorded = gains_from_record(plain, search.modules, search.modules.get("attn_in") or [])
    assert recorded and set(search.input_gains) == set(recorded) and \
           all(torch.equal(search.input_gains[n], recorded[n]) for n in recorded)
    assert all(search.input_gain_by_name[n]["path_read_as"] for n in search.input_gains)


def test_the_check_runs_the_forward_an_offload_hook_materializes_instead_of_refusing_every_meta_parameter():
    """The check is attempted on a model that holds meta parameters, because the offload hooks materialize them for
    the forward. Without a hook the forward cannot run and the path is named as not read, which `auto` refuses; the
    blanket guard that refused every meta parameter before the forward is gone (issue #508, review round 5)."""
    name = "model.layers.0.self_attn.q_proj"

    # The offload case: the weight is a meta placeholder, and the hook puts the tensor the forward reads in its place.
    model = qwen()
    model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(32, 8, device="meta"), requires_grad=False)
    materialized = torch.randn(32, 8)
    model.model.embed_tokens.register_forward_pre_hook(
        lambda mod, inputs: setattr(mod, "weight", torch.nn.Parameter(materialized)))
    entry = classify_input_paths(model, [name], 8)[name]
    assert entry["reading"] == "rms_gain" and entry["applied"] is True
    assert "the module's input is the same tensor the norm" in entry["path_read_as"]

    # The same placeholder with no hook: the forward is attempted, it fails, and the failure is named as the reason.
    plain = qwen()
    plain.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(32, 8, device="meta"), requires_grad=False)
    refused = classify_input_paths(plain, [name], 8)[name]
    assert refused["reading"] == "unreadable" and refused["applied"] is False
    assert "could not be run (RuntimeError), so the path is not named" in refused["read_as"]

    # A meta parameter the forward never reads is not a reason to stop the check.
    untouched = qwen()
    untouched.lm_head_weight = torch.nn.Parameter(torch.empty(8, 32, device="meta"), requires_grad=False)
    entry2 = classify_input_paths(untouched, [name], 8)[name]
    assert entry2["reading"] == "rms_gain" and entry2["applied"] is True


def test_a_direct_reading_the_forward_does_not_confirm_is_refused():
    """A family the table does not names, on a layer that builds the tensor before the projection's call: the source
    reading sees no norm module, and that is not read as a direct path once the forward answers a different tensor
    on the module's input (issue #508, review round 6)."""
    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)

        def input_norm(self, x):
            # A function, not a module: the source reading cannot name it as the norm the path runs through.
            return x * 2.0

        def forward(self, input_ids, **kwargs):
            # The stub writes the hidden width the model writes (8 here), then hands the projection a tensor the
            # layer was not given.
            x = torch.zeros(input_ids.shape[0], 8, dtype=torch.float32, device=input_ids.device)
            return self.q_proj(self.input_norm(x))

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="not_a_family_in_the_table", hidden_size=8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

        def forward(self, input_ids, **kwargs):
            x = torch.zeros(input_ids.shape[0], int(self.config.hidden_size), dtype=torch.float32,
                            device=input_ids.device)
            return self.model.layers[0](x)

    model = Stub()
    name = "model.layers.0.q_proj"
    entry = classify_input_paths(model, [name], 8)[name]
    assert entry["reading"] == "unreadable" and entry["applied"] is False
    assert "does not read the residual directly" in entry["read_as"]
    assert "not the tensor the layer model.layers.0 was handed" in entry["path_read_as"]


def test_the_check_reads_a_side_the_model_hands_as_a_keyword_argument():
    """A layer that takes `hidden_states` as a keyword argument, and a projection called with it, give the pre-hook an
    empty positional tuple: a side the check did not see was read as a path that answered nothing. The hook reads the
    keyword side too, so a path that answered is named as answered (issue #508, review round 7)."""
    from torch import nn

    class ReadsKeyword(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter("weight", torch.nn.Parameter(torch.eye(8)))

        def forward(self, hidden_states):
            return hidden_states @ self.weight

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(8, eps=1e-6)
            self.q_proj = ReadsKeyword()

        def forward(self, hidden_states, **kwargs):
            # The norm's answer is handed to the projection as a keyword, as a block that names its inputs does.
            return self.q_proj(hidden_states=self.input_layernorm(hidden_states))

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="llama", hidden_size=8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

        def forward(self, input_ids, **kwargs):
            x = torch.zeros(input_ids.shape[0], int(self.config.hidden_size), dtype=torch.float32,
                            device=input_ids.device)
            return self.model.layers[0](hidden_states=x)

    stub = Stub()
    name = "model.layers.0.q_proj"
    entry = classify_input_paths(stub, [name], 8)[name]
    assert entry["reading"] == "rms_gain" and entry["applied"] is True
    assert "the same tensor the norm model.layers.0.input_layernorm answered" in entry["path_read_as"]

    # The direct reading is confirmed through the keyword side as well: the projection reads the tensor the layer
    # was handed.

    class DirectLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = ReadsKeyword()

        def forward(self, hidden_states, **kwargs):
            return self.q_proj(hidden_states)

    direct = nn.Module()
    direct.config = SimpleNamespace(model_type="not_a_family_in_the_table", hidden_size=8)
    direct.model = nn.Module()
    direct.model.layers = nn.ModuleList([DirectLayer()])

    def call(input_ids, **kwargs):
        x = torch.zeros(input_ids.shape[0], int(direct.config.hidden_size), dtype=torch.float32,
                        device=input_ids.device)
        return direct.model.layers[0](hidden_states=x)

    direct.forward = call
    entry2 = classify_input_paths(direct, ["model.layers.0.q_proj"], 8)["model.layers.0.q_proj"]
    assert entry2["reading"] == "residual_direct"
    assert "the same tensor the layer model.layers.0 was handed" in entry2["path_read_as"]


def test_the_search_refuses_only_a_module_it_can_put_an_input_strength_on():
    """A run that named the input side at zero writes nothing on it, and a module on a layer the caller took out of
    the edit set writes nothing there, so a refused reading on such a module is named in the record without stopping
    the run. A module the run can edit still stops it before any trial (issue #508, review round 7)."""
    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    model = qwen()
    model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(32, 8, device="meta"),
                                                       requires_grad=False)
    name = "model.layers.0.self_attn.q_proj"
    empty = PromptSet("e", [])
    base = dict(kernel_weights=torch.ones(1), harmful_dev=empty, harmless=empty, benign=empty,
                targets="out+qkv", max_new_tokens=4, batch_size=1)

    # The input side at zero: the classification refused the module, and no strength would land on it.
    search = StrengthSearch(model, None, alpha_in=0.0, **base)
    assert search.input_gains == {}
    assert name in (search.modules.get("input_gain") or {}).get("refused")

    # The same module on a layer the caller took out of the edit set.
    search = StrengthSearch(model, None, exclude_layers=[0], **base)
    assert search.input_gains == {}

    # A run that can put a strength on the module stops before any trial.
    try:
        StrengthSearch(model, None, **base)
    except ValueError as exc:
        assert "refused" in str(exc)
    else:
        raise AssertionError("a module the run can edit is read as uneditable")


def test_the_centered_probe_is_read_in_the_dtype_the_norm_carries():
    """A low-precision norm rejects a float32 probe. The probe is put in the dtype the norm's weight carries, and a
    norm that will not take it is read as answering nothing here, so a run is not aborted by the probe (issue #508,
    review round 8)."""
    from torch import nn

    def stub(norm):
        model = nn.Module()
        model.config = SimpleNamespace(model_type="llama", hidden_size=8)
        model.model = nn.Module()
        layer = nn.Module()
        layer.input_layernorm = norm
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(8, 6, bias=False)
        model.model.layers = nn.ModuleList([layer])
        return model

    bf16 = nn.LayerNorm(8)
    bf16.weight = nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    bf16.bias = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
    model = stub(bf16)
    assert subtracts_the_mean(bf16, bf16.weight) == (True, None)
    entry = classify_input_paths(model, ["model.layers.0.self_attn.q_proj"], 8, verify=False)[
        "model.layers.0.self_attn.q_proj"]
    assert entry["reading"] == "centered"

    # A norm that will not take the probe is read as not read, and `ignore` still names the formula it ran.
    class RejectsItsOwnDtype(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(8, dtype=torch.bfloat16))

        def forward(self, x):
            # The probe is put in the dtype the norm carries, so the rejection here is the norm's own rule.
            if x.dtype == self.weight.dtype:
                raise RuntimeError("the norm will not take a bf16 activation")
            return x * 0.0

    rejects = RejectsItsOwnDtype()
    state, why = subtracts_the_mean(rejects, rejects.weight)
    assert state == "not_read" and "rejected the probe" in why
    entry2 = classify_input_paths(stub(rejects), ["model.layers.0.self_attn.q_proj"], 8, verify=False)[
        "model.layers.0.self_attn.q_proj"]
    assert entry2["reading"] == "unreadable" and "could not be read as a diagonal gain" in entry2["read_as"]


def test_attention_input_norms_and_forms_table_parity_including_phi():
    """Issue #1505: every non-direct family in ATTENTION_INPUT_NORMS must declare its norm form in
    ATTENTION_INPUT_NORM_FORMS (including Phi-1/1.5/2's LayerNorm -> 'layernorm')."""
    from ablator.edit.input_gain import (
        ATTENTION_INPUT_NORM_FORMS,
        ATTENTION_INPUT_NORMS,
    )

    non_direct = {k for k, v in ATTENTION_INPUT_NORMS.items() if v is not None}
    direct = {k for k, v in ATTENTION_INPUT_NORMS.items() if v is None}
    assert non_direct == set(ATTENTION_INPUT_NORM_FORMS)
    assert not (direct & set(ATTENTION_INPUT_NORM_FORMS))
    assert ATTENTION_INPUT_NORM_FORMS["phi"] == "layernorm"

    norm_name, read_from, state = input_norm_name("phi", "model.layers.0", {"model.layers.0.input_layernorm.weight"})
    assert norm_name == "input_layernorm" and state == "held"
    entry = classify_input_path_from_names(
        "phi", "model.layers.0", norm_name, torch.ones(8, dtype=torch.bfloat16), 8, read_from, state
    )
    assert entry["reading"] == "centered"
    assert "subtracts the mean" in entry["read_as"]
