"""The residual-stream hook, read as the intervention AbliteratedOutTheBox puts (issue #137).

The sublayer hook projects one module's output update, which is the weight edit on that module. The residual hook
reads the residual the decoder layer put, so it reaches the summed side a MoE layer returns, and it writes no
weight. What has to hold is that the record names which reading ran, that a hook that fired nowhere is refused
rather than left as a silent no-op, that a floor the run named is read as the side that decided it, and that the
two readings give different numbers on the same model.

"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.hooks import AblationHook, ResidualStreamHook

HIDDEN = 4


class TinyLayer(nn.Module):
    """A decoder layer that puts the residual as the first element of its output (issue #137)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.down_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)

    def forward(self, x):
        return (x + self.o_proj(self.down_proj(x)),)


class TinyModel(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()
        self.config = {"hidden_size": hidden, "num_hidden_layers": layers}
        self.layers = nn.ModuleList([TinyLayer(hidden) for _ in range(layers)])

    def forward(self, x):
        for layer in self.layers:
            out = layer(x)
            x = out[0] if isinstance(out, tuple) else out
        return x


def test_the_residual_hook_reads_the_residual_the_layer_put_and_writes_no_weight():
    model = TinyModel(HIDDEN, 2)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.0)
        model.layers[0].o_proj.weight.fill_(0.0)
        model.layers[0].o_proj.bias.fill_(0.0)
        direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        hook = ResidualStreamHook(model, [0], direction, {0: 1.0}).attach()
        out = model(x)
        hook.remove()
    # The module's own output is zeroed, so the residual is the input: the hook took the direction component out
    # of it, and the record names the reading as inference time only.
    assert float(out[0][0]) == pytest.approx(0.0)
    record = hook.record()
    assert record["weights_written"] is False and "inference time" in record["read_at"]
    assert record["fired_per_layer"]["0"] == 1 and record["never_fired"] == []
    assert "the run named no floor" in record["floor_named_by"]
    assert record["operation"] == "removal"
    assert "sum the layer returned" in record["compared_with"]


def test_the_floor_the_run_named_decides_what_is_taken_out():
    model = TinyModel(HIDDEN, 1)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
        hook = ResidualStreamHook(model, [0], direction, {0: 1.0}, floor=0.5).attach()
        above = model(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        below = model(torch.tensor([[0.4, 0.0, 0.0, 0.0]]))
        hook.remove()
    # The part past the floor is taken out; a row under the floor keeps its component, so it is not read as a
    # negative removal.
    assert float(above[0][0]) == pytest.approx(0.5)
    assert float(below[0][0]) == pytest.approx(0.4)
    record = hook.record()
    assert record["floor"] == 0.5 and "the floor the run named" in record["floor_named_by"]
    assert record["fired_per_layer"]["0"] == 2


def test_the_residual_reading_and_the_sublayer_reading_are_different_numbers():
    """The sublayer hook projects one module's output update; the residual hook reads the sum the layer put.

    On a layer whose input carries a component on the direction, the two cannot give the same number: the residual
    reading takes the input's component out too, and the record names the two readings apart (issue #137, #132).
    """
    model = TinyModel(HIDDEN, 1)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.layers[0].o_proj.weight[0, 0] = 1.0
        direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        sublayer = AblationHook(model, [0], direction, {0: 1.0}, normalize=False).attach()
        through_sublayer = model(x)
        sublayer.remove()

        residual = ResidualStreamHook(model, [0], direction, {0: 1.0}).attach()
        through_residual = model(x)
        residual.remove()

    # The module put nothing on the direction after the sublayer reading, but the residual it returned still
    # carries the input's component, so the two readings differ.
    assert float(through_sublayer[0][0]) == pytest.approx(1.0)
    assert float(through_residual[0][0]) == pytest.approx(0.0)
    assert "one module's output update" in residual.record()["compared_with"]


def test_a_layer_that_puts_something_other_than_the_residual_first_is_named_as_not_read():
    class LogitsFirst(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.down_proj = nn.Linear(hidden, hidden)

        def forward(self, x):
            return (self.down_proj(x).T, x + self.down_proj(x))

    model = nn.Module()
    model.config = {"hidden_size": HIDDEN, "num_hidden_layers": 1}
    model.layers = nn.ModuleList([LogitsFirst(HIDDEN)])
    hook = ResidualStreamHook(model, [0], torch.tensor([1.0, 0.0, 0.0, 0.0]), {0: 1.0}).attach()
    with torch.no_grad():
        # The hook is attached on the layer module, so the layer's own output is what the record reads.
        model.layers[0](torch.ones(1, HIDDEN))
    hook.remove()
    assert hook.fired.get(0) is None and "last dim" in hook.record()["not_read"][0]["read_as"]
    assert "fired nowhere" in hook.silent_noop_reason()


def test_a_model_that_puts_no_layer_container_answers_no_residual():
    model = nn.Module()
    model.config = {"hidden_size": HIDDEN}
    with pytest.raises(ValueError) as exc:
        ResidualStreamHook(model, [0], torch.ones(HIDDEN), {0: 1.0}).attach()
    assert "no layer container" in str(exc.value) and "silent no-op" in str(exc.value)

    # A wrapper model puts its layers on the text block, so the hook reads the container the model carries and
    # names which one answered.
    class Wrapper(nn.Module):
        def __init__(self, hidden: int, layers: int):
            super().__init__()
            self.config = {"hidden_size": hidden, "num_hidden_layers": layers}
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList([TinyLayer(hidden) for _ in range(layers)])

    wrapper = Wrapper(HIDDEN, 1)
    hook = ResidualStreamHook(wrapper, [0], torch.ones(HIDDEN), {0: 1.0}).attach()
    assert len(hook.record()["layers_reached"]) == 1
    hook.remove()


def test_the_record_names_the_container_that_put_the_layers():
    # A decoder model puts its layers on the base model, so the hook reads `model.model.layers` and names which
    # container answered. Reading only `model.layers` would find nothing on a model that carries them elsewhere.
    base = TinyModel(HIDDEN, 1)
    outer = nn.Module()
    outer.config = base.config
    outer.model = base
    hook = ResidualStreamHook(outer, [0], torch.ones(HIDDEN), {0: 1.0}).attach()
    with torch.no_grad():
        base.layers[0](torch.ones(1, HIDDEN))
    hook.remove()
    record = hook.record()
    assert record["layers_read_through"] == "the base model the wrapper holds"
    assert record["fired_per_layer"]["0"] == 1

    # The text block is a different container, and is named as the side that put the layers.
    wrapper = nn.Module()
    inner = nn.Module()
    inner.layers = nn.ModuleList([TinyLayer(HIDDEN)])
    wrapper.language_model = inner
    wrapper.config = {"hidden_size": HIDDEN, "num_hidden_layers": 1}
    hook = ResidualStreamHook(wrapper, [0], torch.ones(HIDDEN), {0: 1.0}).attach()
    with torch.no_grad():
        inner.layers[0](torch.ones(1, HIDDEN))
    hook.remove()
    assert hook.record()["layers_read_through"] == "the text block the model puts"


def test_a_layer_past_the_model_is_not_read_as_a_layer_the_hook_reached():
    model = TinyModel(HIDDEN, 2)
    hook = ResidualStreamHook(model, [0, 5], torch.ones(HIDDEN), {0: 1.0, 5: 1.0}).attach()
    with torch.no_grad():
        model.layers[0](torch.ones(1, HIDDEN))
    hook.remove()
    record = hook.record()
    assert record["fired_per_layer"]["0"] == 1 and record["never_fired"] == ["5"]
    assert any("puts 2 layers" in e["read_as"] for e in record["not_read"])


def test_the_run_refuses_a_residual_reading_that_fired_nowhere(monkeypatch):
    import ablator.sufficiency as sufficiency

    model = TinyModel(HIDDEN, 1)
    monkeypatch.setattr(sufficiency, "plain_generate", lambda m, t, p, b, s: ["answer"])
    arm = {"name": "arm", "label": "arm", "layer": 0, "alpha": 1.0, "vector": torch.ones(HIDDEN)}
    with pytest.raises(ValueError) as exc:
        sufficiency._generate_side(model, None, ["p"], arm, "addition", None, 1, 1, residual_hook=True)
    assert "fired nowhere" in str(exc.value)

    # A reading that fired names the intervention it ran on, so the card can see which side the rate was read on.
    def read_with_forward(m, t, p, b, s):
        with torch.no_grad():
            m(torch.ones(1, HIDDEN))
        return ["answer"]

    monkeypatch.setattr(sufficiency, "plain_generate", read_with_forward)
    records: list[dict] = []
    sufficiency._generate_side(model, None, ["p"], arm, "addition", None, 1, 1, residual_hook=True,
                               hook_records=records)
    assert records[0]["arm"] == "arm" and records[0]["record"]["fired_per_layer"]["0"] == 1
    assert "inference time only" in records[0]["record"]["read_at"]

    # The matched dense control is a scale, not a direction, so it runs as the scaled identity on the residual, the
    # same side the sublayer path reads it on. The record names which side ran, and the control fires rather than
    # being read as a side that answered nothing (issue #69, #193, #137, review round 2).
    dense_arm = {"name": "dense_control", "label": "dense_control", "layer": 0, "alpha": 1.0,
                 "vector": torch.tensor(1.0), "vector_kind": "dense"}
    records2: list[dict] = []
    sufficiency._generate_side(model, None, ["p"], dense_arm, "addition", None, 1, 1, residual_hook=True,
                               hook_records=records2)
    assert "the scalar control ran as the scaled identity on the residual" in \
        records2[-1]["record"]["dense_control"]
    assert records2[-1]["record"]["fired_per_layer"]["0"] == 1
    assert "scaled identity" in records2[-1]["record"]["read_kind_per_layer"]["0"]
    assert "the magnitude to be kept" in records2[-1]["record"]["normalize_named_by"]


def test_the_magnitude_of_the_vector_is_kept_when_the_run_asked_for_it():
    model = TinyModel(HIDDEN, 1)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        unit = ResidualStreamHook(model, [0], torch.tensor([1.0, 0.0, 0.0, 0.0]), {0: 1.0}).attach()
        renormalized = model(x)
        unit.remove()

        kept = ResidualStreamHook(model, [0], torch.tensor([2.0, 0.0, 0.0, 0.0]), {0: 1.0},
                                  normalize=False).attach()
        magnitude = model(x)
        kept.remove()

    # The stored vector's magnitude is what the sufficiency control was matched on, so the residual reading keeps
    # it: the same alpha gives a different amount when the vector is renormalized (issue #66, #193, #137).
    assert float(renormalized[0][0]) == pytest.approx(0.0)
    assert float(magnitude[0][0]) == pytest.approx(-3.0)
    assert "the magnitude to be kept" in kept.record()["normalize_named_by"]
    assert "the unit direction" in unit.record()["normalize_named_by"]


def test_a_basis_is_projected_on_its_rows_not_as_one_long_vector():
    model = TinyModel(HIDDEN, 1)
    basis = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        hook = ResidualStreamHook(model, [0], basis, {0: 1.0}, normalize=False).attach()
        out = model(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        hook.remove()
        floored = ResidualStreamHook(model, [0], basis, {0: 1.0}, floor=0.5, normalize=False).attach()
        past = model(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        floored.remove()

    # The projection is the sum the basis spans: the dims the basis covers are taken out, the rest is left as it
    # came. Only the part past the floor is taken out, read per row of the basis (issue #137, #143).
    assert [round(float(v), 6) for v in out[0]] == [0.0, 0.0, 3.0, 4.0]
    assert [round(float(v), 6) for v in past[0]] == [0.5, 0.5, 3.0, 4.0]
    assert "on each row of the basis" in hook.record()["read_kind_per_layer"]["0"]


def test_ablation_hook_supports_gpt2_and_mpt_layer_hierarchies():
    """#1518: AblationHook._resolve_submodules and _side use _decoder_layer_number (transformer.h / transformer.blocks)."""
    class _GPT2Block(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.attn = nn.Module()
            self.attn.qkv_proj = nn.Linear(hidden, hidden, bias=False)
            self.attn.out_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp = nn.Module()
            self.mlp.c_proj = nn.Linear(hidden, hidden, bias=False)
            with torch.no_grad():
                for p in (self.attn.qkv_proj, self.attn.out_proj, self.mlp.c_proj):
                    p.weight.copy_(torch.eye(hidden))

    class _GPT2Model(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.config = {"hidden_size": hidden, "num_hidden_layers": 2}
            self.transformer = nn.Module()
            self.transformer.h = nn.ModuleList([_GPT2Block(hidden) for _ in range(2)])

    class _MPTBlock(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.attn = nn.Module()
            self.attn.Wqkv = nn.Linear(hidden, hidden, bias=False)
            self.attn.out_proj = nn.Linear(hidden, hidden, bias=False)
            self.ffn = nn.Module()
            self.ffn.down_proj = nn.Linear(hidden, hidden, bias=False)
            with torch.no_grad():
                for p in (self.attn.Wqkv, self.attn.out_proj, self.ffn.down_proj):
                    p.weight.copy_(torch.eye(hidden))

    class _MPTModel(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.config = {"hidden_size": hidden, "num_hidden_layers": 2}
            self.transformer = nn.Module()
            self.transformer.blocks = nn.ModuleList([_MPTBlock(hidden) for _ in range(2)])

    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    x = torch.tensor([[2.0, 3.0, 4.0, 5.0]])

    gpt2 = _GPT2Model(HIDDEN).eval()
    gpt2_hook = AblationHook(gpt2, [1], direction, {1: 1.0}, targets="out+qkv", input_alphas={1: 1.0}).attach()
    try:
        assert sorted(gpt2_hook._modules) == [
            "transformer.h.1.attn.out_proj",
            "transformer.h.1.attn.qkv_proj",
            "transformer.h.1.mlp.c_proj",
        ]
        assert gpt2_hook._side("transformer.h.1.attn.out_proj") == (1, "attn")
        assert gpt2_hook._side("transformer.h.1.attn.c_proj") == (1, "attn")
        assert gpt2_hook._side("transformer.h.1.self_attention.dense") == (1, "attn")
        assert gpt2_hook._side("transformer.h.1.mlp.c_proj") == (1, "mlp")
        assert gpt2_hook._side("transformer.h.1.attn.qkv_proj") == (1, "input")
        with torch.no_grad():
            assert float(gpt2.transformer.h[1].mlp.c_proj(x)[0, 0]) == pytest.approx(0.0)
            assert float(gpt2.transformer.h[0].mlp.c_proj(x)[0, 0]) == pytest.approx(2.0)
    finally:
        gpt2_hook.remove()

    mpt = _MPTModel(HIDDEN).eval()
    mpt_hook = AblationHook(mpt, [0], direction, {0: 1.0}, targets="out+qkv", input_alphas={0: 1.0}).attach()
    try:
        assert sorted(mpt_hook._modules) == [
            "transformer.blocks.0.attn.Wqkv",
            "transformer.blocks.0.attn.out_proj",
            "transformer.blocks.0.ffn.down_proj",
        ]
        assert mpt_hook._side("transformer.blocks.0.attn.out_proj") == (0, "attn")
        assert mpt_hook._side("transformer.blocks.0.ffn.down_proj") == (0, "mlp")
        assert mpt_hook._side("transformer.blocks.0.attn.Wqkv") == (0, "input")
        with torch.no_grad():
            assert float(mpt.transformer.blocks[0].ffn.down_proj(x)[0, 0]) == pytest.approx(0.0)
    finally:
        mpt_hook.remove()


def _total_hooks(module: nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in module.modules())


def test_attach_cleans_up_partial_hooks_and_position_watcher_on_exception(monkeypatch):
    """#1518: both AblationHook.attach() and ResidualStreamHook.attach() must leak zero hooks on mid-attach failure."""
    from ablator.evaluate.clamp import ClampReading

    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])

    # 1) AblationHook: fail on second module registration
    model_a = TinyModel(HIDDEN, 2)
    clamp_a = ClampReading(projection_form="full", fire_above=0.5)
    hook_a = AblationHook(model_a, [0, 1], direction, {0: 1.0, 1: 1.0}, clamp=clamp_a)
    calls_a = {"n": 0}
    orig_reg_a = nn.Module.register_forward_hook

    def _fail_second_a(self_mod, *args, **kwargs):
        calls_a["n"] += 1
        if calls_a["n"] == 2:
            raise RuntimeError("mid-attach ablation failure")
        return orig_reg_a(self_mod, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "register_forward_hook", _fail_second_a)
    with pytest.raises(RuntimeError, match="mid-attach ablation failure"):
        hook_a.attach()
    monkeypatch.setattr(nn.Module, "register_forward_hook", orig_reg_a)

    assert _total_hooks(model_a) == 0
    assert hook_a._handles == []
    assert hook_a._position_handle is None
    assert clamp_a.positions_watched is False

    # 2) ResidualStreamHook: fail on second layer registration
    model_r = TinyModel(HIDDEN, 2)
    clamp_r = ClampReading(projection_form="full", fire_above=0.5)
    hook_r = ResidualStreamHook(model_r, [0, 1], direction, {0: 1.0, 1: 1.0}, clamp=clamp_r)
    calls_r = {"n": 0}

    def _fail_second_r(self_mod, *args, **kwargs):
        calls_r["n"] += 1
        if calls_r["n"] == 2:
            raise RuntimeError("mid-attach residual failure")
        return orig_reg_a(self_mod, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "register_forward_hook", _fail_second_r)
    with pytest.raises(RuntimeError, match="mid-attach residual failure"):
        hook_r.attach()
    monkeypatch.setattr(nn.Module, "register_forward_hook", orig_reg_a)

    assert _total_hooks(model_r) == 0
    assert hook_r._handles == []
    assert hook_r._position_handle is None
    assert clamp_r.positions_watched is False


def test_residual_stream_hook_watches_positions_for_left_padded_clamp():
    """#1518: ResidualStreamHook.attach() registers watch_positions so left-padded tokens are excluded from clamp."""
    from ablator.evaluate.clamp import ClampReading

    class _TokenModel(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.config = {"hidden_size": hidden, "num_hidden_layers": 1, "eos_token_id": 99}
            self.layers = nn.ModuleList([nn.Identity()])

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
            # Token id 0 (PAD) produces a huge spike along e_0; real tokens carry their token id along e_0.
            h = torch.zeros(input_ids.shape[0], input_ids.shape[1], HIDDEN, dtype=torch.float32)
            h[..., 0] = torch.where(input_ids == 0, torch.full_like(input_ids, 100.0, dtype=torch.float32),
                                    input_ids.float())
            for layer in self.layers:
                h = layer(h)
            return h

    model = _TokenModel(HIDDEN)
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    clamp = ClampReading(projection_form="full", percentile=0.5, oracle_gate=True)
    clamp.observe = True

    hook = ResidualStreamHook(model, [0], direction, {0: 1.0}, clamp=clamp).attach()
    try:
        assert clamp.positions_watched is True
        assert hook._position_handle is not None
        clamp.open_batch(2)
        ids = torch.tensor([[0, 2, 4], [1, 3, 5]], dtype=torch.long)
        mask = torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
        # Left-padded token (0, 0) with spike 100.0 must be excluded from observed components and left unedited.
        observed = clamp.components["residual layer 0"]
        assert sorted(observed) == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert clamp.observations_not_masked == 0
        assert float(out[0, 0, 0]) == pytest.approx(100.0)
        assert float(out[0, 1, 0]) == pytest.approx(0.0)
        assert float(out[1, 0, 0]) == pytest.approx(0.0)
    finally:
        hook.remove()

    assert _total_hooks(model) == 0
    assert clamp.positions_watched is False
    assert clamp.valid_positions is None
