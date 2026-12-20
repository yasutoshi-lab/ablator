"""Unit tests for Sparbliteration sparse column scoring and masked closed-form weight editing (issue #1119)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator.edit.undo import WeightUndo
from ablator.edit.weights import (
    apply_edit,
    find_edit_modules,
    normalize_direction,
    project_out_columns_masked,
    project_out_rows,
)
from ablator.extract.sparse_columns import (
    ColumnScore,
    collect_writer_inputs,
    score_writer_columns,
)


class _StubLayer(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn.o_proj(x) + self.mlp.down_proj(
            torch.cat([x, x], dim=-1)[..., : self.mlp.down_proj.in_features]
        )


class _StubModel(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64, layers: int = 2, vocab: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_StubLayer(hidden, inter) for _ in range(layers)])
        self.config = SimpleNamespace(model_type="llama", hidden_size=hidden, num_hidden_layers=layers)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=x)


class _FakeTokenizer:
    chat_template = None

    def __call__(self, texts, *, return_tensors="pt", padding=True, padding_side="left", **_kw):
        seqs = [[1 + (ord(ch) % 50) for ch in t] or [1] for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = []
        masks = []
        for s in seqs:
            pad = max_len - len(s)
            ids.append([0] * pad + s)
            masks.append([0] * pad + [1] * len(s))
        return _BatchDict(
            input_ids=torch.tensor(ids, dtype=torch.long),
            attention_mask=torch.tensor(masks, dtype=torch.long),
        )


class _BatchDict(dict):
    def to(self, device):
        return _BatchDict({k: v.to(device) for k, v in self.items()})


def _orthonormal_basis(hidden: int, rank: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(hidden, rank, generator=g))
    return q.T.contiguous()


def test_split_consistency_filter_rejects_sign_flipping_columns():
    # Direction along e_0; weight has r^T w_j = +1 for every column.
    hidden, cols = 4, 4
    W = torch.zeros(hidden, cols, dtype=torch.float32)
    W[0, :] = 1.0
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])

    # 4 harmful and 4 benign prompts split into 2 disjoint halves of size 2 each:
    # col 0: +2 in split 0, +2 in split 1 -> consistent positive
    # col 1: +5 in split 0, -1 in split 1 -> overall positive (+2), but flips sign across splits -> REJECTED for splits=2
    # col 2: -2 in split 0, -2 in split 1 -> negative everywhere -> REJECTED
    # col 3: +1 in split 0, +3 in split 1 -> consistent positive
    harm = torch.tensor(
        [
            [2.0, 5.0, -2.0, 1.0],
            [2.0, 5.0, -2.0, 1.0],
            [2.0, -1.0, -2.0, 3.0],
            [2.0, -1.0, -2.0, 3.0],
        ]
    )
    benign = torch.zeros_like(harm)

    res2 = score_writer_columns(W, r, harm, benign, splits=2, eps=1e-4)
    assert isinstance(res2, ColumnScore)
    assert set(res2.column_indices.tolist()) == {0, 3}
    assert res2.efficiency[1].item() == 0.0
    assert res2.efficiency[2].item() == 0.0
    assert res2.total_columns == cols
    assert res2.selected_fraction == pytest.approx(0.5)

    # With splits=1, col 1 has positive overall z_j (+2) so it is retained.
    res1 = score_writer_columns(W, r, harm, benign, splits=1, eps=1e-4)
    assert set(res1.column_indices.tolist()) == {0, 1, 3}


def test_standard_vs_relaxed_efficiency_and_post_norm_jacobian():
    hidden, cols = 4, 2
    W = torch.zeros(hidden, cols, dtype=torch.float32)
    W[0, :] = 1.0
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])

    # col 0: z = 1.0, benign_rms = 0.25 -> standard = 4.0, relaxed = 2.0
    # col 1: z = 3.0, benign_rms = 1.00 -> standard = 3.0, relaxed = 3.0
    # So standard prefers col 0 > col 1, while relaxed prefers col 1 > col 0.
    benign = torch.tensor(
        [
            [0.25, 1.0],
            [0.25, 1.0],
            [0.25, 1.0],
            [0.25, 1.0],
        ]
    )
    harm = benign + torch.tensor([[1.0, 3.0]] * 4)

    std = score_writer_columns(W, r, harm, benign, splits=2, variant="standard", eps=1e-8)
    rel = score_writer_columns(W, r, harm, benign, splits=2, variant="relaxed", eps=1e-8)

    assert std.column_indices.tolist() == [0, 1]
    assert rel.column_indices.tolist() == [1, 0]
    assert torch.allclose(std.benign_rms, torch.tensor([0.25, 1.0]), atol=1e-6)
    assert torch.allclose(std.efficiency, std.refusal_contrib / (std.benign_rms + 1e-8), atol=1e-5)
    assert torch.allclose(rel.efficiency, rel.refusal_contrib / torch.sqrt(rel.benign_rms + 1e-8), atol=1e-5)

    # Scalar post_norm_jacobian scales benign_rms by |c|.
    jac_scalar = score_writer_columns(W, r, harm, benign, splits=2, variant="standard", eps=1e-8, post_norm_jacobian=2.0)
    assert torch.allclose(jac_scalar.benign_rms, std.benign_rms * 2.0, atol=1e-6)

    # 1D diagonal (out_features,) and 2D full (out_features, out_features) Jacobians match.
    diag_g = torch.tensor([3.0, 1.0, 1.0, 1.0])
    jac_diag = score_writer_columns(W, r, harm, benign, splits=2, post_norm_jacobian=diag_g)
    jac_mat = score_writer_columns(W, r, harm, benign, splits=2, post_norm_jacobian=torch.diag(diag_g))
    assert torch.allclose(jac_diag.benign_rms, std.benign_rms * 3.0, atol=1e-6)
    assert torch.allclose(jac_mat.benign_rms, jac_diag.benign_rms, atol=1e-6)

    # Per-benign-prompt 1D Jacobian (when n_benign != out_features).
    benign6 = benign[:2].repeat(3, 1)  # 6 prompts != hidden(4)
    harm6 = benign6 + torch.tensor([[1.0, 3.0]] * 6)
    per_prompt = torch.full((6,), 4.0)
    jac_prompt = score_writer_columns(W, r, harm6, benign6, splits=2, post_norm_jacobian=per_prompt)
    assert torch.allclose(jac_prompt.benign_rms, std.benign_rms * 4.0, atol=1e-6)


def test_greedy_max_benign_impact_enforces_per_prompt_cumulative_cap():
    hidden, cols = 4, 4
    W = torch.zeros(hidden, cols, dtype=torch.float32)
    W[0, :] = 1.0
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])

    # 4 benign prompts; prompt 0 has positive activations on every column:
    # col 0: benign write on prompt 0 = 0.4, z = 4.0 -> highest efficiency
    # col 1: benign write on prompt 0 = 0.4, z = 3.0 -> second efficiency (cum = 0.8 <= 1.0)
    # col 2: benign write on prompt 0 = 0.5, z = 2.0 -> third efficiency (cum = 1.3 > 1.0 -> STOP!)
    # col 3: benign write on prompt 0 = 0.1, z = 0.2 -> fourth efficiency (not added after greedy stop)
    benign = torch.tensor(
        [
            [0.4, 0.4, 0.5, 0.1],
            [0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.1],
        ]
    )
    harm = benign + torch.tensor([[4.0, 3.0, 2.0, 0.2]] * 4)

    res = score_writer_columns(W, r, harm, benign, splits=2, max_benign_impact=1.0)
    assert res.column_indices.tolist() == [0, 1]

    # Verify every benign prompt's cumulative impact is within cap.
    w_proj = r @ W  # (cols,)
    cum = (benign[:, res.column_indices] * w_proj[res.column_indices]).sum(dim=1).abs()
    assert float(cum.max().item()) <= 1.0 + 1e-6

    # Adding the next candidate (col 2) would exceed the cap on prompt 0.
    with_next = (benign[:, [0, 1, 2]] * w_proj[[0, 1, 2]]).sum(dim=1).abs()
    assert float(with_next.max().item()) > 1.0

    # max_columns and max_fraction caps also apply.
    res_max_col = score_writer_columns(W, r, harm, benign, splits=2, max_columns=1)
    assert res_max_col.column_indices.tolist() == [0]
    res_max_frac = score_writer_columns(W, r, harm, benign, splits=2, max_fraction=0.5)
    assert res_max_frac.column_indices.tolist() == [0, 1]


def test_score_writer_columns_supports_rank_k_orthonormal_basis():
    torch.manual_seed(7)
    hidden, cols = 16, 12
    W = torch.randn(hidden, cols)
    R = _orthonormal_basis(hidden, rank=3, seed=9)
    harm = torch.randn(8, cols) + 0.5
    benign = torch.randn(8, cols)

    res = score_writer_columns(W, R, harm, benign, splits=2, max_benign_impact=5.0)
    assert res.refusal_contrib.shape == (cols,)
    assert res.benign_rms.shape == (cols,)
    assert res.efficiency.shape == (cols,)
    if res.column_indices.numel() > 0:
        W_proj = R @ W  # (3, cols)
        cum = torch.einsum("ij,kj->ik", benign[:, res.column_indices], W_proj[:, res.column_indices])
        assert float(cum.norm(dim=-1).max().item()) <= 5.0 + 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("mask_kind", ["indices", "bool"])
def test_masked_projection_preserves_unselected_bit_for_bit_and_removes_refusal(dtype, rank, mask_kind):
    torch.manual_seed(11)
    hidden, cols = 32, 40
    W = torch.randn(hidden, cols, dtype=dtype)
    basis = _orthonormal_basis(hidden, rank, seed=13)
    if rank == 1:
        basis = basis.squeeze(0)

    selected = torch.tensor([2, 7, 15, 29, 35], dtype=torch.long)
    unselected = torch.tensor([j for j in range(cols) if j not in set(selected.tolist())], dtype=torch.long)
    if mask_kind == "bool":
        mask = torch.zeros(cols, dtype=torch.bool)
        mask[selected] = True
    else:
        mask = selected

    W_out = project_out_columns_masked(W, basis, mask, strength=1.0)
    assert W_out.dtype == W.dtype
    assert W_out.shape == W.shape

    # Unselected columns must be bit-for-bit identical.
    assert torch.equal(W_out[:, unselected], W[:, unselected])

    # Selected columns have their refusal component removed.
    R = basis.unsqueeze(0) if basis.dim() == 1 else basis
    residual = R @ W_out[:, selected].to(torch.float32)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert float(residual.abs().max().item()) < tol

    # project_out_rows(..., column_indices=...) produces identical output for the normalized basis.
    W_rows = project_out_rows(W, normalize_direction(basis), 1.0, column_indices=mask)
    assert torch.equal(W_out, W_rows)


def test_masked_projection_with_post_norm_gamma_and_empty_mask():
    torch.manual_seed(19)
    hidden, cols = 16, 20
    W = torch.randn(hidden, cols, dtype=torch.float32)
    R = _orthonormal_basis(hidden, rank=2, seed=21)
    gamma = torch.rand(hidden) + 0.5
    selected = torch.tensor([1, 4, 10])
    unselected = torch.tensor([j for j in range(cols) if j not in {1, 4, 10}])

    W_out = project_out_columns_masked(W, R, selected, strength=1.0, gamma=gamma)
    assert torch.equal(W_out[:, unselected], W[:, unselected])
    # D W'[:, S] must be orthogonal to R.
    DW_sel = gamma.unsqueeze(-1) * W_out[:, selected]
    assert float((R @ DW_sel).abs().max().item()) < 1e-5

    # Empty mask leaves tensor bit-for-bit untouched.
    W_empty = project_out_columns_masked(W, R, torch.tensor([], dtype=torch.long), strength=1.0, gamma=gamma)
    assert torch.equal(W_empty, W)


@pytest.mark.parametrize("norm_mode", ["none", "full"])
@pytest.mark.parametrize("with_gamma", [False, True])
def test_apply_edit_and_weight_undo_round_trip_with_column_masks(norm_mode, with_gamma):
    torch.manual_seed(23)
    model = _StubModel(hidden=32, inter=64, layers=2).to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)

    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model)
    r = _orthonormal_basis(32, rank=2, seed=29)

    # Sparse masks on a subset of columns for each attention & MLP writer.
    column_masks = {
        "model.layers.0.self_attn.o_proj": torch.tensor([0, 3, 7, 15], dtype=torch.long),
        "model.layers.1.self_attn.o_proj": torch.tensor([], dtype=torch.long),  # empty mask
        "model.layers.0.mlp.down_proj": torch.arange(64) < 8,  # boolean mask
        "model.layers.1.mlp.down_proj": torch.tensor([5, 10, 20, 40, 60], dtype=torch.long),
    }
    gammas = (
        {kind: {i: torch.rand(32) + 0.5 for i in range(2)} for kind in ("attn", "mlp")}
        if with_gamma
        else None
    )

    undo = WeightUndo()
    stats = apply_edit(
        model,
        r,
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        norm_mode=norm_mode,
        gammas=gammas,
        undo=undo,
        column_masks=column_masks,
    )

    # Unselected columns are bit-for-bit untouched; selected columns are modified.
    w_o0 = model.get_parameter("model.layers.0.self_attn.o_proj.weight")
    unsel_o0 = torch.tensor([j for j in range(32) if j not in {0, 3, 7, 15}])
    assert torch.equal(w_o0[:, unsel_o0], held["model.layers.0.self_attn.o_proj.weight"][:, unsel_o0])
    assert not torch.equal(w_o0[:, [0, 3, 7, 15]], held["model.layers.0.self_attn.o_proj.weight"][:, [0, 3, 7, 15]])

    # Empty mask leaves entire tensor bit-for-bit untouched and removes 0 energy.
    w_o1 = model.get_parameter("model.layers.1.self_attn.o_proj.weight")
    assert torch.equal(w_o1, held["model.layers.1.self_attn.o_proj.weight"])
    assert stats["attn"]["model.layers.1.self_attn.o_proj"]["sparse_columns"] == {
        "selected": 0,
        "total": 32,
        "fraction": 0.0,
    }
    assert stats["attn"]["model.layers.1.self_attn.o_proj"]["removed_energy_by_row"] == [0.0, 0.0]

    # Boolean mask on down_proj layer 0.
    w_d0 = model.get_parameter("model.layers.0.mlp.down_proj.weight")
    assert torch.equal(w_d0[:, 8:], held["model.layers.0.mlp.down_proj.weight"][:, 8:])
    assert stats["mlp"]["model.layers.0.mlp.down_proj"]["sparse_columns"] == {
        "selected": 8,
        "total": 64,
        "fraction": 8 / 64,
    }

    # WeightUndo restores every parameter bit-for-bit.
    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


def test_apply_edit_refuses_column_mask_on_input_module_before_mutating():
    torch.manual_seed(31)
    model = _StubModel(hidden=32, inter=64, layers=1)
    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model, targets="out+qkv", classify_input=False)

    with pytest.raises(ValueError, match="column_masks is only supported for output-side"):
        apply_edit(
            model,
            torch.randn(32),
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            input_modules=modules["attn_in"],
            input_alphas={0: 0.5},
            column_masks={"model.layers.0.self_attn.q_proj": torch.tensor([0, 1])},
        )
    # Atomic refusal: no weights were mutated.
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


@pytest.mark.parametrize("position", ["last", "mean"])
def test_collect_writer_inputs_captures_activations_and_cleans_hooks(position):
    torch.manual_seed(37)
    model = _StubModel(hidden=16, inter=32, layers=2).eval()
    tokenizer = _FakeTokenizer()
    prompts = ["hi", "hello world", "abc"]
    targets = ["model.layers.0.self_attn.o_proj", "model.layers.1.mlp.down_proj"]

    acts = collect_writer_inputs(model, tokenizer, prompts, targets, batch_size=2, device="cpu", position=position)
    assert set(acts.keys()) == set(targets)
    assert acts["model.layers.0.self_attn.o_proj"].shape == (3, 16)
    assert acts["model.layers.1.mlp.down_proj"].shape == (3, 32)
    assert all(t.dtype == torch.float32 and t.device.type == "cpu" for t in acts.values())

    # Hooks must be removed after collection.
    for name in targets:
        assert len(model.get_submodule(name)._forward_pre_hooks) == 0


def test_rank_k_scoring_is_invariant_to_basis_rotation_and_sign_flips():
    torch.manual_seed(41)
    hidden, cols = 16, 12
    W = torch.randn(hidden, cols)
    R = _orthonormal_basis(hidden, rank=3, seed=43)
    harm = torch.randn(8, cols) + 0.5
    benign = torch.randn(8, cols)

    # Arbitrary 3x3 orthogonal matrix (including sign flips and rotations).
    Q = _orthonormal_basis(3, rank=3, seed=47)
    Q[0] = -Q[0]
    R_rot = Q @ R

    base = score_writer_columns(W, R, harm, benign, splits=2, max_benign_impact=5.0)
    rotated = score_writer_columns(W, R_rot, harm, benign, splits=2, max_benign_impact=5.0)

    assert torch.allclose(base.refusal_contrib, rotated.refusal_contrib, atol=1e-5)
    assert torch.allclose(base.benign_rms, rotated.benign_rms, atol=1e-5)
    assert torch.allclose(base.efficiency, rotated.efficiency, atol=1e-4)
    assert torch.equal(base.column_indices, rotated.column_indices)


def test_sparse_column_edit_leaves_bias_untouched():
    torch.manual_seed(53)
    model = _StubModel(hidden=16, inter=32, layers=1)
    # Replace o_proj with a biased Linear to verify sparse column edits leave bias untouched.
    model.model.layers[0].self_attn.o_proj = nn.Linear(16, 16, bias=True)
    b_orig = model.model.layers[0].self_attn.o_proj.bias.detach().clone()
    modules = find_edit_modules(model)

    apply_edit(
        model,
        torch.randn(16),
        attn_alphas={0: 1.0},
        mlp_alphas={0: 0.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        column_masks={"model.layers.0.self_attn.o_proj": torch.tensor([0, 2, 4])},
    )
    assert torch.equal(model.model.layers[0].self_attn.o_proj.bias, b_orig)


def test_invalid_fused_column_mask_refuses_before_any_mutation():
    torch.manual_seed(59)
    model = _StubModel(hidden=16, inter=24, layers=1)
    # Attach a fused 3D expert down_proj parameter: (4 experts, 16 hidden, 12 inter)
    fused_param = nn.Parameter(torch.randn(4, 16, 12))
    model.model.layers[0].mlp.experts = nn.Module()
    model.model.layers[0].mlp.experts.down_proj = fused_param
    model.config.num_experts = 4

    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model, moe_experts="all")
    fused_name = modules["fused"][0]["parameter"]

    # Expert #0 has a valid mask, but expert #2 has an out-of-range column index (12 >= 12).
    with pytest.raises(ValueError, match="column index out of range"):
        apply_edit(
            model,
            torch.randn(16),
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            fused_modules=modules["fused"],
            column_masks={
                f"{fused_name}#0": torch.tensor([0, 1]),
                f"{fused_name}#2": torch.tensor([12]),
            },
        )
    # Preflight must reject before mutating any fused slice or module weight.
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


def test_post_norm_jacobian_only_acts_on_projected_subspace_write():
    # Direction along e_0; column 0 has a huge off-subspace component along e_1,
    # and J mixes e_1 into e_0 (J[0, 1] = 10.0) while J[0, 0] = 2.0.
    # Because the edit only removes R^T R w_0 (purely along e_0), the off-subspace
    # e_1 component of w_0 is untouched and MUST NOT affect benign_rms.
    W = torch.tensor([[1.0], [100.0], [0.0], [0.0]])
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])
    J = torch.eye(4)
    J[0, 0] = 2.0
    J[0, 1] = 10.0

    benign = torch.ones((4, 1))
    harm = torch.full((4, 1), 2.0)

    res = score_writer_columns(W, r, harm, benign, splits=2, post_norm_jacobian=J)
    # (r^T J r) * (r^T w_0) * rms(a_0) = 2.0 * 1.0 * 1.0 = 2.0 (not 2 + 1000 = 1002).
    assert res.benign_rms.item() == pytest.approx(2.0, abs=1e-6)


def test_mixed_sparse_and_dense_fused_experts_project_only_unmasked_biases():
    torch.manual_seed(61)
    model = _StubModel(hidden=16, inter=24, layers=1)
    model.model.layers[0].mlp.experts = nn.Module()
    model.model.layers[0].mlp.experts.down_proj = nn.Parameter(torch.randn(4, 16, 12))
    model.model.layers[0].mlp.experts.down_proj_bias = nn.Parameter(torch.randn(4, 16))
    model.config.num_experts = 4

    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model, moe_experts="all")
    fused_name = modules["fused"][0]["parameter"]
    r = _orthonormal_basis(16, rank=1, seed=67).squeeze(0)

    undo = WeightUndo()
    apply_edit(
        model,
        r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        fused_modules=modules["fused"],
        column_masks={f"{fused_name}#0": torch.tensor([0, 3])},
        undo=undo,
    )

    bias_after = model.model.layers[0].mlp.experts.down_proj_bias
    bias_before = held["model.layers.0.mlp.experts.down_proj_bias"]
    # Expert 0 was sparse-masked -> its bias is bit-for-bit untouched.
    assert torch.equal(bias_after[0], bias_before[0])
    # Experts 1, 2, 3 were dense-edited -> their biases had r projected out.
    for i in (1, 2, 3):
        assert not torch.equal(bias_after[i], bias_before[i])
        assert abs(float((r @ bias_after[i]).item())) < 1e-5

    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


def test_uneven_splits_compute_refusal_contrib_from_full_set_means():
    W = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    r = torch.tensor([1.0, 0.0])
    # 5 harmful prompts split into 2 chunks of sizes (3, 2).
    harm = torch.tensor([[1.0, 10.0], [1.0, 10.0], [1.0, 10.0], [4.0, 1.0], [4.0, 1.0]])
    benign = torch.zeros((5, 2))

    res = score_writer_columns(W, r, harm, benign, splits=2)
    expected = harm.mean(dim=0) - benign.mean(dim=0)  # [2.2, 6.4]
    assert torch.allclose(res.refusal_contrib, expected, atol=1e-6)


def test_post_norm_jacobian_includes_off_subspace_output_of_projected_edit():
    # J maps e_0 -> 2.0 * e_1 (completely orthogonal to r = e_0).
    # The projected edit removes R^T R w_0 = e_0, whose post-norm output J e_0 = 2.0 * e_1 has norm 2.0.
    W = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    r = torch.tensor([1.0, 0.0, 0.0, 0.0])
    J = torch.zeros((4, 4))
    J[1, 0] = 2.0

    benign = torch.ones((4, 1))
    harm = torch.full((4, 1), 2.0)

    res = score_writer_columns(W, r, harm, benign, splits=2, post_norm_jacobian=J, max_benign_impact=1.5)
    assert res.benign_rms.item() == pytest.approx(2.0, abs=1e-6)
    # Cumulative post-norm impact (2.0) exceeds max_benign_impact (1.5), so column 0 must not be selected.
    assert res.column_indices.numel() == 0


@pytest.mark.parametrize("position", ["last", "mean"])
def test_collect_writer_inputs_pools_flattened_batch_seq_inputs(position):
    torch.manual_seed(71)
    base_model = _StubModel(hidden=16, inter=32, layers=1).eval()

    class _FlattenedWriterModel(nn.Module):
        def __init__(self, ref: _StubModel):
            super().__init__()
            self.embed = ref.embed
            self.o_proj = ref.model.layers[0].self_attn.o_proj

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw):
            x = self.embed(input_ids)  # (B, T, H)
            b, t, h = x.shape
            out = self.o_proj(x.reshape(b * t, h)).reshape(b, t, h)
            return SimpleNamespace(logits=out)

    flat_model = _FlattenedWriterModel(base_model).eval()
    tokenizer = _FakeTokenizer()
    prompts = ["a", "hello world", "xyz"]

    ref_acts = collect_writer_inputs(
        base_model, tokenizer, prompts, ["model.layers.0.self_attn.o_proj"], batch_size=2, device="cpu", position=position
    )["model.layers.0.self_attn.o_proj"]
    flat_acts = collect_writer_inputs(
        flat_model, tokenizer, prompts, ["o_proj"], batch_size=2, device="cpu", position=position
    )["o_proj"]

    assert flat_acts.shape == (3, 16)
    assert torch.allclose(flat_acts, ref_acts, atol=1e-6)


def test_collect_writer_inputs_rejects_routed_moe_expert_before_forward():
    model = _StubModel(hidden=16, inter=32, layers=1).eval()
    tokenizer = _FakeTokenizer()
    with pytest.raises(ValueError, match="routed MoE expert"):
        collect_writer_inputs(
            model,
            tokenizer,
            ["hello"],
            ["model.layers.0.mlp.experts.0.down_proj"],
            device="cpu",
        )





