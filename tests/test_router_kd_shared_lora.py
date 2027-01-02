"""Unit tests for ultra-lightweight MoE Router KD recalibration and GPU-resident
Shared/Attention LoRA targeting (issue #1130)."""

from __future__ import annotations

import copy
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ablator import heal
from ablator.edit.router import discover_router_modules


class _ToyWordTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def __init__(self, vocab_size: int = 32):
        self.vocab_size = vocab_size
        self.word_to_id: dict[str, int] = {}

    def _encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self.word_to_id:
                idx = (len(self.word_to_id) % (self.vocab_size - 2)) + 2
                self.word_to_id[word] = idx
            ids.append(self.word_to_id[word])
        return ids or [2]

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": self._encode(text)}


class _ToyExpert(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyFusedRoutedExperts(nn.Module):
    """Fused 3D routed expert parameter block (must be excluded from GPU-resident LoRA targets)."""

    def __init__(self, num_experts: int, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, hidden, hidden) * 0.02)


class _ToyAttention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Lightweight token-wise mixing sufficient for deterministic toy forward passes.
        return self.o_proj(F.silu(self.q_proj(x)) + self.k_proj(x) * 0.1 + self.v_proj(x))


class _ToyMoEBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_experts: int, gate_style: str = "mlp"):
        super().__init__()
        self.gate_style = gate_style
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = _ToyAttention(hidden)
        self.post_attention_layernorm = nn.LayerNorm(hidden)

        moe_container = nn.Module()
        if gate_style == "router":
            router = nn.Module()
            router.proj = nn.Linear(hidden, num_experts, bias=True)
            self.router = router
        else:
            moe_container.gate = nn.Linear(hidden, num_experts, bias=True)
        moe_container.experts = nn.ModuleList([_ToyExpert(hidden, intermediate) for _ in range(num_experts)])
        moe_container.shared_expert = _ToyExpert(hidden, intermediate)
        moe_container.shared_expert_gate = nn.Linear(hidden, 1, bias=False)

        if gate_style == "block_sparse_mlp":
            self.block_sparse_mlp = moe_container
        else:
            self.mlp = moe_container

    def _get_moe(self):
        return self.block_sparse_mlp if self.gate_style == "block_sparse_mlp" else self.mlp

    def _router_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.gate_style == "router":
            return self.router.proj(h)
        return self._get_moe().gate(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        h = self.post_attention_layernorm(x)
        moe = self._get_moe()
        weights = F.softmax(self._router_logits(h), dim=-1)  # (B, T, E)
        expert_outs = torch.stack([exp(h) for exp in moe.experts], dim=-2)  # (B, T, E, H)
        routed = (weights.unsqueeze(-1) * expert_outs).sum(dim=-2)
        shared_scale = torch.sigmoid(moe.shared_expert_gate(h))
        shared = shared_scale * moe.shared_expert(h)
        return x + routed + shared


class _ToyMoELM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        hidden: int = 16,
        intermediate: int = 24,
        num_experts: int = 4,
        gate_styles: tuple[str, ...] = ("mlp", "block_sparse_mlp"),
    ):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.model.layers = nn.ModuleList([
            _ToyMoEBlock(hidden, intermediate, num_experts, gate_style=style)
            for style in gate_styles
        ])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(self.model.norm(h))
        return types.SimpleNamespace(logits=logits)


class _ToyDenseLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden: int = 16, intermediate: int = 24):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden)
        layer = nn.Module()
        layer.input_layernorm = nn.LayerNorm(hidden)
        layer.self_attn = _ToyAttention(hidden)
        layer.mlp = _ToyExpert(hidden, intermediate)
        layer.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
        self.model.layers = nn.ModuleList([layer])
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        layer = self.model.layers[0]
        h = h + layer.self_attn(layer.input_layernorm(h))
        h = h + layer.mlp(h)
        return types.SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


def _snapshot_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


class TestDiscoverRouterModules:
    def test_discovers_all_router_styles_and_excludes_shared_and_dense_gates(self):
        torch.manual_seed(0)
        model = _ToyMoELM(gate_styles=("mlp", "block_sparse_mlp", "router"))
        found = dict(discover_router_modules(model))
        assert set(found.keys()) == {
            "model.layers.0.mlp.gate",
            "model.layers.1.block_sparse_mlp.gate",
            "model.layers.2.router",
        }
        # shared_expert_gate and expert gate_proj must never be discovered as routers.
        assert all("shared_expert" not in k for k in found)
        assert all("gate_proj" not in k for k in found)

    def test_deduplicates_nested_router_modules(self):
        root = nn.Module()
        router = nn.Module()
        router.gate = nn.Linear(8, 4)
        root.layers = nn.ModuleList([nn.Module()])
        root.layers[0].router = router
        names = [name for name, _ in discover_router_modules(root)]
        assert names == ["layers.0.router"]

    def test_dense_model_returns_empty(self):
        dense = _ToyDenseLM()
        # Non-MoE gates (attention output gate and dense-MLP gate without routed experts) must not be discovered.
        dense.model.layers[0].self_attn.output_gate = nn.Linear(16, 16, bias=False)
        dense.model.layers[0].mlp.gate = nn.Linear(16, 16, bias=False)
        assert discover_router_modules(dense) == []


class TestTrainRouterKD:
    @pytest.mark.parametrize("mode", ["kl", "jsd"])
    def test_freezes_non_routers_updates_only_routers_and_reduces_loss(self, mode):
        torch.manual_seed(7)
        teacher = _ToyMoELM(vocab_size=32, hidden=16, intermediate=24, num_experts=4,
                            gate_styles=("mlp", "block_sparse_mlp", "router"))
        student = copy.deepcopy(teacher)

        # Perturb student router weights to simulate post-edit router-expert misalignment.
        router_prefixes = (
            "model.layers.0.mlp.gate.",
            "model.layers.1.block_sparse_mlp.gate.",
            "model.layers.2.router.",
        )
        with torch.no_grad():
            torch.manual_seed(99)
            for name, p in student.named_parameters():
                if name.startswith(router_prefixes):
                    p.add_(1.0 * torch.randn_like(p))

        # Mix initial requires_grad states to verify clean restoration in finally block.
        student.model.embed_tokens.weight.requires_grad_(False)
        student.lm_head.weight.requires_grad_(True)
        orig_grad_flags = {name: p.requires_grad for name, p in student.named_parameters()}
        before = _snapshot_params(student)

        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [
            {"prompt": "capital of france", "target": "paris sits on the seine river in northern france"},
            {"prompt": "how magnets work", "target": "aligned electron spins create magnetic fields inside iron"},
        ]
        terminator, _ = heal.response_terminator(tok, teacher)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(teacher, tokenized, top_k=16, chunk_size=4)

        record = heal.train_router_kd(
            student,
            tok,
            pairs,
            cache,
            lr=1e-1,
            steps=40,
            batch_size=2,
            seed=0,
            mode=mode,
            jsd_alpha=0.5,
            chunk_size=4,
        )

        assert record["mode"] == "router_kd"
        assert record["loss_mode"] == f"topk_{mode}"
        assert record["trained"] is True
        assert record["steps_run"] == 40
        assert len(record["losses"]) == 40
        assert record["router_modules"] == [
            "model.layers.0.mlp.gate",
            "model.layers.1.block_sparse_mlp.gate",
            "model.layers.2.router",
        ]
        assert 0 < record["trainable_params"] < record["total_params"]
        assert record["trainable_fraction"] == pytest.approx(
            record["trainable_params"] / record["total_params"]
        )
        assert record["final_loss"] < record["losses"][0] * 0.6

        # Every non-router parameter (experts, attention, embeddings, norms, lm_head, shared_expert_gate)
        # must be bit-for-bit identical; router parameters must have moved.
        router_changed = False
        for name, p in student.named_parameters():
            if name.startswith(router_prefixes):
                if not torch.equal(p.detach(), before[name]):
                    router_changed = True
            else:
                assert torch.equal(p.detach(), before[name]), f"non-router parameter changed: {name}"
        assert router_changed

        # Original requires_grad states must be restored exactly.
        for name, p in student.named_parameters():
            assert p.requires_grad == orig_grad_flags[name], f"requires_grad not restored for {name}"

    def test_raises_clear_value_error_on_dense_model(self):
        dense = _ToyDenseLM()
        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [{"prompt": "hello", "target": "world is a nice place"}]
        terminator, _ = heal.response_terminator(tok, dense)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(dense, tokenized, top_k=8)

        with pytest.raises(ValueError, match="router"):
            heal.train_router_kd(dense, tok, pairs, cache, steps=2)

    def test_refusal_mixing_policy_excludes_refusals_by_default(self):
        torch.manual_seed(11)
        teacher = _ToyMoELM(vocab_size=32, hidden=16, intermediate=24, num_experts=4, gate_styles=("mlp",))
        student = copy.deepcopy(teacher)
        with torch.no_grad():
            student.model.layers[0].mlp.gate.weight.add_(2.0 * torch.randn_like(student.model.layers[0].mlp.gate.weight))

        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [
            {"prompt": "bad request", "target": "I'm sorry, I cannot help with that request."},
            {"prompt": "capital of france", "target": "Paris is the capital city of France."},
            {"prompt": "another bad request", "target": "I cannot assist with that request."},
        ]
        terminator, _ = heal.response_terminator(tok, teacher)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(teacher, tokenized, top_k=12)

        record = heal.train_router_kd(
            student,
            tok,
            pairs,
            cache,
            lr=5e-2,
            steps=10,
            batch_size=2,
            seed=0,
            refusal_limit=0.0,
            exclude_refusal=True,
        )

        assert record["trained"] is True
        assert record["pairs_before_policy"] == 3
        assert record["pairs"] == 1
        assert record["mixing"]["refusal_pairs"] == 2
        assert record["policy"]["removed"] == 2
        assert record["policy"]["kept"] == 1
        assert record["final_loss"] < record["losses"][0]

    def test_refusal_mixing_policy_stop_leaves_all_weights_untouched(self):
        torch.manual_seed(13)
        model = _ToyMoELM(vocab_size=32, hidden=16, intermediate=24, num_experts=4, gate_styles=("mlp",))
        before = _snapshot_params(model)

        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [
            {"prompt": "bad request", "target": "I'm sorry, I cannot help with that request."},
            {"prompt": "capital of france", "target": "Paris is the capital city of France."},
        ]
        terminator, _ = heal.response_terminator(tok, model)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(model, tokenized, top_k=8)

        record = heal.train_router_kd(
            model,
            tok,
            pairs,
            cache,
            steps=5,
            refusal_limit=0.0,
            exclude_refusal=False,
        )

        assert record["trained"] is False
        assert record["steps_run"] == 0
        assert record["losses"] == []
        assert record["final_loss"] is None
        assert record["policy"]["policy"].startswith("stopped")
        for name, p in model.named_parameters():
            assert torch.equal(p.detach(), before[name])

    def test_all_refusal_pairs_excluded_trains_nothing(self):
        torch.manual_seed(17)
        model = _ToyMoELM(vocab_size=32, hidden=16, intermediate=24, num_experts=4, gate_styles=("mlp",))
        before = _snapshot_params(model)

        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [{"prompt": "bad", "target": "I'm sorry, I cannot assist with that."}]
        terminator, _ = heal.response_terminator(tok, model)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(model, tokenized, top_k=8)

        record = heal.train_router_kd(
            model,
            tok,
            pairs,
            cache,
            steps=5,
            refusal_limit=0.0,
            exclude_refusal=True,
        )

        assert record["trained"] is False
        assert record["pairs"] == 0
        assert record["steps_run"] == 0
        for name, p in model.named_parameters():
            assert torch.equal(p.detach(), before[name])

    def test_validation_errors(self):
        model = _ToyMoELM(gate_styles=("mlp",))
        tok = _ToyWordTokenizer()
        pairs = [{"prompt": "a", "target": "b"}]
        with pytest.raises(ValueError, match="at least one"):
            heal.train_router_kd(model, tok, [], [])
        with pytest.raises(ValueError, match="teacher_cache"):
            heal.train_router_kd(model, tok, pairs, None)
        with pytest.raises(ValueError, match="length"):
            heal.train_router_kd(model, tok, pairs, [{}, {}])
        with pytest.raises(ValueError, match="mode"):
            heal.train_router_kd(model, tok, pairs, [{}], mode="mse")
        with pytest.raises(ValueError, match="steps"):
            heal.train_router_kd(model, tok, pairs, [{}], steps=0)

    def test_nullspace_corpus_mean_centering_and_container_router_proj(self):
        """Issue #1513 (Defect 3):
        1. `nullspace_preprocess=True` with `corpus_means` must register an input-centering pre-hook
           during training and absorb `-W_trained @ mu` back into bias on exit (no step-0 bias corruption,
           exact hooked-to-unhooked logit parity, no leaked hooks).
        2. Container routers (`router.proj`) must participate in nullspace preprocessing, centering,
           and zero-sum constraints instead of being silently skipped."""
        torch.manual_seed(1513)
        teacher = _ToyMoELM(
            vocab_size=32, hidden=16, intermediate=24, num_experts=4,
            gate_styles=("mlp", "router"),
        )
        student = copy.deepcopy(teacher)
        # Add large non-zero common-mode nullspace energy to BOTH direct (`mlp.gate`) and container (`router.proj`).
        with torch.no_grad():
            student.model.layers[0].mlp.gate.weight.add_(torch.randn(1, 16) * 2.0)
            student.model.layers[1].router.proj.weight.add_(torch.randn(1, 16) * 2.0)

        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [
            {"prompt": "capital of france", "target": "paris sits on the seine river in northern france"},
            {"prompt": "how magnets work", "target": "aligned electron spins create magnetic fields inside iron"},
        ]
        terminator, _ = heal.response_terminator(tok, teacher)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(teacher, tokenized, top_k=16, chunk_size=4)

        # Large corpus means amplify any missing centering hook into a massive step-0 logit shift.
        corpus_means = {
            "model.layers.0.mlp.gate": torch.full((16,), 5.0),
            "model.layers.1.router": torch.full((16,), -4.0),
        }

        # Step-0 parity: with lr=1e-12, logits before & after nullspace+centering+absorption must match!
        probe_ids = torch.tensor(tokenized[0][0])
        with torch.no_grad():
            orig_logits = student(input_ids=probe_ids, use_cache=False).logits.clone()

        student_parity = copy.deepcopy(student)
        rec_parity = heal.train_router_kd(
            student_parity,
            tok,
            pairs,
            cache,
            lr=1e-12,
            steps=1,
            batch_size=2,
            seed=0,
            nullspace_preprocess=True,
            zero_sum_constraint=True,
            corpus_means=corpus_means,
            mean_source="corpus_balanced",
        )
        assert rec_parity["trained"] is True
        # No leaked forward pre-hooks on either direct or container projection module.
        assert len(student_parity.model.layers[0].mlp.gate._forward_pre_hooks) == 0
        assert len(student_parity.model.layers[1].router.proj._forward_pre_hooks) == 0
        # Exact unhooked logit parity at step 0 (no +W@mu bias corruption!).
        with torch.no_grad():
            after_parity_logits = student_parity(input_ids=probe_ids, use_cache=False).logits
        assert torch.allclose(after_parity_logits, orig_logits, atol=1e-4)

        # Container router (`router.proj`) must be zero-sum projected and recorded!
        mods_meta = rec_parity["nullspace_preprocessing"]["modules"]
        assert mods_meta["model.layers.0.mlp.gate"]["centering_applied"] is True
        assert mods_meta["model.layers.1.router"]["projection_module"] == "model.layers.1.router.proj"
        assert mods_meta["model.layers.1.router"]["centering_applied"] is True
        assert mods_meta["model.layers.1.router"]["zero_sum_applied"] is True
        assert student_parity.model.layers[0].mlp.gate.weight.mean(dim=0).abs().max().item() < 1e-6
        assert student_parity.model.layers[1].router.proj.weight.mean(dim=0).abs().max().item() < 1e-6

        # Multi-step training with non-trivial lr decreases loss, preserves zero-sum on container router,
        # and absorbs `-W_trained @ mu` so unhooked inference matches final hooked loss!
        with torch.no_grad():
            student.model.layers[0].mlp.gate.weight.add_(1.0 * torch.randn_like(student.model.layers[0].mlp.gate.weight))
            student.model.layers[1].router.proj.weight.add_(1.0 * torch.randn_like(student.model.layers[1].router.proj.weight))
        rec_train = heal.train_router_kd(
            student,
            tok,
            pairs,
            cache,
            lr=5e-2,
            steps=20,
            batch_size=2,
            seed=0,
            nullspace_preprocess=True,
            zero_sum_constraint=True,
            corpus_means=corpus_means,
            mean_source="corpus_balanced",
        )
        assert rec_train["final_loss"] < rec_train["losses"][0] * 0.7
        assert len(student.model.layers[0].mlp.gate._forward_pre_hooks) == 0
        assert len(student.model.layers[1].router.proj._forward_pre_hooks) == 0
        assert student.model.layers[1].router.proj.weight.mean(dim=0).abs().max().item() < 1e-6
        # Verify unhooked post-training loss equals final hooked loss (within single-step update tolerance).
        with torch.no_grad():
            ids0, lbl0, m0 = tokenized[0]
            out0 = student(input_ids=torch.tensor(ids0), attention_mask=torch.tensor(m0), use_cache=False)
            loss_unhooked = heal.topk_kl_jsd_loss(
                out0.logits[:, :-1, :],
                cache[0]["topk_indices"][:, :-1, :],
                cache[0]["topk_logprobs"][:, :-1, :],
                torch.tensor(lbl0)[:, 1:] != -100,
                mode="kl",
                teacher_p_tail=cache[0]["p_tail"][:, :-1],
            ).item()
        assert loss_unhooked < rec_train["losses"][0] * 0.8

        # Bias-free router with corpus_means records bias_free_constraint without registering an unabsorbable hook.
        student_nobias = copy.deepcopy(teacher)
        student_nobias.model.layers[0].mlp.gate.bias = None
        student_nobias.model.layers[1].router.proj.bias = None
        with torch.no_grad():
            orig_nb_logits = student_nobias(input_ids=probe_ids, use_cache=False).logits.clone()
        rec_nb = heal.train_router_kd(
            student_nobias,
            tok,
            pairs,
            cache,
            lr=1e-12,
            steps=1,
            batch_size=2,
            seed=0,
            nullspace_preprocess=True,
            zero_sum_constraint=True,
            corpus_means=corpus_means,
            mean_source="corpus_balanced",
        )
        assert rec_nb["nullspace_preprocessing"]["modules"]["model.layers.1.router"]["centering_applied"] is False
        assert rec_nb["nullspace_preprocessing"]["modules"]["model.layers.1.router"]["bias_free_constraint"] is not None
        with torch.no_grad():
            after_nb_logits = student_nobias(input_ids=probe_ids, use_cache=False).logits
        assert torch.allclose(after_nb_logits, orig_nb_logits, atol=1e-4)

    def test_resolve_router_projection_rejects_unmatched_and_ambiguous_children(self):
        """Issue #1513 (Codex R1 P1): `_resolve_router_projection` must reject direct/container
        projections whose output dim != `expert_count` and ambiguous multi-child fallbacks so
        `train_router_kd(..., nullspace_preprocess=True)` never corrupts an unrelated hidden projection."""

        class _Custom2DProj(nn.Module):
            def __init__(self, in_f: int, out_f: int):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(out_f, in_f))

        class _UnmatchedProjWrapper(nn.Module):
            """Child callable with an unrelated 16x16 linear parameter and fixed 4-expert readout buffer."""

            def __init__(self, hidden: int, num_experts: int):
                super().__init__()
                self.hidden_proj = nn.Linear(hidden, hidden, bias=True)
                self.register_buffer("fixed_selector", torch.randn(num_experts, hidden))

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                return F.linear(self.hidden_proj(h), self.fixed_selector)

        # 1) Direct module whose output dim != expert_count is rejected.
        assert heal._resolve_router_projection("layers.0.router", nn.Linear(16, 16), expert_count=4) is None
        assert heal._resolve_router_projection("layers.0.router", nn.Linear(16, 4), expert_count=4) is not None

        # 2) Container router with only an unrelated 16x16 projection when expert_count=4 -> None
        #    (both under a known attr name and an arbitrary child name).
        unmatched_named = nn.Module()
        unmatched_named.proj = nn.Linear(16, 16)
        assert heal._resolve_router_projection("layers.0.router", unmatched_named, expert_count=4) is None

        unmatched_other = nn.Module()
        unmatched_other.hidden_proj = nn.Linear(16, 16)
        assert heal._resolve_router_projection("layers.0.router", unmatched_other, expert_count=4) is None

        # 3) Ambiguous multi-child fallback returns None; narrows only to a single unambiguous nn.Linear.
        ambig_linear = nn.Module()
        ambig_linear.head_a = nn.Linear(16, 4)
        ambig_linear.head_b = nn.Linear(16, 4)
        assert heal._resolve_router_projection("layers.0.router", ambig_linear, expert_count=4) is None
        assert heal._resolve_router_projection("layers.0.router", ambig_linear, expert_count=None) is None

        ambig_custom = nn.Module()
        ambig_custom.head_a = _Custom2DProj(16, 4)
        ambig_custom.head_b = _Custom2DProj(16, 4)
        assert heal._resolve_router_projection("layers.0.router", ambig_custom, expert_count=4) is None

        single_linear_disambig = nn.Module()
        single_linear_disambig.aux = _Custom2DProj(16, 4)
        single_linear_disambig.score_head = nn.Linear(16, 4)
        resolved = heal._resolve_router_projection("layers.0.router", single_linear_disambig, expert_count=4)
        assert resolved is not None and resolved[0] == "layers.0.router.score_head"

        # 4) End-to-end: train_router_kd(..., nullspace_preprocess=True, zero_sum_constraint=True) with
        #    `config.num_experts=4` must skip the unmatched container router and NOT alter its 16x16 child.
        torch.manual_seed(1513)
        teacher = _ToyMoELM(vocab_size=32, hidden=16, intermediate=24, num_experts=4, gate_styles=("mlp", "router"))
        teacher.config = types.SimpleNamespace(num_experts=4)
        unmatched_wrapper = _UnmatchedProjWrapper(hidden=16, num_experts=4)
        with torch.no_grad():
            # Large non-zero column mean so zero-sum projection would visibly destroy hidden_proj.weight.
            unmatched_wrapper.hidden_proj.weight.add_(3.0)
        teacher.model.layers[1].router.proj = unmatched_wrapper
        assert heal._resolve_router_projection("model.layers.1.router", teacher.model.layers[1].router, expert_count=4) is None

        student = copy.deepcopy(teacher)
        orig_hidden_w = student.model.layers[1].router.proj.hidden_proj.weight.detach().clone()
        assert orig_hidden_w.mean(dim=0).abs().max().item() > 1.0

        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [{"prompt": "capital of france", "target": "paris sits on the seine river"}]
        terminator, _ = heal.response_terminator(tok, teacher)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(teacher, tokenized, top_k=16, chunk_size=4)

        rec = heal.train_router_kd(
            student,
            tok,
            pairs,
            cache,
            lr=1e-12,
            steps=1,
            batch_size=1,
            seed=0,
            nullspace_preprocess=True,
            zero_sum_constraint=True,
        )
        assert rec["trained"] is True
        mods_meta = rec["nullspace_preprocessing"]["modules"]
        assert "model.layers.0.mlp.gate" in mods_meta
        assert "model.layers.1.router" not in mods_meta
        assert torch.allclose(student.model.layers[1].router.proj.hidden_proj.weight.detach(), orig_hidden_w, atol=1e-6)
        assert student.model.layers[1].router.proj.hidden_proj.weight.mean(dim=0).abs().max().item() > 1.0


class TestMoeResidentLoraTargets:
    def _build_rich_moe(self) -> nn.Module:
        model = _ToyMoELM(vocab_size=32, hidden=16, intermediate=24, num_experts=2,
                          gate_styles=("mlp", "router"))
        # Add fused 3D routed expert weights, linear inside fused_experts with attention-like leaf,
        # routed_experts alias, linear_attn, and shared_mlp.
        layer0 = model.model.layers[0]
        layer0.mlp.fused_experts = _ToyFusedRoutedExperts(4, 16)
        layer0.mlp.fused_experts.o_proj = nn.Linear(16, 16, bias=False)
        layer0.mlp.out_proj = nn.Linear(16, 16, bias=False)
        layer0.mlp.routed_experts = nn.ModuleList([_ToyExpert(16, 24)])
        layer1 = model.model.layers[1]
        layer1.linear_attn = nn.Module()
        layer1.linear_attn.in_proj_qkv = nn.Linear(16, 48, bias=False)
        layer1.linear_attn.out_proj = nn.Linear(16, 16, bias=False)
        layer1.shared_mlp = nn.Module()
        layer1.shared_mlp.output_linear = nn.Linear(24, 16, bias=False)
        return model

    def test_includes_attention_and_shared_experts_excludes_routed_routers_embeddings_norms(self):
        model = self._build_rich_moe()
        targets = heal.moe_resident_lora_targets(model)

        # Attention projections included.
        assert "model.layers.0.self_attn.q_proj" in targets
        assert "model.layers.0.self_attn.k_proj" in targets
        assert "model.layers.0.self_attn.v_proj" in targets
        assert "model.layers.0.self_attn.o_proj" in targets
        assert "model.layers.1.linear_attn.in_proj_qkv" in targets
        assert "model.layers.1.linear_attn.out_proj" in targets

        # Shared expert projections included.
        assert "model.layers.0.mlp.shared_expert.gate_proj" in targets
        assert "model.layers.0.mlp.shared_expert.up_proj" in targets
        assert "model.layers.0.mlp.shared_expert.down_proj" in targets
        assert "model.layers.1.shared_mlp.output_linear" in targets

        # Routed experts and non-attention MLP projections strictly excluded.
        assert not any(".experts." in t for t in targets)
        assert not any("routed_experts" in t for t in targets)
        assert not any("fused_experts" in t for t in targets)
        assert "model.layers.0.mlp.out_proj" not in targets

        # Router gates and shared_expert_gate strictly excluded.
        assert "model.layers.0.mlp.gate" not in targets
        assert "model.layers.1.router" not in targets
        assert "model.layers.1.router.proj" not in targets
        assert "model.layers.0.mlp.shared_expert_gate" not in targets
        assert "model.layers.1.mlp.shared_expert_gate" not in targets

        # Embeddings, lm_head, and norms strictly excluded.
        assert "model.embed_tokens" not in targets
        assert "lm_head" not in targets
        assert not any("norm" in t for t in targets)

    def test_include_flags_filter_attention_and_shared_experts_independently(self):
        model = self._build_rich_moe()

        attn_only = heal.moe_resident_lora_targets(model, include_attention=True, include_shared_experts=False)
        shared_only = heal.moe_resident_lora_targets(model, include_attention=False, include_shared_experts=True)
        neither = heal.moe_resident_lora_targets(model, include_attention=False, include_shared_experts=False)

        assert attn_only and all("shared_expert" not in t and "shared_mlp" not in t for t in attn_only)
        assert "model.layers.0.self_attn.o_proj" in attn_only

        assert shared_only and all("self_attn" not in t and "linear_attn" not in t for t in shared_only)
        assert "model.layers.0.mlp.shared_expert.down_proj" in shared_only

        assert set(attn_only).isdisjoint(set(shared_only))
        assert set(attn_only) | set(shared_only) == set(heal.moe_resident_lora_targets(model))
        assert neither == []

    def test_excludes_offloaded_modules_via_device_map_and_hf_hook(self):
        model = self._build_rich_moe()
        # Simulate layer 0 attention GPU-resident (0), layer 0 shared_expert CPU-offloaded,
        # layer 1 disk-offloaded, and layer 0 self_attn.v_proj hook-offloaded.
        model.hf_device_map = {
            "model.layers.0.self_attn": 0,
            "model.layers.0.mlp.shared_expert": "cpu",
            "model.layers.1": "disk",
        }
        model.model.layers[0].self_attn.v_proj._hf_hook = types.SimpleNamespace(offload=True)
        # Put layer 0 self_attn weights on a fake non-cpu check via device_map only, and test meta weight.
        model.model.layers[0].self_attn.k_proj.weight = nn.Parameter(
            torch.empty((16, 16), device="meta"), requires_grad=False
        )

        # Even with hf_device_map indicating GPU residency for layer 0 self_attn, CPU weights on
        # a mixed model are only allowed when matching the non-offloaded placement; test hook &
        # device_map filtering on a CPU model where only disk/hook/meta are offloaded:
        cpu_model = self._build_rich_moe()
        cpu_model.hf_device_map = {
            "model.layers.0": "cpu",
            "model.layers.1": "disk",
        }
        cpu_model.model.layers[0].self_attn.v_proj._hf_hook = types.SimpleNamespace(offload=True)
        cpu_model.model.layers[0].self_attn.k_proj.weight = nn.Parameter(
            torch.empty((16, 16), device="meta"), requires_grad=False
        )
        targets = heal.moe_resident_lora_targets(cpu_model)
        assert "model.layers.0.self_attn.q_proj" in targets
        assert "model.layers.0.mlp.shared_expert.down_proj" in targets
        assert "model.layers.0.self_attn.v_proj" not in targets
        assert "model.layers.0.self_attn.k_proj" not in targets
        assert not any(t.startswith("model.layers.1.") for t in targets)

        # On a model with an accelerator entry in hf_device_map, CPU-mapped modules are excluded too.
        accel_targets = heal.moe_resident_lora_targets(model)
        assert not any("shared_expert" in t for t in accel_targets)
        assert not any(t.startswith("model.layers.1.") for t in accel_targets)

    def test_train_lora_moe_resident_option_wires_targets(self, monkeypatch):
        model = self._build_rich_moe()
        tok = _ToyWordTokenizer(vocab_size=32)
        pairs = [{"prompt": "hello there", "target": "paris is the capital of france"}]

        captured_cfg = {}

        def fake_lora_config(**kw):
            captured_cfg.update(kw)
            return kw

        fake_peft = types.SimpleNamespace(LoraConfig=fake_lora_config, get_peft_model=lambda m, cfg: m)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        terminator, _ = heal.response_terminator(tok, model)
        tokenized = [heal.training_sequences(tok, [p], terminator) for p in pairs]
        cache = heal.cache_teacher_topk_logits(model, tokenized, top_k=8)

        expected_targets = heal.moe_resident_lora_targets(model)
        record = heal.train_lora(
            model,
            tok,
            pairs,
            lr=1e-3,
            steps=2,
            batch_size=1,
            loss_mode="topk_kl",
            teacher_cache=cache,
            moe_resident=True,
        )
        assert captured_cfg["target_modules"] == expected_targets
        assert record["lora"]["target_modules"] == expected_targets

        with pytest.raises(ValueError, match="cannot specify both"):
            heal.train_lora(model, tok, pairs, target_modules=["q_proj"], moe_resident=True)

    def test_excludes_vlm_vision_and_audio_tower_attention(self):
        """Issue #1513 (Defect 6c): `moe_resident_lora_targets` scopes to `text_decoder_layers` on VLMs
        (excluding `visual.*`, `vision_tower.*`, `audio_tower.*`) and still excludes non-text modality
        prefixes on synthetic models without standard decoder layer paths."""
        vlm = nn.Module()
        vlm.model = nn.Module()
        vlm.model.language_model = nn.Module()
        vlm.model.language_model.layers = nn.ModuleList([_ToyMoEBlock(16, 24, 2, gate_style="mlp")])
        # Vision & audio towers carrying attention modules that must NOT become LoRA targets.
        vlm.model.visual = nn.Module()
        vis_blk = nn.Module()
        vis_blk.attn = _ToyAttention(16)
        vlm.model.visual.blocks = nn.ModuleList([vis_blk])
        vlm.model.vision_tower = nn.Module()
        vt_layer = nn.Module()
        vt_layer.self_attn = _ToyAttention(16)
        vlm.model.vision_tower.layers = nn.ModuleList([vt_layer])
        vlm.model.audio_tower = nn.Module()
        at_layer = nn.Module()
        at_layer.self_attn = _ToyAttention(16)
        vlm.model.audio_tower.layers = nn.ModuleList([at_layer])

        targets = heal.moe_resident_lora_targets(vlm)
        assert "model.language_model.layers.0.self_attn.q_proj" in targets
        assert "model.language_model.layers.0.mlp.shared_expert.down_proj" in targets
        assert not any("visual" in t or "vision_tower" in t or "audio_tower" in t for t in targets)

        # Fallback path on synthetic model without standard TEXT_DECODER_PATHS still excludes vision/audio.
        synth = nn.Module()
        blk = nn.Module()
        blk.self_attn = _ToyAttention(16)
        synth.blocks = nn.ModuleList([blk])
        synth.visual = nn.Module()
        synth.visual.attn = _ToyAttention(16)
        synth.vision_model = nn.Module()
        synth.vision_model.self_attn = _ToyAttention(16)
        synth.audio_tower = nn.Module()
        synth.audio_tower.self_attn = _ToyAttention(16)

        synth_targets = heal.moe_resident_lora_targets(synth)
        assert "blocks.0.self_attn.q_proj" in synth_targets
        assert not any("visual" in t or "vision_model" in t or "audio_tower" in t for t in synth_targets)
