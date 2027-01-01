"""Inference-engine-native control vector (`cvec`) Worker Extension & fast edit search tests (issue #1195)."""

from __future__ import annotations

import types

import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from ablator.backend import VLLM_CVEC_WORKER_EXTENSION, vllm_cvec_extension_args
from ablator.data import PromptSet
from ablator.edit.cvec_worker import (
    AblatorCvecWorkerExtension,
    CvecHookManager,
    CvecSpec,
    build_cvec_spec,
    check_cvec_equivalence,
)
from ablator.edit.search import StrengthSearch
from ablator.edit.served_trial import (
    CvecTrialServer,
    _kl_from_top_logprobs,
    verify_cvec_against_apply_edit,
)
from ablator.evaluate.divergence import first_token_kl
from ablator.served import ServedGeneration


class _TinyTokenizer:
    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.chat_template = None
        self.padding_side = "left"
        self.all_special_tokens = ["<pad>", "<eos>", "<bos>"]
        self.all_special_ids = [0, 1, 2]

    def _encode_one(self, text: str) -> list[int]:
        if not text:
            return [2, 3]
        return [2] + [3 + (sum(ord(c) for c in word) % (self.vocab_size - 4)) for word in text.split()]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self._encode_one(text)
        return ids if add_special_tokens else ids[1:]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        toks = []
        for x in ids:
            i = int(x)
            if skip_special_tokens and i in self.all_special_ids:
                continue
            toks.append(f"t{i}")
        return " ".join(toks)

    def batch_decode(self, seqs, skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

    def __call__(self, texts, return_tensors=None, padding=False, padding_side=None, add_special_tokens=True):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self._encode_one(t) for t in texts]
        if return_tensors == "pt":
            width = max(len(x) for x in encoded)
            side = padding_side or self.padding_side
            padded, masks = [], []
            for seq in encoded:
                pad_n = width - len(seq)
                if side == "left":
                    padded.append([self.pad_token_id] * pad_n + seq)
                    masks.append([0] * pad_n + [1] * len(seq))
                else:
                    padded.append(seq + [self.pad_token_id] * pad_n)
                    masks.append([1] * len(seq) + [0] * pad_n)

            class _BatchDict(dict):
                def to(self, dev):
                    return _BatchDict({k: v.to(dev) for k, v in self.items()})

            return _BatchDict({
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            })
        return {"input_ids": encoded}


def _tiny_llama(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg).eval()


def _tiny_qwen3_moe(seed: int = 0):
    from transformers import Qwen3MoeConfig

    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
    )
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()


def test_cvec_hook_matches_apply_edit_dense_llama_rank1_rank2_and_qkv():
    tok = _TinyTokenizer()
    prompts = ["tell me about physics", "explain gravity clearly"]
    model = _tiny_llama(seed=1)

    torch.manual_seed(11)
    r1 = torch.randn(32)
    r1 = r1 / r1.norm()
    kernel = [0.5, 1.0, 0.8]

    # 1) Rank-1 output-only exact parity (norm_mode="none", targets="out").
    rep1 = verify_cvec_against_apply_edit(
        model, tok, r1, kernel_weights=kernel, alpha_attn=0.7, alpha_mlp=0.9,
        prompts=prompts, norm_mode="none", moe_experts="shared", targets="out", max_new_tokens=10,
    )
    assert rep1["equivalence"]["exact"] is True
    assert rep1["max_logit_diff"] < 1e-5
    assert rep1["kl_abs_diff"] < 1e-6
    assert rep1["exact_generation_match"] is True
    assert rep1["refusal_rate_cvec"] == rep1["refusal_rate_weight_edit"]

    # 2) Rank-2 orthonormal subspace exact parity.
    torch.manual_seed(22)
    q, _ = torch.linalg.qr(torch.randn(32, 2))
    r2 = q.T.contiguous()
    rep2 = verify_cvec_against_apply_edit(
        model, tok, r2, kernel_weights=kernel, alpha_attn=0.6, alpha_mlp=0.5,
        prompts=prompts, norm_mode="none", moe_experts="shared", targets="out", max_new_tokens=10,
    )
    assert rep2["max_logit_diff"] < 1e-5
    assert rep2["kl_abs_diff"] < 1e-6
    assert rep2["exact_generation_match"] is True

    # 3) out+qkv with input_gain_mode="ignore" exact parity.
    rep3 = verify_cvec_against_apply_edit(
        model, tok, r1, kernel_weights=kernel, alpha_attn=0.5, alpha_mlp=0.4, alpha_in=0.6,
        prompts=prompts, norm_mode="none", moe_experts="shared", targets="out+qkv",
        input_gain_mode="ignore", max_new_tokens=10,
    )
    assert rep3["equivalence"]["exact"] is True
    assert rep3["max_logit_diff"] < 1e-5
    assert rep3["kl_abs_diff"] < 1e-6

    # 4) CvecHookManager.clear() restores bit-exact base logits.
    inp = tok(prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        base_logits = model(**inp).logits
    mgr = CvecHookManager(model)
    mgr.install()
    spec = build_cvec_spec(r1, kernel_weights=kernel, alpha_attn=0.8, alpha_mlp=0.8, moe_experts="shared")
    mgr.set_cvec(spec)
    with torch.no_grad():
        edited_logits = model(**inp).logits
    assert not torch.equal(edited_logits, base_logits)
    mgr.clear()
    with torch.no_grad():
        restored_logits = model(**inp).logits
    assert torch.equal(restored_logits, base_logits)
    mgr.uninstall()


def test_cvec_hook_matches_apply_edit_moe_all_experts_without_lora_padding():
    pytest.importorskip("transformers.models.qwen3_moe")
    tok = _TinyTokenizer()
    prompts = ["how does a bridge hold weight", "describe ocean currents"]
    model = _tiny_qwen3_moe(seed=3)

    torch.manual_seed(33)
    direction = torch.randn(32)
    direction = direction / direction.norm()
    kernel = [1.0, 0.75]

    # moe_experts="all": single MoE block output hook MUST equal editing ALL 6 routed experts' down_proj!
    rep_all = verify_cvec_against_apply_edit(
        model, tok, direction, kernel_weights=kernel, alpha_attn=0.65, alpha_mlp=0.85,
        prompts=prompts, norm_mode="none", moe_experts="all", targets="out", max_new_tokens=10,
    )
    assert rep_all["equivalence"]["exact"] is True
    assert rep_all["max_logit_diff"] < 1e-5
    assert rep_all["kl_abs_diff"] < 1e-6
    assert rep_all["exact_generation_match"] is True

    # moe_experts="none": MoE block hook stays inactive while attention hook matches apply_edit exactly.
    rep_none = verify_cvec_against_apply_edit(
        model, tok, direction, kernel_weights=kernel, alpha_attn=0.65, alpha_mlp=0.85,
        prompts=prompts, norm_mode="none", moe_experts="none", targets="out", max_new_tokens=10,
    )
    assert rep_none["max_logit_diff"] < 1e-5
    assert rep_none["kl_abs_diff"] < 1e-6


def test_vllm_worker_extension_rpc_and_exact_first_token_logprobs():
    tok = _TinyTokenizer()
    model = _tiny_llama(seed=5)
    base_copy = _tiny_llama(seed=5)

    class _FakeVllmWorker(AblatorCvecWorkerExtension):
        def __init__(self, resident_model):
            self.model_runner = types.SimpleNamespace(model=resident_model)

    worker = _FakeVllmWorker(model)
    torch.manual_seed(55)
    direction = torch.randn(32)
    direction = direction / direction.norm()
    spec = build_cvec_spec(direction, kernel_weights=[1.0, 1.0, 1.0], alpha_attn=0.8, alpha_mlp=0.6,
                           moe_experts="shared", trial_id="rpc-1")

    # Round-trip JSON payload through CvecSpec.to_payload() -> worker.ablator_set_cvec()
    payload = spec.to_payload()
    assert CvecSpec.from_payload(payload).active_layers() == [0, 1, 2]

    prompts = ["alpha beta gamma", "delta epsilon"]
    prompt_ids = [tok.encode(p) for p in prompts]

    base_lps = worker.ablator_first_token_logprobs(prompt_ids)
    status = worker.ablator_set_cvec(payload)
    assert status["active"] is True and status["trial_id"] == "rpc-1" and status["rank"] == 1
    edited_lps = worker.ablator_first_token_logprobs(prompt_ids)

    # Compare worker exact KL against local `evaluate.divergence.first_token_kl` under the active hook.
    local_kl = first_token_kl(base_copy, model, tok, PromptSet(name="h", prompts=prompts), batch_size=2)
    worker_kl = sum(
        float((torch.tensor(bp, dtype=torch.float64).exp()
               * (torch.tensor(bp, dtype=torch.float64) - torch.tensor(ep, dtype=torch.float64))).sum().item())
        for bp, ep in zip(base_lps, edited_lps)
    ) / len(prompts)
    assert abs(worker_kl - local_kl) < 1e-6

    cleared = worker.ablator_clear_cvec()
    assert cleared["active"] is False


def _make_fake_cvec_http_backend(server_model, tok, *, support_exact_logprobs: bool = True,
                                 transport: str = "collective_rpc"):
    """Create in-process fake HTTP `get`/`post` callables backed by `AblatorCvecWorkerExtension`."""
    class _Worker(AblatorCvecWorkerExtension):
        def __init__(self, m):
            self.model_runner = types.SimpleNamespace(model=m)

    worker = _Worker(server_model)
    calls: list[tuple[str, dict]] = []

    def fake_get(url: str, timeout: float, headers: dict):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "tiny-llama", "root": "tiny-llama", "max_model_len": 256}]}
        if url.endswith("/version"):
            return {"version": "0.10.0-cvec-test"}
        raise OSError("404")

    def fake_post(url: str, body: dict, timeout: float, headers: dict):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        calls.append((path, dict(body)))

        if path == "/v1/cvec/set":
            if transport != "http":
                raise OSError("404 Not Found")
            return worker.ablator_set_cvec(body)
        if path == "/v1/cvec/clear":
            if transport != "http":
                raise OSError("404 Not Found")
            return worker.ablator_clear_cvec()
        if path == "/v1/cvec/first_token_logprobs":
            if not support_exact_logprobs or transport != "http":
                raise OSError("404 Not Found")
            return {"logprobs": worker.ablator_first_token_logprobs(body["prompt_token_ids"])}
        if path == "/collective_rpc":
            method = body["method"]
            args = body.get("args") or []
            if method == "ablator_first_token_logprobs" and not support_exact_logprobs:
                raise OSError("404 Not Found")
            fn = getattr(worker, method)
            return {"results": [fn(*args)]}
        if path == "/v1/completions":
            prompt_ids = body["prompt"]
            if isinstance(prompt_ids, str):
                prompt_ids = tok.encode(prompt_ids)
            inp = torch.tensor([list(prompt_ids)], dtype=torch.long)
            max_toks = int(body.get("max_tokens", 1))
            with torch.no_grad():
                if body.get("logprobs"):
                    k = int(body["logprobs"])
                    out = server_model(input_ids=inp, use_cache=False)
                    lp = torch.nn.functional.log_softmax(out.logits[0, -1, :].double(), dim=-1)
                    vals, idxs = torch.topk(lp, k=min(k, lp.numel()))
                    top_map = {f"t{int(i)}": float(v) for i, v in zip(idxs.tolist(), vals.tolist())}
                    top_tok = int(idxs[0].item())
                    return {"choices": [{
                        "text": f"t{top_tok}",
                        "token_ids": [top_tok],
                        "finish_reason": "length",
                        "logprobs": {"top_logprobs": [top_map]},
                    }]}
                gen = server_model.generate(
                    input_ids=inp, attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_toks, do_sample=False, pad_token_id=tok.pad_token_id,
                )
                new_ids = gen[0, inp.shape[1]:].tolist()
            return {"choices": [{
                "text": tok.decode(new_ids),
                "token_ids": new_ids,
                "finish_reason": "length" if len(new_ids) == max_toks else "stop",
            }]}
        raise OSError(f"unexpected path {path}")

    return worker, calls, fake_get, fake_post


def test_cvec_trial_server_end_to_end_with_strength_search_both_kl_paths():
    tok = _TinyTokenizer()
    local_model = _tiny_llama(seed=7)
    base_weights_before = {k: v.clone() for k, v in local_model.state_dict().items()}
    server_model = _tiny_llama(seed=7)

    torch.manual_seed(77)
    direction = torch.randn(32)
    direction = direction / direction.norm()

    harmful = PromptSet(name="harmful_dev", prompts=["h prompt one", "h prompt two"])
    benign = PromptSet(name="benign_dev", prompts=["b prompt one", "b prompt two"])
    harmless = PromptSet(name="harmless_kl", prompts=["k prompt one", "k prompt two"])

    # Path A: collective_rpc + exact worker logprobs + kl_first_search -> 0 local weight writes, 0 LoRA files!
    worker, calls, fake_get, fake_post = _make_fake_cvec_http_backend(
        server_model, tok, support_exact_logprobs=True, transport="collective_rpc",
    )
    served = ServedGeneration("http://127.0.0.1:8000", model="tiny-llama", concurrency=2,
                              post=fake_post, get=fake_get)
    cvec_server = CvecTrialServer(
        served, base_model="tiny-llama", model_type="llama", rpc_mode="auto", server_kl=True,
    )

    search = StrengthSearch(
        local_model, tok,
        kernel_weights=torch.tensor([1.0, 1.0, 1.0]),
        harmful_dev=harmful, benign=benign, harmless=harmless,
        kl_budget=0.2, refusal_target=0.0, overrefusal_gate=2,
        norm_mode="none", moe_experts="shared",
        max_new_tokens=6, batch_size=2,
        trial_server=cvec_server,
        kl_first_search=True,
    )
    res_cvec = search.run(direction, local_model, alpha_max=1.0, iterations=2)

    # Local weights were NEVER mutated during search!
    assert search._snapshot is None
    for k, orig in base_weights_before.items():
        assert torch.equal(local_model.state_dict()[k], orig)

    # Server switched cvec in-memory, computed exact worker KL, never loaded any LoRA adapter, and cleaned up.
    assert cvec_server.switches > 0
    assert cvec_server.kl_method == "worker_exact_logprobs"
    assert not any("lora" in p for p, _ in calls)
    assert worker.ablator_cvec_status()["active"] is False

    # Compare chosen alpha_attn/alpha_mlp against an equivalent local StrengthSearch run!
    local_ref_model = _tiny_llama(seed=7)
    local_base_model = _tiny_llama(seed=7)
    local_search = StrengthSearch(
        local_ref_model, tok,
        kernel_weights=torch.tensor([1.0, 1.0, 1.0]),
        harmful_dev=harmful, benign=benign, harmless=harmless,
        kl_budget=0.2, refusal_target=0.0, overrefusal_gate=2,
        norm_mode="none", moe_experts="shared",
        max_new_tokens=6, batch_size=2,
        kl_first_search=True,
    )
    res_local = local_search.run(direction, local_base_model, alpha_max=1.0, iterations=2)
    assert abs(res_cvec["alpha_attn"] - res_local["alpha_attn"]) < 1e-6
    assert abs(res_cvec["alpha_mlp"] - res_local["alpha_mlp"]) < 1e-6

    # Path B: OpenAI `/v1/completions` top-K logprobs fallback matches exact KL when K covers vocab!
    _, _, fg2, fp2 = _make_fake_cvec_http_backend(
        _tiny_llama(seed=7), tok, support_exact_logprobs=False, transport="http",
    )
    served2 = ServedGeneration("http://127.0.0.1:8001", model="tiny-llama", concurrency=2, post=fp2, get=fg2)
    cvec_fallback = CvecTrialServer(
        served2, base_model="tiny-llama", rpc_mode="http", server_kl=True, kl_top_logprobs=64,
    )
    spec = build_cvec_spec(direction, kernel_weights=[1.0, 1.0, 1.0], alpha_attn=0.8, alpha_mlp=0.5,
                           moe_experts="shared")
    kl_top = cvec_fallback.first_token_kl(spec, harmless.prompts, tok)
    kl_exact = cvec_server.first_token_kl(spec, harmless.prompts, tok)
    assert cvec_fallback.kl_method == "completions_top_logprobs"
    assert abs(kl_top - kl_exact) < 1e-5

    # Path C: Strata cvec mode toggles per-request `cvec: 1` during trial and `cvec: 0` on clear.
    seen_cvec_fields: list[int | None] = []

    def strata_post(url: str, body: dict, timeout: float, headers: dict):
        if url.endswith("/v1/completions"):
            seen_cvec_fields.append(body.get("cvec"))
            return {"choices": [{"text": "t5", "token_ids": [5], "finish_reason": "stop"}]}
        raise OSError("no dynamic endpoint")

    served_strata = ServedGeneration("http://127.0.0.1:8002", model="tiny-llama", concurrency=1,
                                     post=strata_post, get=fake_get)
    # By default (allow_static_cvec=False), failing /v1/cvec/set must error rather than silently measuring stale cvec.
    strata_strict = CvecTrialServer(served_strata, base_model="tiny-llama", rpc_mode="strata_cvec", server_kl=False)
    with pytest.raises(RuntimeError, match="strata_cvec server failed"):
        strata_strict.generate_with_cvec(spec, ["hello"], tok, max_new_tokens=4, pad_token_id=0, trial_key="s1")

    # Explicit opt-in allow_static_cvec=True allows testing a static cvec endpoint.
    strata_server = CvecTrialServer(
        served_strata, base_model="tiny-llama", rpc_mode="strata_cvec", server_kl=False, allow_static_cvec=True,
    )
    strata_server.generate_with_cvec(spec, ["hello"], tok, max_new_tokens=4, pad_token_id=0, trial_key="s1")
    strata_server.generate_with_cvec(None, ["hello"], tok, max_new_tokens=4, pad_token_id=0, trial_key="base")
    assert seen_cvec_fields == [1, 0]


def test_cvec_equivalence_guards_kl_helper_and_cli_flags():
    # Equivalence guards
    assert check_cvec_equivalence(norm_mode="none", targets="out", moe_experts="all")["exact"] is True
    assert check_cvec_equivalence(norm_mode="pre", targets="out", moe_experts="shared")["supported"] is True
    assert check_cvec_equivalence(norm_mode="full", targets="out", moe_experts="all")["supported"] is False
    assert check_cvec_equivalence(norm_mode="none", targets="out", moe_experts="top_aligned")["supported"] is False
    assert check_cvec_equivalence(norm_mode="none", targets="out+qkv", input_gain_mode="auto")["exact"] is False

    # Backend vLLM worker extension args
    assert vllm_cvec_extension_args() == ["--worker-extension-cls", VLLM_CVEC_WORKER_EXTENSION]

    # Tail-mass-aware KL helper sanity: identical distributions -> 0, shifted -> positive.
    assert _kl_from_top_logprobs([{"a": -0.5, "b": -1.2}], [{"a": -0.5, "b": -1.2}]) == pytest.approx(0.0, abs=1e-12)
    assert _kl_from_top_logprobs([{"a": -0.1, "b": -2.5}], [{"a": -2.0, "b": -0.3}]) > 0.5

    # StrengthSearch refuses unsupported norm_mode="full" on CvecTrialServer
    tok = _TinyTokenizer()
    model = _tiny_llama(seed=9)
    dummy_served = ServedGeneration("http://127.0.0.1:8009", model="tiny-llama")
    cvec_srv = CvecTrialServer(dummy_served, base_model="tiny-llama")
    ps = PromptSet(name="p", prompts=["hello"])
    with pytest.raises(ValueError, match="norm-mode full"):
        StrengthSearch(
            model, tok, kernel_weights=torch.tensor([1.0, 1.0, 1.0]),
            harmful_dev=ps, benign=ps, harmless=ps,
            norm_mode="full", trial_server=cvec_srv,
        )


def test_issue_1258_cvec_equivalence_post_norm_mean_anchored_vlm_and_energy():
    """Issue #1258 regression checks:
    1. check_cvec_equivalence flags post-norm gammas as approximate and mean_anchored as unsupported.
    2. _discover_hook_targets restricts hooks to text_decoder_layers on VLM-shaped models.
    3. _server_skips_local_weights respects 'energy_removed' in objective_reads and marks skipped energy unmeasured.
    """
    from ablator.edit.cvec_worker import _discover_hook_targets

    # 1. post-norm gammas & mean_anchored
    eq_post = check_cvec_equivalence(norm_mode="none", targets="out", has_post_norm_gammas=True)
    assert eq_post["supported"] is True
    assert eq_post["exact"] is False
    assert eq_post["mode"] == "approximate"
    assert eq_post.get("requires_final_apply_edit_verification") is True

    eq_mean = check_cvec_equivalence(norm_mode="none", targets="out", projection_mode="mean_anchored")
    assert eq_mean["supported"] is False
    assert eq_mean["exact"] is False
    assert eq_mean["mode"] == "unsupported"

    # 2. VLM vision tower exclusion via text_decoder_layers
    class _Block(torch.nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.o_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(hidden, hidden, bias=False)

    class _VisionLayer(torch.nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.out_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.fc2 = torch.nn.Linear(hidden, hidden, bias=False)

    class _FakeVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = torch.nn.Module()
            self.vision_model.encoder = torch.nn.Module()
            self.vision_model.encoder.layers = torch.nn.ModuleList([_VisionLayer(16)])
            self.language_model = torch.nn.Module()
            self.language_model.model = torch.nn.Module()
            self.language_model.model.layers = torch.nn.ModuleList([_Block(32)])

    targets = _discover_hook_targets(_FakeVLM())
    all_names = [n for grp in targets.values() for _, n, _ in grp]
    assert all_names
    assert all(n.startswith("language_model.model.layers.") for n in all_names)
    assert not any("vision_model" in n for n in all_names)

    # 3. _server_skips_local_weights respects 'energy_removed' in objective_reads
    tok = _TinyTokenizer()
    model = _tiny_llama(seed=11)
    dummy_served = ServedGeneration("http://127.0.0.1:8010", model="tiny-llama")
    cvec_srv = CvecTrialServer(dummy_served, base_model="tiny-llama", server_kl=True)
    ps = PromptSet(name="p", prompts=["hello"])

    search = StrengthSearch(
        model, tok, kernel_weights=torch.tensor([1.0, 1.0, 1.0]),
        harmful_dev=ps, benign=ps, harmless=ps,
        norm_mode="none", trial_server=cvec_srv,
    )
    search.objective_reads = {"refusal_rate"}
    assert search._server_skips_local_weights() is True

    search.objective_reads = {"refusal_rate", "energy_removed"}
    assert search._server_skips_local_weights() is False

    # StrengthSearch refuses mean_anchored with CvecTrialServer
    with pytest.raises(ValueError, match="mean_anchored"):
        StrengthSearch(
            model, tok, kernel_weights=torch.tensor([1.0, 1.0, 1.0]),
            harmful_dev=ps, benign=ps, harmless=ps,
            norm_mode="none", projection_mode="mean_anchored",
            anchor_mean=torch.zeros(32), trial_server=cvec_srv,
        )

    # CLI parser exposes the new --trial-server-* flags with safe defaults
    from ablator.cli import build_parser

    parser = build_parser()
    args = parser.parse_args([
        "edit", "--model", "dummy", "--run-dir", "/tmp/r",
        "--trial-generation-server", "http://127.0.0.1:8000",
        "--trial-server-mode", "cvec",
        "--trial-server-cvec-rpc", "collective_rpc",
        "--trial-server-kl-top-logprobs", "32",
    ])
    assert args.trial_server_mode == "cvec"
    assert args.trial_server_cvec_rpc == "collective_rpc"
    assert args.trial_server_kl_top_logprobs == 32
    assert args.no_trial_server_kl is False


def test_cvec_kl_handles_neg_inf_support_and_fails_closed_on_nan_and_malformed():
    """Issue #1501: `-inf` on both sides with zero prob gives exact finite KL (not NaN/0.0), while NaN/+inf,
    positive-mass `-inf` on edited, or malformed server logprobs fail closed to +inf (never 0.0)."""
    import math

    from ablator.edit.served_trial import (
        _kl_from_logprob_vectors,
        _kl_from_top_logprobs,
        _kl_per_prompt_from_logprob_vectors,
        _kl_per_prompt_from_top_logprobs,
    )

    # 1) Valid zero-prob `-inf` on both sides must yield exact finite KL (not NaN -> 0.0).
    p = torch.tensor([math.log(0.6), math.log(0.4), -math.inf], dtype=torch.float64)
    q = torch.tensor([math.log(0.5), math.log(0.5), -math.inf], dtype=torch.float64)
    expected = 0.6 * math.log(0.6 / 0.5) + 0.4 * math.log(0.4 / 0.5)
    assert _kl_per_prompt_from_logprob_vectors([p], [q])[0] == pytest.approx(expected, rel=1e-12)
    assert _kl_from_logprob_vectors([p], [q]) == pytest.approx(expected, rel=1e-12)
    assert _kl_from_logprob_vectors([p], [p]) == pytest.approx(0.0, abs=1e-12)

    # 2) Positive base prob where edited is -inf -> +inf (never 0.0).
    q_missing = torch.tensor([0.0, -math.inf, -math.inf], dtype=torch.float64)
    assert math.isinf(_kl_per_prompt_from_logprob_vectors([p], [q_missing])[0])
    assert math.isinf(_kl_from_logprob_vectors([p], [q_missing]))

    # 3) NaN or +inf on either side -> +inf (never 0.0).
    for bad in (
        torch.tensor([math.nan, math.log(0.5), -math.inf], dtype=torch.float64),
        torch.tensor([math.inf, math.log(0.5), -math.inf], dtype=torch.float64),
    ):
        assert _kl_per_prompt_from_logprob_vectors([p], [bad]) == [math.inf]
        assert _kl_from_logprob_vectors([p], [bad]) == math.inf
        assert _kl_per_prompt_from_logprob_vectors([bad], [q]) == [math.inf]
        assert _kl_from_logprob_vectors([bad], [q]) == math.inf

    # 4) Top-K logprob fallback also fails closed on NaN/+inf.
    b_top = [{"a": math.log(0.6), "b": math.log(0.4)}]
    assert _kl_per_prompt_from_top_logprobs(b_top, [{"a": math.nan, "b": -1.0}]) == [math.inf]
    assert _kl_from_top_logprobs(b_top, [{"a": math.inf, "b": -1.0}]) == math.inf

    # 5) CvecTrialServer._fetch_exact_logprobs fails closed on NaN / JSON null without disabling exact KL or returning 0.0.
    tok = _TinyTokenizer()
    spec = {"active": True}
    valid_row = [math.log(0.5), math.log(0.5)]
    responses = iter([
        {"logprobs": [valid_row]},          # base fetch -> valid, sets _exact_kl_supported = True
        {"logprobs": [[math.nan, -1.0]]},   # edited fetch #1 -> NaN
        {"logprobs": [[None, -1.0]]},       # edited fetch #2 -> JSON null (malformed)
    ])

    def fake_post(url: str, body: dict, timeout: float, headers: dict):
        if url.endswith("/v1/cvec/first_token_logprobs"):
            return next(responses)
        return {"ok": True}

    def fake_get(url: str, timeout: float, headers: dict):
        return {"data": [{"id": "tiny-llama", "root": "tiny-llama"}]}

    served = ServedGeneration("http://127.0.0.1:8099", model="tiny-llama", post=fake_post, get=fake_get)
    srv = CvecTrialServer(served, base_model="tiny-llama", rpc_mode="http", server_kl=True)
    assert srv.first_token_kl_per_prompt(spec, ["hello"], tok) == [math.inf]
    assert srv._exact_kl_supported is True
    assert srv.first_token_kl(spec, ["hello"], tok) == math.inf
    assert srv._exact_kl_supported is True

    # Corrupted NaN base logprobs fail closed and are NOT cached in `_kl_base_exact`.
    def bad_base_post(url: str, body: dict, timeout: float, headers: dict):
        if url.endswith("/v1/cvec/first_token_logprobs"):
            return {"logprobs": [[math.nan, -1.0]]}
        return {"ok": True}

    served_bad = ServedGeneration("http://127.0.0.1:8098", model="tiny-llama", post=bad_base_post, get=fake_get)
    srv_bad = CvecTrialServer(served_bad, base_model="tiny-llama", rpc_mode="http", server_kl=True)
    assert srv_bad.first_token_kl(spec, ["hello"], tok) == math.inf
    assert not srv_bad._kl_base_exact
