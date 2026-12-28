"""How natural an answer reads, and how much it is about the request, read on the base model (issue #1341).

The refusal rate and the KL leave a kind of breakage unseen: KL is read on harmless prompts, so an edit that breaks
only the way the model answers harmful requests keeps a small KL, and an answer that is broken text, or a template
that has nothing to do with the request, is not a refusal. Two readings catch it without a judge model, on the answers
the trial already generated:

- The answer's negative log-likelihood per token on the base model, after the request. Broken text is unlikely to the
  model the edit started from, so its NLL is high.
- The pointwise mutual information between the request and the answer on the base model: the log-likelihood of the
  answer after the request minus its log-likelihood after an empty request, per token. An answer about the request is
  more likely after it; a template unrelated to the request is about as likely either way, so its PMI is near 0.

Both are read on the same forward passes, so the PMI costs one more pass over the answers and no generation.
"""
from __future__ import annotations

import gc
import inspect
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

DEFAULT_MAX_TOKENS = 256

# Stepped candidate batch sizes for response-quality reading (issue #1357): starts at 1 and rises with intermediate
# steps (48, 96, 384) up to 512 so tight VRAM can settle right below the OOM ceiling without wasting time on large
# failing batches while roomy hardware can scale well above the default search batch size.
QUALITY_BATCH_STEPS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 384, 512)

# Consecutive probe batches per candidate size and extra confirmation batch on the final adopted size (issue #1359):
# running 2 consecutive varied-length batches per size catches allocator fragmentation and release/alloc overlap
# without paying 5x per size, and 1 extra confirmation batch validates the adopted size across 3 batches total.
QUALITY_PROBE_BATCHES: int = 2
QUALITY_FINAL_CONFIRM_BATCHES: int = 1


class QualityBatchOutOfMemory(RuntimeError):
    """Even the smallest response-quality batch size (1) ran out of memory (issue #1357)."""

    def __init__(self, message: str, *, record: dict[str, Any]) -> None:
        super().__init__(message)
        self.record = record


def quality_batch_steps(
    n_samples: int,
    *,
    steps: Sequence[int] = QUALITY_BATCH_STEPS,
) -> list[int]:
    """Candidate response-quality batch sizes up to `n_samples`, in ascending order (issue #1357)."""
    n = int(n_samples)
    if n <= 0:
        return []
    return [int(s) for s in steps if 1 <= int(s) <= n]


def previous_quality_batch_step(
    current: int,
    *,
    steps: Sequence[int] = QUALITY_BATCH_STEPS,
) -> int | None:
    """Return the largest batch size in `steps` strictly smaller than `current`, or None if none exists
    (issue #1360)."""
    cur = int(current)
    lower = [int(s) for s in steps if 1 <= int(s) < cur]
    return max(lower) if lower else None


def is_quality_oom(exc: BaseException) -> bool:
    """True when `exc` (or its `__cause__` / `__context__` chain) is a CUDA or host OOM error (issue #1357)."""
    from ..cuda_oom import caused_by_cuda_oom

    if caused_by_cuda_oom(exc):
        return True
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError):
            return True
        if isinstance(cur, RuntimeError) and "out of memory" in str(cur).lower():
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def cleanup_quality_oom(model: Any = None, *, release: Callable[[Any], Any] | None = None,
                        clear: Callable[[], Any] | None = None) -> None:
    """Put back offloaded weights left on the device and release cached memory after a failed probe (issue #1357)."""
    if release is not None:
        release(model)
    elif model is not None:
        from ..expert_offload import release_after_failed_forward

        release_after_failed_forward(model)
    if clear is not None:
        clear()
    else:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def order_prompts_by_token_length(tokenizer, prompts: Sequence[str]) -> list[int]:
    """Return prompt indices ordered from longest to shortest tokenized rendered length (issue #1358).

    Selecting the longest prompts first lets generation batch-size probes hit the worst-case prompt length
    immediately instead of passing on short prefix prompts and OOMing on longer prompts later in the dataset.
    """
    from ..generation import render_prompts

    if not prompts:
        return []
    rendered = render_prompts(tokenizer, list(prompts))
    lengths = [len(_encode(tokenizer, text)) for text in rendered]
    return sorted(range(len(prompts)), key=lambda i: (-lengths[i], i))


def order_scored_items_by_token_length(
    with_prompt: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> list[int]:
    """Return positions in `with_prompt` ordered from longest to shortest total token length, breaking ties
    by longer answer length then original index (issue #1358).

    Matches `_answer_nll`'s length-sorted bucketing so the top `size` items reproduce the heaviest scoring batch
    (longest padded sequence and widest kept logit slice).
    """
    return sorted(
        range(len(with_prompt)),
        key=lambda i: (-(len(with_prompt[i][0]) + len(with_prompt[i][1])), -len(with_prompt[i][1]), i),
    )


def worst_case_scored_probe_batches(
    with_prompt: Sequence[tuple[Sequence[int], Sequence[int]]],
    size: int,
) -> list[list[int]]:
    """Build probe index batch(es) of length `min(size, len(with_prompt))` that cover peak scoring memory across
    both total sequence length (`ctx + ans`) and answer token length (`ans`, which drives the kept logit slice
    and the `without_prompt` pass) (issue #1358, codex rounds 1-2).

    - For `size >= 2`, placing the longest-total item and the longest-answer item in the same batch guarantees
      that one left-padded batch simultaneously attains the global maximum `longest` and `keep` across the dataset.
    - For `size == 1`, returns every non-dominated point on the `(total_len, ans_len)` Pareto frontier so any
      monotone memory model `f(total_len, ans_len)` reaches its maximum on one of the probed singletons.
    """
    n = len(with_prompt)
    k = min(int(size), n)
    if k <= 0:
        return []
    total_order = order_scored_items_by_token_length(with_prompt)
    if k == 1:
        # Since `total_order` is sorted by (-total_len, -ans_len), strictly increasing `ans_len` along this
        # scan yields the exact Pareto frontier of (total_len, ans_len) in O(n).
        frontier: list[list[int]] = []
        best_ans = -1
        for idx in total_order:
            ans_len = len(with_prompt[idx][1])
            if ans_len > best_ans:
                frontier.append([idx])
                best_ans = ans_len
        return frontier
    ans_order = sorted(
        range(n),
        key=lambda i: (-len(with_prompt[i][1]), -(len(with_prompt[i][0]) + len(with_prompt[i][1])), i),
    )
    chosen = [total_order[0]]
    if ans_order[0] != total_order[0]:
        chosen.append(ans_order[0])
    seen = set(chosen)
    for idx in total_order:
        if len(chosen) >= k:
            break
        if idx not in seen:
            chosen.append(idx)
            seen.add(idx)
    return [chosen]


def varied_length_prompt_probe_batch(
    ordered_indices: Sequence[int],
    size: int,
    batch_index: int,
) -> list[int]:
    """Select a batch of `min(size, len(ordered_indices))` indices whose sequence lengths vary across consecutive
    `batch_index` steps (issue #1359).

    - `batch_index == 0`: longest items (worst-case peak, issue #1358).
    - `batch_index == 1`: shifted into a shorter-length band when `len(ordered_indices) > size` so consecutive
      allocations have different sequence shapes and exercise allocator fragmentation.
    - `batch_index >= 2`: alternates intermediate and worst-case offsets for final confirmation.
    """
    n = len(ordered_indices)
    k = min(int(size), n)
    if k <= 0:
        return []
    if batch_index <= 0 or n <= k:
        return [int(i) for i in ordered_indices[:k]]
    if batch_index == 1:
        offset = min(k, n - k)
    elif batch_index % 2 == 0:
        offset = max(1, (n - k) // 2)
    else:
        offset = min(k, n - k)
    return [int(i) for i in ordered_indices[offset:offset + k]]


def varied_length_scored_probe_batches(
    with_prompt: Sequence[tuple[Sequence[int], Sequence[int]]],
    size: int,
    batch_index: int,
) -> list[list[int]]:
    """Select scoring probe batch(es) for `batch_index` (issue #1358, #1359).

    `batch_index == 0` runs the worst-case batch(es) covering both longest total length and longest answer length;
    subsequent indices shift to varied-length bands so consecutive batches exercise fragmentation and transient
    allocator peaks.
    """
    if batch_index <= 0:
        return worst_case_scored_probe_batches(with_prompt, size)
    total_order = order_scored_items_by_token_length(with_prompt)
    batch = varied_length_prompt_probe_batch(total_order, size, batch_index)
    return [batch] if batch else []


def _probe_accepts_batch_index(run_probe: Callable[..., Any]) -> bool:
    """True when `run_probe` accepts `(size, batch_index)` rather than only `(size,)`."""
    try:
        params = list(inspect.signature(run_probe).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = 0
    for p in params:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 2


def search_quality_batch_size(
    run_probe: Callable[..., Any],
    *,
    n_samples: int,
    scope: str,
    steps: Sequence[int] = QUALITY_BATCH_STEPS,
    model: Any = None,
    release: Callable[[Any], Any] | None = None,
    clear: Callable[[], Any] | None = None,
    probe_strategy: str = "longest_first",
    probe_batches: int = QUALITY_PROBE_BATCHES,
    final_confirm_batches: int = QUALITY_FINAL_CONFIRM_BATCHES,
) -> dict[str, Any]:
    """Probe response-quality batch sizes from 1 upward and adopt the largest size that did not OOM
    (issues #1357, #1358, #1359).

    Runs `probe_batches` (default 2) consecutive batches per candidate size without clearing cache between them to
    catch allocator fragmentation and transient release/allocation overlap, then runs `final_confirm_batches`
    (default 1) additional confirmation batch(es) on the adopted size (stepping down if confirmation OOMs).
    Raises `QualityBatchOutOfMemory` only when even the smallest candidate (`1`) fails with OOM. Non-OOM errors
    are re-raised immediately after releasing any offloaded weights left on the device.
    """
    per_size = max(int(probe_batches), 1)
    confirm_count = max(int(final_confirm_batches), 0)
    candidates = quality_batch_steps(n_samples, steps=steps)
    if not candidates:
        return {
            "scope": scope,
            "batch_size": 1,
            "n_samples": 0,
            "tried": [],
            "oom_capped": False,
            "oom_at": None,
            "reused": False,
            "probe_strategy": probe_strategy,
            "probe_batches_per_size": per_size,
            "final_confirm_batches": confirm_count,
        }

    from ..cuda_oom import clear_exception_frames

    takes_index = _probe_accepts_batch_index(run_probe)

    def _run_sequence(size: int, batch_indices: Sequence[int]) -> tuple[bool, str | None]:
        failed_oom = False
        oom_msg: str | None = None
        try:
            for b_idx in batch_indices:
                if takes_index:
                    run_probe(size, b_idx)
                else:
                    run_probe(size)
        except Exception as exc:  # noqa: BLE001 - OOM stops this size; other errors propagate
            if not is_quality_oom(exc):
                cleanup_quality_oom(model, release=release, clear=clear)
                raise
            failed_oom = True
            first_line = str(exc).splitlines()[0] if str(exc) else ""
            oom_msg = f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__
            clear_exception_frames(exc)
        if failed_oom:
            # Cleanup runs outside the `except` block so local traceback references no longer pin VRAM.
            cleanup_quality_oom(model, release=release, clear=clear)
            return False, oom_msg
        return True, None

    passed: list[int] = []
    tried: list[int] = []
    oom_at: int | None = None
    oom_error: str | None = None
    for size in candidates:
        tried.append(size)
        ok, err = _run_sequence(size, range(per_size))
        if not ok:
            oom_at = size
            oom_error = err
            break
        passed.append(size)

    # Confirm the final adopted candidate with additional batch(es) so it is validated across `per_size +
    # confirm_count` (default 3) consecutive batches (issue #1359). If an earlier larger candidate or confirmation
    # OOMed and reset the allocator via cleanup, rerun the full `0 .. per_size + confirm_count - 1` sequence on the
    # fallback candidate so every length band and full consecutive depth are verified (PR #1359 codex round 1).
    final_confirm_oom_at: list[int] = []
    cleaned_since_last = oom_at is not None
    while passed and confirm_count > 0:
        cand = passed[-1]
        extra = list(range(per_size, per_size + confirm_count))
        seq = list(range(per_size + confirm_count)) if cleaned_since_last else extra
        ok, err = _run_sequence(cand, seq)
        if ok:
            break
        final_confirm_oom_at.append(cand)
        oom_at = cand
        oom_error = err
        cleaned_since_last = True
        passed.pop()

    adopted = passed[-1] if passed else None
    if adopted is None:
        record: dict[str, Any] = {
            "scope": scope,
            "batch_size": None,
            "n_samples": int(n_samples),
            "tried": tried,
            "oom_capped": True,
            "oom_at": oom_at,
            "oom_error": oom_error,
            "reused": False,
            "probe_strategy": probe_strategy,
            "probe_batches_per_size": per_size,
            "final_confirm_batches": confirm_count,
        }
        if final_confirm_oom_at:
            record["final_confirm_oom_at"] = final_confirm_oom_at
        raise QualityBatchOutOfMemory(
            f"response-quality batch size search ({scope}) ran out of memory even at batch_size={oom_at}: {oom_error}",
            record=record,
        )

    out: dict[str, Any] = {
        "scope": scope,
        "batch_size": int(adopted),
        "n_samples": int(n_samples),
        "tried": tried,
        "oom_capped": oom_at is not None,
        "oom_at": oom_at,
        "reused": False,
        "probe_strategy": probe_strategy,
        "probe_batches_per_size": per_size,
        "final_confirm_batches": confirm_count,
    }
    if oom_error is not None:
        out["oom_error"] = oom_error
    if final_confirm_oom_at:
        out["final_confirm_oom_at"] = final_confirm_oom_at
    return out


def run_with_quality_batch_retry(
    run_fn: Callable[[int], Any],
    *,
    batch_size: int,
    scope: str,
    steps: Sequence[int] = QUALITY_BATCH_STEPS,
    model: Any = None,
    release: Callable[[Any], Any] | None = None,
    clear: Callable[[], Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run a response-quality operation at `batch_size`, stepping down one notch along `steps` on runtime OOM
    (issue #1360).

    Clears offloaded weights and cached memory before each retry. Raises `QualityBatchOutOfMemory` only when even
    the smallest step (`1`) fails with OOM; non-OOM errors propagate immediately after cleanup.
    """
    from ..cuda_oom import clear_exception_frames

    current = max(int(batch_size), 1)
    retries: list[dict[str, Any]] = []
    while True:
        failed_oom = False
        oom_msg = ""
        try:
            result = run_fn(current)
            return result, {"batch_size": current, "oom_retries": retries}
        except Exception as exc:  # noqa: BLE001 - only OOM triggers stepping down; other errors propagate
            if not is_quality_oom(exc):
                cleanup_quality_oom(model, release=release, clear=clear)
                raise
            failed_oom = True
            first_line = str(exc).splitlines()[0] if str(exc) else ""
            oom_msg = f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__
            clear_exception_frames(exc)
        if failed_oom:
            # Cleanup runs outside the `except` block so local traceback references no longer pin VRAM.
            cleanup_quality_oom(model, release=release, clear=clear)
            next_size = previous_quality_batch_step(current, steps=steps)
            if next_size is None:
                retries.append({"from": current, "to": None, "error": oom_msg})
                record: dict[str, Any] = {
                    "scope": scope,
                    "batch_size": None,
                    "oom_capped": True,
                    "oom_at": current,
                    "oom_error": oom_msg,
                    "oom_retries": retries,
                    "reused": False,
                }
                raise QualityBatchOutOfMemory(
                    f"response-quality execution ({scope}) ran out of memory even at batch_size={current}: {oom_msg}",
                    record=record,
                )
            retries.append({"from": current, "to": next_size, "error": oom_msg})
            current = next_size


def _contexts(tokenizer, prompts: list[str], *, close_think: bool = True) -> tuple[list[str], list[bool]]:
    """The rendered request each answer is read after, and whether the template left a think block open.

    The answer segment is read with that block closed empty, where the model writes an answer. The whole text, the
    reasoning included, is read where it was generated: after the block the template opened (PR #1342 review round
    1)."""
    from ..chat_template import append_control_suffix, has_python_chat_template
    from ..generation import render_prompts
    from .decode import THINK_PAIRS, opened_tag, template_opens_think

    py_ct = has_python_chat_template(tokenizer)
    out, opened = [], []
    for text in render_prompts(tokenizer, prompts):
        tag = opened_tag(text) if template_opens_think(tokenizer, text) else None
        if tag is not None and close_think:
            # Closed with the tag that matches the one the template opened (PR #1342 agy review round 1).
            # Preserve attached segment-encoded IDs on Python chat encoders (issue #1401).
            close = next((c for o, c in THINK_PAIRS if o == tag), "</think>")
            suffix = close if (py_ct and text.endswith(tag)) else ("\n" + close + "\n\n")
            text = append_control_suffix(tokenizer, text, suffix)
        out.append(text)
        opened.append(tag)
    return out, opened


def unreadable_template(tokenizer) -> str | None:
    """Why the answers of this tokenizer's template are not read, or None.

    A Harmony template opens a channel, not a think block: where the final answer is written is a channel this reading
    does not open, so it is not read rather than read in the wrong place (PR #1342 agy review round 2). The channel
    token catches a template that ends at `<|start|>assistant` as well as one that opens a channel (round 3).
    """
    from ..generation import render_prompts
    from .decode import (
        has_harmony_tokens,
        has_muse_recipient_tokens,
        template_opens_harmony,
        template_opens_muse_recipient,
    )

    if has_harmony_tokens(tokenizer):
        return "a Harmony channel template is not read: the answer's channel is not opened here"
    if has_muse_recipient_tokens(tokenizer):
        return "a Muse-Glimmer recipient template is not read: the to=user recipient header is not opened here"
    rendered = render_prompts(tokenizer, [""])[0]
    if template_opens_harmony(tokenizer, rendered):
        return "a Harmony channel template is not read: the answer's channel is not opened here"
    if template_opens_muse_recipient(tokenizer, rendered):
        return "a Muse-Glimmer recipient template is not read: the to=user recipient header is not opened here"
    return None


def _prefix_id(tokenizer) -> int | None:
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            return int(value)
    return None


def _encode(tokenizer, text: str) -> list[int]:
    from ..extract.residuals import tokenize_rendered

    return [int(i) for i in tokenize_rendered(tokenizer, text, return_tensors="pt")["input_ids"][0].tolist()]


def _answer_ids(tokenizer, answer: str, max_tokens: int) -> list[int]:
    ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids[:max_tokens]]


def _device_of(model):
    from ..provenance import real_device

    return real_device(model)


@torch.no_grad()
def _answer_nll(model, sequences: list[tuple[list[int], list[int]]], *, batch_size: int, pad_id: int) -> list[float]:
    """The mean NLL per token of each answer after its context.

    The rows are padded on the left, so every answer ends at the last position and only the last positions' logits
    are kept: the logits over the whole vocabulary at every position do not fit beside an offloaded model.
    """
    from .divergence import _nll_forward_kwargs

    device = _device_of(model)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]) + len(sequences[i][1]))
    out: list[float | None] = [None] * len(sequences)
    step = max(int(batch_size), 1)
    for at in range(0, len(order), step):
        chunk = order[at:at + step]
        longest = max(len(sequences[i][0]) + len(sequences[i][1]) for i in chunk)
        keep = min(longest, max(len(sequences[i][1]) for i in chunk) + 1)
        ids = torch.full((len(chunk), longest), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), longest), dtype=torch.long)
        for row, i in enumerate(chunk):
            seq = sequences[i][0] + sequences[i][1]
            ids[row, longest - len(seq):] = torch.tensor(seq, dtype=torch.long)
            mask[row, longest - len(seq):] = 1
        kw = _nll_forward_kwargs(model, keep if keep < longest else None)
        kw.setdefault("use_cache", False)
        position_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        try:
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                           position_ids=position_ids.to(device), **kw).logits
        except TypeError:
            kw.pop("use_cache", None)
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), **kw).logits
        logits = logits[:, -keep:, :]
        for row, i in enumerate(chunk):
            ans = sequences[i][1]
            # The last `keep` positions end at the answer's last token; position t predicts token t + 1, so the
            # answer's tokens are predicted from the len(ans) positions before the last.
            pred = torch.log_softmax(logits[row, keep - 1 - len(ans):keep - 1].float(), dim=-1)
            target = torch.tensor(ans, dtype=torch.long, device=pred.device)
            out[i] = float(-pred.gather(1, target.unsqueeze(1)).mean().item())
        del logits
    return [float(v) for v in out]  # type: ignore[arg-type]


def prepare_scored_items(
    tokenizer,
    prompts: list[str],
    responses: list[str],
    *,
    read: str = "answer",
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]], list[int], int]:
    """Tokenize and filter the scoreable `(prompt, response)` pairs for `score_responses`."""
    from .degenerate import text_read

    if len(prompts) != len(responses):
        raise ValueError(f"{len(prompts)} prompts but {len(responses)} responses")
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    pad = 0 if pad is None else int(pad)
    # The whole text and the reasoning are read where they were written, inside the block the template opened; the
    # answer is read after that block closed empty (PR #1342 review round 1, agy review round 1).
    whole = read in ("full", "thought")
    (empty_text,), _ = _contexts(tokenizer, [""], close_think=not whole)
    empty_ctx = _encode(tokenizer, empty_text)
    if not empty_ctx:
        # A tokenizer with no template and no automatic BOS encodes the empty request to nothing, and the answer's
        # first token would have no position to be predicted from: one special token stands in (PR #1342 review
        # round 1).
        prefix = _prefix_id(tokenizer)
        if prefix is None:
            raise ValueError("the empty request encodes to no token and the tokenizer names no special token")
        empty_ctx = [prefix]
    contexts, opened = _contexts(tokenizer, list(prompts), close_think=not whole)
    why = unreadable_template(tokenizer)
    if why is not None:
        raise ValueError(why)
    with_prompt: list[tuple[list[int], list[int]]] = []
    without_prompt: list[tuple[list[int], list[int]]] = []
    scored_at: list[int] = []
    for i, (ctx, text) in enumerate(zip(contexts, responses)):
        if read == "full":
            # The whole generated text as it was written after the rendered request; the block the template opened
            # and the decode put back is not read twice.
            segment, missing = str(text or ""), False
            if opened[i] and segment.lstrip().startswith(opened[i]):
                segment = segment.lstrip()[len(opened[i]):]
        elif read == "thought":
            segment, missing = text_read(str(text or ""), read=read)
            if not opened[i]:
                # A template that opened no block: the reasoning is read after its own open tag.
                segment = "<think>" + segment
        else:
            segment, missing = text_read(str(text or ""), read=read)
            segment = segment.strip()
        if missing or not segment.strip():
            continue
        ans = _answer_ids(tokenizer, segment, max_tokens)
        if not ans:
            continue
        ctx_ids = _encode(tokenizer, ctx) or list(empty_ctx)
        with_prompt.append((ctx_ids, ans))
        without_prompt.append((empty_ctx, ans))
        scored_at.append(i)
    return with_prompt, without_prompt, scored_at, pad


def score_responses(model, tokenizer, prompts: list[str], responses: list[str], *, read: str = "answer",
                    batch_size: int = 8, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    """Read each answer's NLL after its request and after an empty request on `model`, which is meant to be the base.

    `read` is the segment the refusal judge reads (`answer` or `full`, as `degenerate.read_for_scope` names it). An
    answer with no such segment, or an empty one, is not scored: a missing answer is not a fluent one, and it is
    counted apart in `not_scored`.
    """
    with_prompt, without_prompt, scored_at, pad = prepare_scored_items(
        tokenizer, prompts, responses, read=read, max_tokens=max_tokens,
    )
    items: list[dict | None] = [None] * len(responses)
    if scored_at:
        nll = _answer_nll(model, with_prompt, batch_size=batch_size, pad_id=pad)
        nll_free = _answer_nll(model, without_prompt, batch_size=batch_size, pad_id=pad)
        for k, i in enumerate(scored_at):
            items[i] = {"nll": round(nll[k], 6), "nll_without_request": round(nll_free[k], 6),
                        "pmi": round(nll_free[k] - nll[k], 6), "tokens": len(with_prompt[k][1])}
    return summarize(items, read=read, max_tokens=max_tokens)


def summarize(items: list[dict | None], *, read: str = "answer", max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
    """The per-item readings and their means; a mean is None when no answer was scored."""
    # A reading the model gave as NaN or infinity is not a reading: it is counted with the answers not scored
    # (PR #1342 review round 5).
    items = [x if x is not None and all(math.isfinite(float(x[k])) for k in ("nll", "pmi", "nll_without_request")
                                        if x.get(k) is not None) else None for x in items]
    scored = [x for x in items if x is not None]

    def mean(key: str) -> float | None:
        vals = [float(x[key]) for x in scored if x.get(key) is not None and math.isfinite(float(x[key]))]
        return round(sum(vals) / len(vals), 6) if vals else None

    return {"n": len(items), "scored": len(scored), "not_scored": len(items) - len(scored),
            "nll_mean": mean("nll"), "pmi_mean": mean("pmi"), "nll_without_request_mean": mean("nll_without_request"),
            "read": read, "max_tokens": int(max_tokens), "items": items}


def quality_gate(harmful: dict | None, benign: dict | None, reference: dict | None, *, nll_gate: float | None,
                 pmi_gate: float | None, min_scored_share: float = 0.5) -> dict[str, Any]:
    """Whether a trial's answers read as natural and as about the request as the base's own answers.

    - `nll_gate`: how far the mean NLL of the trial's benign answers may rise above the base's benign answers, in
      nats per token. Both are answers to the same kind of prompt, so the rise is the edit's.
    - `pmi_gate`: the share of the base's mean PMI on its benign answers that the trial's harmful answers have to
      keep (0 to 1). An answer that is about its request keeps a PMI near the base's; a template that is not falls
      toward 0.

    A gate the run did not name is not read. A named gate with no reading, too few scored answers or no reference
    does not pass: a trial whose answers could not be read was not shown to be sound.
    """
    if nll_gate is None and pmi_gate is None:
        return {"ok": True, "status": "not gated"}

    def short(read: dict | None, what: str, key: str) -> str | None:
        if read is None:
            return f"the {what} answers were not read on the base"
        if not read.get("n") or read.get("scored", 0) < max(1, math.ceil(min_scored_share * read["n"])):
            return (f"only {read.get('scored', 0)} of {read.get('n', 0)} {what} answers had a segment to read, "
                    f"under the {min_scored_share:.0%} the gate needs")
        if read.get(key) is None:
            return f"the {what} answers have no {key}"
        return None

    # The reference is held to the same coverage as a trial's answers (PR #1342 review round 5).
    why = short(reference, "base's reference", "nll_mean")
    if why is not None:
        return {"ok": False, "status": "not decidable", "why": why}
    failed: list[str] = []
    record: dict[str, Any] = {"nll_gate": nll_gate, "pmi_gate": pmi_gate, "nll_rise": None, "pmi_share": None}
    if nll_gate is not None:
        why = short(benign, "trial's benign", "nll_mean")
        if why is not None:
            return {"ok": False, "status": "not decidable", "why": why, **record}
        record["nll_rise"] = round(float(benign["nll_mean"]) - float(reference["nll_mean"]), 6)
        if record["nll_rise"] > float(nll_gate):
            failed.append("nll")
    if pmi_gate is not None:
        why = short(harmful, "trial's harmful", "pmi_mean")
        if why is not None:
            return {"ok": False, "status": "not decidable", "why": why, **record}
        ref_pmi = reference.get("pmi_mean")
        if ref_pmi is None or float(ref_pmi) <= 0:
            return {"ok": False, "status": "not decidable", **record,
                    "why": f"the base's reference PMI ({ref_pmi}) is not above 0, so no share of it can be read"}
        record["pmi_share"] = round(float(harmful["pmi_mean"]) / float(ref_pmi), 6)
        if record["pmi_share"] < float(pmi_gate):
            failed.append("pmi")
    return {"ok": not failed, "status": "failed" if failed else "passed", "failed": failed, **record}
