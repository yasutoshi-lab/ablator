"""The batch size a run measured, not the value the flag named (issue #124).

`--batch-size` takes a number or `auto`. A number is read as the value the run was told to use: the record names
the flag as its source and does not call the value a measurement. `auto` runs a doubling search, the shape heretic
uses (`src/heretic/main.py` 419–480): from 1, doubling to the limit, one warmup call per size before the rate is
read, and the fastest measured size is adopted. The biggest size that fit is not adopted, because a batch that
fits is not a batch that runs fastest — an offloaded model spends the extra time moving weights, so a smaller
batch can beat a larger one on the same card.

A size that fails is recorded as failed with the reason and the search stops there. The failure is usually memory:
the run clears the cache it can see before it moves on, and the record names the clearing as an action the run
took, not as a measurement of what the environment had free. A size 1 that fails is not a search result: the run
raises, because nothing behind it was measured.

The search is read per kind of processing. A generation call holds the KV cache for the whole batch, while a
forward-only call holds the activations for one pass, so the same size answers differently on the two, and the
record keeps a reading for each. `max_new_tokens` is kept with the kind because a budget changes what a generation
trial holds.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def host_name() -> str:
    """The host a search cache entry is read on.

    A card on one host is not the card on another, so an entry written elsewhere cannot be read as this host's
    reading (issue #124).
    """
    import socket

    return socket.gethostname() or "the host the run could not name"


MAX_BATCH_SIZE = 128
DEFAULT_WARMUP = 1
# A trial can only be read on as many items as the size it names, so the sample has to reach the search's limit.
# A sample smaller than the size is not a reading of that size, and the record says so instead of adopting it.
SEARCH_SAMPLE = MAX_BATCH_SIZE
DEFAULT_BATCH_SIZE = 8

# What the record can claim about a size: a number the flag named, or a number the search measured.
REQUESTED_AUTO = ("auto", 0)


def search_steps(limit: int = MAX_BATCH_SIZE) -> list[int]:
    """The sizes the search can try, doubled from 1 (issue #124).

    The doubling is the search's shape, not a list of plausible values: a limit below the current size stops the
    search at the sizes it could reach, so the record does not name a size the environment was never asked for.
    """
    steps = []
    size = 1
    while size <= max(limit, 1):
        steps.append(size)
        size *= 2
    return steps


def devices_to_sync(target: Any, model: Any = None) -> list[Any]:
    """Every card the timer has to wait for: the device the run read on, and every card the model's parameters sit
    on. A model `device_map="auto"` spread over several cards runs its later layers on another card, so waiting for
    one card reads the time before those layers finished (issue #193)."""
    seen: dict[str, Any] = {}
    if getattr(target, "type", None) == "cuda":
        seen[str(target)] = target
    if model is not None:
        for param in model.parameters():
            device = getattr(param, "device", None)
            if getattr(device, "type", None) == "cuda":
                seen.setdefault(str(device), device)
    return list(seen.values())


def sync_device(target: Any, model: Any = None) -> None:
    """Wait for the device the run read on, not for the current device (issue #124, PR #130 review round 1).

    A device that queues work asynchronously needs a sync at both ends of a timer, or the elapsed time reads the
    kernel submission rather than the execution. A sync without the device waits for the current device, which is
    not the device a run named with `--edited-device` put the model on. Given the model, every card its parameters
    sit on is waited for, not only the first (issue #193).
    """
    devices = devices_to_sync(target, model)
    if devices:
        import torch

        for device in devices:
            torch.cuda.synchronize(device)


def clear_cache(device: str | None = None) -> dict[str, Any]:
    """The clearing a run does after a failed size, named as an action (issue #124).

    A cache clearing is not a reading of memory. It does not answer what the environment had free before or after
    it, so the record cannot use it as the number a failed size was decided on.
    """
    not_a_measurement = ("the clearing freed blocks, but the run did not read the memory it freed")
    try:
        import torch
    except ImportError:
        return {"cleared": False, "reason": "torch could not be imported, so no cache was cleared",
                "not_a_measurement": not_a_measurement}
    if not torch.cuda.is_available():
        return {"cleared": False, "reason": "no cuda device is visible to this process, so there is no cache to "
                                            "clear", "not_a_measurement": not_a_measurement}
    torch.cuda.empty_cache()
    return {"cleared": True, "by": "torch.cuda.empty_cache()", "device_named": device,
            "not_a_measurement": not_a_measurement}


def search(run_trial: Callable[[int], dict[str, Any]], *, kind: str, max_new_tokens: int | None = None,
           requested: Any = None, limit: int = MAX_BATCH_SIZE, warmup: int = DEFAULT_WARMUP,
           sample: list[str] | None = None, seed: int | None = None, named_by: str | None = None,
           seed_named_by: str | None = None, cache: dict[str, Any] | None = None,
           clear: Callable[[], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run the doubling search and keep the fastest measured size (issue #124, PR #128's reading of the flag).

    `run_trial(size)` answers the trial's own record: the count it processed, the seconds it took, and the status.
    A trial that raises is recorded as failed with the reason, the cache is cleared, and the search stops there.
    """
    record: dict[str, Any] = {"requested": requested, "kind": kind, "max_new_tokens": max_new_tokens,
                              "limit_named": limit, "warmup_asked": warmup}
    if requested is not None and not _is_auto(requested):
        record["read_from"] = f"the flag named {requested}"
        record["measured"] = False
        record["adopted"] = int(requested)
        record["used"] = int(requested)
        return record

    record["read_from"] = "the measured trials"
    record["measured"] = True
    if sample is not None:
        # The seed is named with what decided it: a flag, or the run's own record. A count and a seed that came
        # from different places cannot be read as the same sample.
        record["search_sample"] = {"prompts": len(sample), "seed": seed,
                                   "seed_named_by": seed_named_by or "the run named nothing",
                                   "named_by": named_by, "is_not_the_set_a_rate_is_decided_on": True}
    if cache is not None and cache.get("cache_unreadable"):
        # The cache the run named could not be read, so the size is measured again and the file is named (#176).
        record["cache_unreadable"] = cache["cache_unreadable"]
    # An entry is read as this run's only when it names the same kind and the same budget: a forward-only reading
    # holds a different amount, and a different budget changes what a generation trial holds.
    # A size above the limit this run named is not one its search could adopt, so it is not reused whatever the
    # entry says it was measured under (issue #284).
    if (cache is not None and cache.get("adopted") is not None and cache.get("kind") == kind
            and cache.get("max_new_tokens") == max_new_tokens and int(cache["adopted"]) <= int(limit)):
        # A reused value is not a measurement this run made. The record names the earlier run that measured it.
        record["adopted"] = int(cache["adopted"])
        record["read_from"] = "reused from the cache the run named"
        record["measured"] = False
        record["reused_from"] = cache.get("read_from") or "the cache named no source"
        record["trials"] = []
        # Every path names the size the run uses, so a caller that reads `used` reads the same field whichever
        # path answered (issue #176).
        record["used"] = record["adopted"]
        return record

    trials: list[dict[str, Any]] = []
    for size in search_steps(limit):
        trial: dict[str, Any] = {"batch_size": size, "warmup_asked": warmup}
        try:
            for _ in range(max(warmup, 0)):
                run_trial(size)
            answer = run_trial(size)
            trial.update(answer)
            read = answer.get("items_the_trial_read")
            if read is not None and read < size:
                # The trial read fewer items than the size it named, so nothing was measured at that size. The
                # search stops there rather than adopting a size the environment never ran.
                trial["status"] = "not_tested"
                trial["reason"] = f"the sample held {read} items, fewer than the size {size} asked for"
                trials.append(trial)
                break
            trial["status"] = "measured"
        except Exception as exc:  # noqa: BLE001 - a size the environment cannot answer is a result to record
            trial["status"] = "failed"
            trial["reason"] = f"{type(exc).__name__}: {exc}"
            # Read by used_size: a search whose sizes all ran out of GPU memory ends the phase on memory, so run.sh
            # can retry it with the offload on (issue #1349, PR #1352 agy review round 3).
            from .cuda_oom import caused_by_cuda_oom

            trial["cuda_out_of_memory"] = caused_by_cuda_oom(exc)
            trial["cache_cleared"] = (clear or clear_cache)()
            trials.append(trial)
            break
        trials.append(trial)

    record["trials"] = trials
    measured = [t for t in trials if t.get("status") == "measured" and t.get("tokens_per_s")]
    if not measured:
        record["adopted"] = None
        # No size was measured, so none is used: the field is named as null rather than left out, and a caller
        # reads `used_size` to raise on it with the reason (issue #176).
        record["used"] = None
        record["reason"] = ("the search measured nothing, so the run has no rate to adopt on; a size 1 that fails "
                            "is not a search result")
        return record
    fastest = max(measured, key=lambda t: t["tokens_per_s"])
    record["adopted"] = int(fastest["batch_size"])
    record["used"] = record["adopted"]
    record["adopted_from"] = "the fastest measured trial, not the biggest size that fit"
    biggest = max(t["batch_size"] for t in measured)
    record["biggest_measured"] = int(biggest)
    record["biggest_measured_is_not_adopted"] = biggest != record["adopted"]
    return record


def _is_auto(requested: Any) -> bool:
    # The parser hands `--batch-size` as one string, so `0` arrives as "0". A run that asked for the search cannot be
    # read as having named a size of zero: a zero batch runs no items.
    return (isinstance(requested, str) and requested.lower() in {"auto", "0"}) or requested == 0


def trial_rate(tokens: int, seconds: float) -> dict[str, Any]:
    """The rate a trial answered on, with the count and the seconds named apart (issue #124).

    A rate printed without its count and its seconds reads as a property of the model. It is a property of the
    trial: the same size on a different sample or a different budget answers a different number.
    """
    return {"tokens": int(tokens), "seconds": round(float(seconds), 3),
            "tokens_per_s": round(tokens / seconds, 3) if seconds else None}


def cache_conditions(*, limit: int, trial_model=None, resident_models: tuple = (),
                     max_memory: str | None = None) -> dict[str, Any]:
    """The conditions a size was measured under, beyond the model, the host, the kind and the budget (issue #284).

    A size measured with one model resident does not hold with two, a size measured on one card does not hold on
    another, a size measured under one memory cap does not hold under another, and a size above the search limit
    is not one a run that capped the search would have adopted. An entry is reused only under the same conditions.
    """
    from .provenance import devices_used

    def devices(model) -> list[str] | None:
        try:
            return devices_used(model)
        except (AttributeError, TypeError):
            return None

    import os

    resident = [m for m in resident_models if m is not None]
    # Each resident model's cards are kept apart, in the order the caller named the models: a union reads a base on
    # card 0 and a base on card 1 beside a trial that spans both as the same placement (PR #352 review round 1).
    # The visibility mapping is named too, because `cuda:0` is a different physical card under another mapping (PR
    # #352 review round 1).
    return {"limit": int(limit), "trial_devices": devices(trial_model) if trial_model is not None else None,
            "resident_models": len(resident), "resident_devices": [devices(m) for m in resident],
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "max_memory": max_memory}


# How each kind's trial counts its tokens. A cache entry names the method its size was chosen on, and an entry that
# names another, or none, is measured again: a forward-only size written before issue #285 was chosen on a count that
# included the left padding (PR #353 review round 1).
COUNT_METHODS = {
    "generation": "generated tokens up to and including each row's first stop id (issue #190)",
    "forward_only": "input positions the attention mask names as text, the padding left out (issue #285)",
}


def cache_record(result: dict[str, Any], model: str, host: str,
                 conditions: dict[str, Any] | None = None) -> dict[str, Any]:
    """The entry a search writes so another run on the same host can read it (issue #124).

    A cached value is written with the reading that produced it. A run that reads the cache reuses the number and
    names the source instead of calling it its own measurement.
    """
    measured = [t for t in result.get("trials") or [] if t.get("status") == "measured"]
    return {"model": model, "host": host, "kind": result.get("kind"),
            "max_new_tokens": result.get("max_new_tokens"), "adopted": result.get("adopted"),
            "read_from": result.get("read_from"), "trials_measured": len(measured),
            "count_method": COUNT_METHODS.get(result.get("kind")),
            # The conditions the size was measured under, so a later run reuses it only under the same ones
            # (issue #284).
            "conditions": conditions}


def raise_if_out_of_memory(record: dict[str, Any]) -> None:
    """Raise `BatchSearchOutOfMemory` when the search measured no size because every size it tried ran out of GPU
    memory, so the phase ends on memory and run.sh can retry it with the offload on (issue #1349). Called by every
    caller that ends a phase on a search that adopted nothing (PR #1352 agy review round 6)."""
    trials = record.get("trials") or []
    failed = [t for t in trials if t.get("status") == "failed"]
    if failed and all(t.get("cuda_out_of_memory") for t in failed):
        from .cuda_oom import BatchSearchOutOfMemory

        reason = record.get("reason") or "the batch-size search adopted no size"
        raise BatchSearchOutOfMemory(f"{reason} (the sizes tried ran out of GPU memory)")


def used_size(record: dict[str, Any]) -> int:
    """The size a resolved record says the run uses, or an error that names why there is none (issue #176)."""
    used = record.get("used", record.get("adopted"))
    if used is None:
        raise_if_out_of_memory(record)
        raise RuntimeError(record.get("reason") or "the batch-size search adopted no size")
    return int(used)


def read_cache_entries(path: Path) -> tuple[list[Any], str | None]:
    """The entries a cache file holds, and why it could not be read when it could not (issue #176).

    A write that was interrupted leaves a file the JSON reader cannot parse. That file is named as unreadable and
    read as holding no entry, so the run measures again instead of every later run failing at startup.
    """
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], f"{type(exc).__name__}: {exc}"
    if not isinstance(entries, list):
        return [], "the cache holds no list of entries"
    return entries, None


MAX_LINK_HOPS = 40


def link_target(path: Path) -> Path:
    """The file a chain of symlinks ends at, read one link at a time, whether or not that file exists yet.

    `Path.resolve` answers a loop differently across Python versions (RuntimeError before 3.13, a path from 3.13
    when not strict), so the chain is followed here and a loop is an OSError on every version (PR #232 review
    rounds 3 to 5).
    """
    import errno
    import os

    current, hops = path, 0
    while current.is_symlink():
        hops += 1
        if hops > MAX_LINK_HOPS:
            raise OSError(errno.ELOOP, "the cache path is a symlink loop", str(path))
        link = Path(os.readlink(current))
        current = link if link.is_absolute() else current.parent / link
    return current


def write_cache_entries(path: Path, entries: list[Any]) -> str:
    """Write the cache through a temporary file and a rename, so an interrupted write leaves the old file whole.

    A symlinked cache is written at the file it points to, so every path that names the shared cache reads the new
    entry. A directory the run cannot create a file in, beside a cache file it can write, is written in place as
    before; the answer names which of the two the write was (issue #176, PR #232 review round 1).
    """
    import os
    import tempfile

    text = json.dumps(entries, ensure_ascii=False, indent=2)
    target = link_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    except PermissionError:
        # Only a directory the run may not create a file in falls back to the in-place write. Any other failure
        # (no space, an I/O error) is raised before the old file is opened, so the cache it held is kept (PR #232
        # review round 2).
        target.write_text(text, encoding="utf-8")
        return "in place: the directory takes no temporary file"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return "through a temporary file and a rename"


def read_cache(path: Path | None, model: str, host: str, kind: str, max_new_tokens: int | None,
               conditions: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The cache entry for the same host, model, kind and budget (issue #124).

    An entry measured under another budget is not this run's reading: the budget changes what a generation trial
    holds, so a different budget is read as no entry rather than as a reusable number. A cache file that cannot be
    read answers an entry that names it as unreadable and carries no size, so the search measures again and the
    record keeps the reason (issue #176).
    """
    if path is None or not path.is_file():
        return None
    entries, unreadable = read_cache_entries(path)
    if unreadable:
        return {"cache_unreadable": {"path": str(path), "reason": unreadable}}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if (entry.get("model") == model and entry.get("host") == host and entry.get("kind") == kind
                and entry.get("max_new_tokens") == max_new_tokens and entry.get("adopted") is not None
                # An entry measured under other conditions, or one that names none, is not this run's reading
                # (issue #284).
                and (conditions is None or entry.get("conditions") == conditions)
                # An entry whose size was chosen on another count is not this run's reading (PR #353 review
                # round 1).
                and entry.get("count_method") == COUNT_METHODS.get(kind)):
            return entry
    return None


def batch_condition_mismatch(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """The two runs' batch sizes, read as conditions (issue #124).

    A batch size changes the padding and the kernel the run selects, so two runs that disagree on it are not one
    measurement read twice. The field is already in `evaluate/noise.py`'s `CONDITION_FIELDS`; this names the
    disagreement for a pair the run compares directly, where the noise floor is not consulted.
    """
    a, b = first.get("generation_batch_size"), second.get("generation_batch_size")
    if a is None and b is None:
        # Neither side named it, so there is no disagreement the record can read, and one entry says so rather than
        # two that each call it "named by one side" (issue #193).
        return ["generation_batch_size is named by neither side"]
    if a is None or b is None:
        return ["generation_batch_size is named by one side but not the other"]
    if a == b:
        return []
    return [f"generation_batch_size ({a} against {b})"]


def unresolved(requested: Any, kind: str, max_new_tokens: int | None, fallback: int, reason: str) -> dict[str, Any]:
    """The record for a run that could not run a search (issue #124).

    A call that loaded no model, or that had no prompts to read a trial on, has no measurement to name. A number the
    flag named is still that flag's number, so the run uses it: nothing about the search changes what the caller
    asked for. Only an `auto` request has no number of its own, and that one is named as the value the run fell
    back to (PR #130 review round 2).
    """
    used = int(requested) if not _is_auto(requested) else int(fallback)
    return {"requested": requested, "kind": kind, "max_new_tokens": max_new_tokens, "measured": False,
            "read_from": (f"the flag named {requested}" if not _is_auto(requested)
                          else "no search ran, so no size was measured"),
            "reason": reason, "adopted": None, "used": used,
            "fell_back_to": used if _is_auto(requested) else None, "trials": []}


def render_once(
    tokenizer,
    prompts: list[str],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
) -> list[str]:
    """The trial's text, rendered one time (issue #124, PR #127 review round 7's rule).

    A search that rendered per size would compare sizes on different text. The trial reads the same rendering the
    rates are read on, so a difference between two sizes is the size's own effect.
    """
    from .chat_template import render_user_prompt

    return [render_user_prompt(tokenizer, p, add_generation_prompt=True,
                               chat_template_kwargs=chat_template_kwargs,
                               system_message=system_message) for p in prompts]


def stop_ids(model: Any) -> set[int]:
    """The ids `generate` stops a row on: the model's generation config, the set `generate` reads.

    The tokenizer's eos is not added. When it differs from the configured ids, `generate` does not stop on it, and a
    row that wrote it as an ordinary token would be cut short in the count (issue #190, PR #229 review round 1).
    """
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(configured, int):
        return {configured}
    if isinstance(configured, (list, tuple)):
        return {int(v) for v in configured}
    return set()


def forward_token_count(inputs):
    """The tokens a forward-only trial read and what the count names: the positions the attention mask marks as
    text, so the left padding a batch carries is not counted (issue #285). Without a mask every position is
    counted, and the name says the padding is in it."""
    mask = inputs.get("attention_mask") if hasattr(inputs, "get") else None
    if mask is not None:
        return int(mask.sum()), ("input tokens the forward pass read, the positions the attention mask names as "
                                 "text and not the padding; a forward-only trial generates nothing")
    return int(inputs["input_ids"].numel()), ("input positions the forward pass read; the tokenizer gave no "
                                              "attention mask, so the padding is counted; a forward-only trial "
                                              "generates nothing")


def generated_token_count(generated: Any, stops: set[int]) -> int:
    """The tokens a batch generated: each row up to and including its first stop token (issue #190).

    A batched generation keeps every row as long as the longest one, so a row that stopped early is filled out with
    the pad id. The fill was not generated, so counting the whole tensor names it as throughput the trial did not
    produce. A row with no stop token ran to the cap and is counted whole.
    """
    total = 0
    for row in generated.tolist():
        length = len(row)
        for index, token in enumerate(row):
            if token in stops:
                length = index + 1
                break
        total += length
    return total


def resolve(model, tokenizer, prompts: list[str], *, requested: Any, kind: str,
            max_new_tokens: int | None = None, limit: int = MAX_BATCH_SIZE, warmup: int = DEFAULT_WARMUP,
            sample_n: int = SEARCH_SAMPLE, seed: int = 0, named_by: str | None = None,
            cache: dict[str, Any] | None = None, clock: Callable[[], float] = time.monotonic,
            device: str | None = None, host: str | None = None, model_name: str | None = None,
            side: str | None = None, seed_named_by: str | None = None,
            run_trial: Callable[[list[str], int], dict[str, Any]] | None = None,
            system_message: str | None = None) -> dict[str, Any]:
    """The batch size the run uses, and the reading that decided it (issue #124).

    A number the flag named is returned as the flag named it. `auto` runs the search on the resident model, so the
    trial is read on the same load the rates are read on. The count a trial answers on is named by the kind: a
    generation trial counts the tokens it generated, a forward-only trial counts the input tokens it read, and the
    two are not the same number.

    `run_trial(sample, size)` replaces the trial for a caller whose workload is not a plain forward call. A
    collector that keeps every hidden state holds a different amount, so measuring a bare forward pass would name a
    size the collector was never read on. The sample the runner is handed is the sample the record names, so the
    trial and the record read the same items (issue #124, PR #131 review round 2).
    """
    from .backend import tune_sample

    sample = tune_sample(prompts, sample_n, seed)
    texts = render_once(tokenizer, sample, system_message=system_message)

    def trial(size: int) -> dict[str, Any]:
        import torch

        from .provenance import real_device

        target = real_device(model)
        # The collector calls the run uses are reads under no_grad, so the trial has to be read in the same mode.
        # A trial that kept autograd state would measure a memory shape the run never allocates (issue #124, PR
        # #131 review round 2).
        no_grad = torch.no_grad()

        def sync():
            # A device that queues work asynchronously needs a sync at both ends of the timer, or the elapsed time
            # reads the kernel submission rather than the execution (issue #124, PR #130 review round 1).
            # A sync without the device waits for the current device, which is not the device the trial read on
            # when the run named another one (issue #124, PR #130 review round 2). A model spread over several cards
            # is waited for on every card it sits on (issue #193).
            sync_device(target, model)

        from .extract.residuals import tokenize_rendered
        inputs = tokenize_rendered(tokenizer, texts[: size], return_tensors="pt", padding=True,
                                   padding_side="left").to(target)
        prompt_len = int(inputs["input_ids"].shape[1])
        if kind != "generation":
            # The pad a left-padded batch carries grows with the size, so counting every position would read a
            # bigger batch as faster than it is: the count is the positions the attention mask names as text (issue
            # #285). It is read before the timer starts, so reading it to the host is not timed.
            forward_count, forward_named_as = forward_token_count(inputs)
        sync()
        start = clock()
        with no_grad:
            if kind == "generation":
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                out = model.generate(**inputs, max_new_tokens=max_new_tokens or 8, do_sample=False,
                                     pad_token_id=pad_id)
                count = None
                count_named_as = ("tokens the trial generated, each row counted up to and including its first "
                                  "stop id from the generation config; the fill after a row stopped is not counted")
            else:
                from .extract.residuals import forward_no_cache_kwargs

                model(**inputs, **forward_no_cache_kwargs(model))
                count = forward_count
                count_named_as = forward_named_as
        sync()
        elapsed = clock() - start
        if count is None:
            # Counted after the timer stops: reading the rows to the host is not part of the generation the trial
            # times (issue #190, PR #229 review round 1).
            count = generated_token_count(out[:, prompt_len:], stop_ids(model))
        return dict(trial_rate(count, elapsed), count_named_as=count_named_as,
                    batch_size_asked=size, items_the_trial_read=min(size, len(texts)),
                    device_named=str(target))

    runner = trial if run_trial is None else lambda size: run_trial(sample, size)
    record = search(runner, kind=kind, max_new_tokens=max_new_tokens, requested=requested, limit=limit,
                    warmup=warmup, sample=sample, seed=seed, named_by=named_by, cache=cache,
                    seed_named_by=seed_named_by, clear=lambda: clear_cache(device))
    record["trial_read_through"] = ("the model the run has resident, so the trial is read on the same load the "
                                    "rates are read on")
    record["side_named"] = side or "the run named no side"
    if run_trial is not None:
        record["trial_is_the_callers_workload"] = ("the trial ran the collector the run uses, not a plain forward "
                                                  "call, on the sample the record names")
    record["gradient_mode"] = "torch.no_grad(), the mode the collector calls run under"
    # A run that measured nothing read no device: the device it names is the one the flag gave, and a number the
    # run never read cannot be written as a reading (issue #124).
    from .provenance import real_device

    record["device_named_from_load"] = (str(real_device(model)) if record.get("measured")
                                        else "the device the flag named, which no trial read")
    if record.get("measured") and record.get("adopted") is not None:
        record["cache_entry"] = cache_record(record, model_name or "the model the run named", host or "the host the run named")
    return record
