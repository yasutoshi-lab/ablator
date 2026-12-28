"""Base-model generation read from an OpenAI-compatible server instead of transformers (issue #957).

Every generation the run reads goes through `generation.generate_batches`. A model whose weights do not fit the card
is offloaded by `device_map="auto"`, and transformers then moves the offloaded layers onto the card for every token it
generates, so a run that generates a few hundred responses of 1024 tokens takes hours. The engines the eval path
already serves (vLLM, llama.cpp) batch the requests and keep the offloaded part where it is computed, so the
generations that read the base model alone are handed to one of them here. The readings that need the weights
themselves (hidden states, the KL) stay on transformers.

The request is the token ids the transformers path would have generated after, so the chat template, the BOS and
the think tag the template leaves open are the run's own, not the server's. Decoding is greedy, and every penalty
the server could carry by default is put at its neutral value on each request: an engine that reads the model's
`generation_config.json` (vLLM) would otherwise apply its repetition penalty to every response, which is the logits
processing the transformers path pins off (issue #844).

The response is read back as the ids the server generated when it hands them back, so the text is decoded by the
same function the transformers path decodes with. A server that hands back text only is read by tokenizing that text
again, and the record says so: re-tokenized text is not the ids the model produced, so a reading taken on the
generation's positions is refused on it.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

# The values put on every request. `temperature` 0 is greedy decoding on vLLM, llama.cpp and Strata. The penalties are
# named twice where the engines name them apart (`repetition_penalty` on vLLM, `repeat_penalty` on llama.cpp), so a
# default either engine carries is put back to neutral. `top_k` is not sent: it changes nothing under greedy decoding,
# and the engines disagree on which value switches it off.
GREEDY_REQUEST: dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "min_p": 0.0,
    "n": 1,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
    "repeat_penalty": 1.0,
    # vLLM leaves special tokens out of the text by default; the think tags have to survive for the answer segment.
    "skip_special_tokens": False,
    # Ask for the generated ids: vLLM reads `return_token_ids`, llama.cpp reads `return_tokens`.
    "return_token_ids": True,
    "return_tokens": True,
}

API_KEY_ENV = "ABULATOR_GENERATION_SERVER_KEY"

# How long the port has to keep refusing before the server is read as stopped (issue #963). One refused probe is a
# moment: a unit that restarts on failure is refused for a fraction of a second and then loads its weights again, and a
# server can close its socket before it frees the card.
RELEASE_SETTLE_SECONDS = 5.0


def card_memory_free() -> dict[str, int] | None:
    """The free bytes on each NVIDIA card as nvidia-smi reads them, or None when it cannot be read (issue #963).

    nvidia-smi is asked rather than torch: `torch.cuda.mem_get_info` creates a CUDA context on each card it reads,
    which would hold memory on the cards the server still uses before the release command runs (PR review round 1).
    The cards are named by nvidia-smi's own index, not by this process's visible devices.
    """
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    free: dict[str, int] = {}
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            free[f"gpu{parts[0]} (nvidia-smi)"] = int(parts[1]) * 1024 * 1024
    return free or None


def server_host(root: str) -> str:
    """Whether the server's host is this machine (issue #963): `this host` when one address the name resolves to is
    one this machine can bind, `another host` when none is, and `not established` when the name does not resolve
    (PR review round 1: a LAN address or an alias of this machine is this host)."""
    import socket

    parts = urlsplit(root)
    try:
        infos = socket.getaddrinfo(parts.hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        return "not established"
    for family, _, _, _, address in infos:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.bind((address[0], 0, *address[2:]))
            return "this host"
        except OSError:
            continue
    return "another host"


# Where the ids of a reply came from when the server handed back text only.
RETOKENIZED = "the returned text, tokenized again"


def endpoint_root(url: str) -> str:
    """The server's root, with the query, fragment and credentials left out, so the record names no secret, and a
    trailing `/v1` left out, so a URL given with it or without it reads the same server.

    The path before `/v1` is kept: a server behind a proxy that routes on the path (`/llm/qwen/v1`) is asked under
    that path, not at the proxy's own root, where another server or none answers (issue #982).
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"--generation-server names {url!r}, which is not an http(s) URL with a host (issue #957)")
    # The host and port as written (an IPv6 host keeps its brackets), without any `user:password@` in front.
    netloc = parts.netloc.rsplit("@", 1)[-1]
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-len("/v1")].rstrip("/")
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def _default_post(url: str, body: dict, timeout: float, headers: dict) -> dict:
    import urllib.request

    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **headers}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _default_get(url: str, timeout: float, headers: dict) -> Any:
    import urllib.request

    request = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


@dataclass
class Completion:
    """One generation the server returned: its ids, where the ids came from, and why it stopped."""

    ids: list[int]
    ids_from: str
    finish_reason: str | None
    # The text the server handed back, kept as it came when the ids are that text tokenized again (issue #984).
    text: str | None = None


def read_choice(choice: dict, tokenizer) -> Completion:
    """The ids of one returned choice: the ids the server handed back, or its text tokenized again.

    vLLM puts the ids on `token_ids`; llama.cpp puts them on `tokens`. A list of anything other than integers is not
    read as ids.
    """
    def ids_of(key: str):
        ids = choice.get(key)
        if isinstance(ids, list) and all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
            return [int(t) for t in ids]
        return None

    found = {key: ids_of(key) for key in ("token_ids", "tokens")}
    # A field that holds ids is read before one that holds an empty list, so a server that fills one field and leaves
    # the other empty is read on the ids it gave (PR #958 review round 2).
    for key, ids in found.items():
        if ids:
            return Completion(ids, f"the server's `{key}`", choice.get("finish_reason"))
    # An empty list is the ids of a generation that stopped at once, not a missing field (PR #958 review round 1),
    # unless the reply carries text: an empty list beside text is a field the server left unfilled.
    for key, ids in found.items():
        if ids is not None and not choice.get("text"):
            return Completion([], f"the server's `{key}`", choice.get("finish_reason"))
    text = choice.get("text")
    if not isinstance(text, str):
        raise ValueError(f"The server returned a choice with no ids and no text: {sorted(choice)} (issue #957)")
    ids = tokenizer(text, add_special_tokens=False)["input_ids"] if text else []
    return Completion([int(t) for t in ids], RETOKENIZED, choice.get("finish_reason"), text)


def served_weights_match(server: dict, model: str, revision: str | None = None) -> tuple[bool, str]:
    """Whether the server names the weights the run's `--model` names, and what it was read on (issue #967).

    What the server reports for the weights it loaded is read first: the `root` vLLM puts beside the listed id (the
    path or Hub id `vllm serve` was given) and the `model_path` llama.cpp reports on `/props`. When it reports one, the
    decision is read on it alone, so a listed id that matches as an alias does not stand against a path naming other
    weights (PR review round 1). Only without such a path is the id the server lists read; an id the call named and
    the server did not list confirms nothing.

    A path matches when it is the run's `--model` directory, or the Hub cache's snapshot of the run's id at the commit
    the run reads (`revision`). A Hub id with no snapshot path names no commit, so it matches only a run that reads no
    pinned commit. A GGUF file is never the run's weights: it is another format, and most often quantized.
    """
    from pathlib import Path

    listed = server.get("listed_model") or {}
    reported = server.get("reported") if isinstance(server.get("reported"), dict) else {}
    paths = [str(block.get("model_path")) for block in reported.values()
             if isinstance(block, dict) and block.get("model_path")]
    gguf = next((p for p in paths if p.lower().endswith(".gguf")), None)
    if gguf:
        return False, (f"the server reports a GGUF file ({gguf}), which is not the run's {model!r}: another format, "
                       "and most often quantized")
    weights = [str(n) for n in (listed.get("root"), *paths) if n]
    names = weights or ([str(listed["id"])] if listed.get("id") else [])
    named_by = "the weights path the server reports" if weights else "the id the server lists"
    if not names:
        return False, f"the server names nothing for what it loaded, so it does not name the run's {model!r}"
    model_path = Path(model).expanduser()
    cache_name = "models--" + model.strip("/").replace("/", "--")

    # A path is read on this machine's filesystem, so it names the server's weights only when the server runs here:
    # on another host or in a container the same path can hold other weights (PR review round 3). A Hub snapshot names
    # its commit in the path, so it is read wherever the server runs.
    endpoint = server.get("endpoint")
    local_server = bool(endpoint) and server_host(str(endpoint)) == "this host"

    def one(name: str) -> tuple[bool, str]:
        candidate = Path(name).expanduser()
        # A relative path is the server's working directory's, which this call does not know (PR review round 5).
        if model_path.exists() and candidate.is_absolute() and candidate.exists() \
                and candidate.resolve() == model_path.resolve():
            if local_server:
                # A container that publishes its port here and holds its own filesystem is not told apart from a
                # process on this host; the record says the path was read on this host's filesystem (PR review
                # round 4).
                return True, (f"{name!r} is the directory the run's --model names, read on this host's filesystem "
                              "(a container with its own filesystem behind a local port is not told apart)")
            return False, (f"{name!r} is the run's --model as a path, but the server does not run on this host, so "
                           "the path may hold other weights there")
        parts = candidate.parts
        if cache_name in parts:
            # The snapshot directory itself, not a directory under it, which can hold another model (PR review
            # round 3), and directly under the model's cache directory (round 4).
            commit = (parts[-1] if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3] == cache_name
                      else None)
            if commit and revision and commit == revision:
                return True, f"{name!r} is the Hub cache's snapshot of the run's --model at the commit it reads"
            if commit and revision:
                return False, f"{name!r} is the snapshot {commit}, not the commit the run reads ({revision})"
            return False, (f"{name!r} is a snapshot of the run's --model, but the commit "
                           f"{'it holds' if not commit else 'the run reads'} is not named, so the two cannot be "
                           "compared (PR review round 2)")
        if name.rstrip("/") == model.rstrip("/") and model_path.exists() and local_server and candidate.is_absolute():
            return True, f"{name!r} is the run's --model"
        if name.rstrip("/") == model.rstrip("/"):
            return False, (f"{name!r} is the run's Hub id, but names no commit, so whether it serves the commit the "
                           f"run reads ({revision or 'not resolved'}) cannot be established")
        return False, f"{name!r} does not name the run's {model!r}"

    # Every name the server reports has to agree: a root that matches does not stand against a model_path naming
    # other weights (PR review round 2).
    readings = [one(name) for name in names]
    failed = next((why for ok, why in readings if not ok), None)
    if failed:
        return False, f"{named_by}: {failed}"
    return True, f"{named_by}: " + "; ".join(why for _, why in readings)


@dataclass
class ServedGeneration:
    """The generation server one run reads its base-model generations on, and what it read there.

    It stands in for the model in `generation.generate_batches`: that function hands a chunk of rendered prompts here
    instead of to `model.generate`. It has no parameters, so `provenance.real_device` reads it as the CPU, the device
    the prompt ids are built on before they are sent.
    """

    # `generation.generate_batches` reads this flag to hand the chunk to `complete` instead of `model.generate`.
    served_generation = True

    url: str
    model: str | None = None
    concurrency: int = 8
    timeout: float = 3600.0
    # Explicit prefix caching control for llama-server (`cache_prompt` request field, issue #1113).
    # None defers to llama-server's own default (or /props default_generation_settings.params.cache_prompt) so a server
    # started with `--no-cache-prompt` is never overridden; always omitted for vLLM / strict OpenAI endpoints.
    cache_prompt: bool | None = None
    post: Callable[[str, dict, float, dict], dict] = _default_post
    get: Callable[[str, float, dict], Any] = _default_get
    # What the run read, for the record.
    requests: int = 0
    ids_from: dict[str, int] = field(default_factory=dict)
    finish_reasons: dict[str, int] = field(default_factory=dict)
    max_new_tokens_read: set[int] = field(default_factory=set)
    # How the prompts sent were rendered: with the chat template or raw (issue #985).
    prompts_rendered_with: set[str] = field(default_factory=set)
    server: dict[str, Any] = field(default_factory=dict)
    # The comparison with transformers the call asked for (`--generation-server-check`), or None when it asked none.
    check: dict[str, Any] | None = None
    # How the server was released before the weights were loaded (`--generation-server-release`), or None.
    release_record: dict[str, Any] | None = None
    # What the release command did, set as soon as it has run, so a run that fails after it can still name it (issue
    # #1000).
    release_attempt: dict[str, Any] | None = None
    # The release command the call named, held until it runs: a run that stops before it is recorded as stopped
    # before the release, not as one that loaded the weights with the server running (issue #979).
    release_named: str | None = None
    # The number of prompts `--generation-server-check` named, while the check waits for the weights to load: a run
    # that stops first is recorded as not having run the check it named (issue #979, review round 1).
    check_named: int | None = None
    # Optional per-request fields merged into completion payloads (e.g. Strata `cvec` / scale controls, issue #1195).
    extra_request_fields: dict[str, Any] = field(default_factory=dict)
    # Issue #1403 determinism / APC hit / QSA visible-length auditing state across served extract/edit/eval requests.
    expect_zero_apc_hits: bool = False
    require_prompt_tokens_details: bool = False
    apc_cached_tokens_total: int = 0
    apc_hit_requests: int = 0
    prompt_tokens_details_seen: int = 0
    prompt_lengths_seen: list[int] = field(default_factory=list)
    visible_lengths_seen: list[int] = field(default_factory=list)
    prompt_length_count: int = 0
    min_prompt_length_seen: int | None = None
    max_prompt_length_seen: int | None = None
    visible_length_count: int = 0
    max_visible_length_seen: int | None = None
    visible_lengths_over_qsa_count: int = 0
    visible_lengths_over_qsa_sample: list[int] = field(default_factory=list)
    model_config: dict[str, Any] | None = None
    audit_stage: str = "eval"
    _audit_model_name: str | None = None
    _audit_server_args: Any = None
    _audit_server_args_known: bool = False
    _audit_require_audit: bool = False
    _audit_require_ptd: bool | None = None
    _audit_min_max_logprobs: int | None = None
    _audit_strict_qsa: bool = False
    _audit_reason: str | None = None

    def __post_init__(self):
        self.root = endpoint_root(self.url)
        if int(self.concurrency) < 1:
            raise ValueError(f"--generation-server-concurrency must be at least 1, got {self.concurrency} (issue #957)")
        if self.cache_prompt is not None and not isinstance(self.cache_prompt, bool):
            raise TypeError(f"cache_prompt must be a bool or None, got {self.cache_prompt!r} (issue #1113)")

    def is_llama_server(self) -> bool:
        """Whether the described server is llama.cpp's llama-server (answered `/props`, issue #1113)."""
        reported = self.server.get("reported")
        return isinstance(reported, dict) and "/props" in reported

    def is_vllm_server(self) -> bool:
        """Whether the described server appears to be vLLM (answered `/version` and not llama.cpp `/props`)."""
        reported = self.server.get("reported")
        return isinstance(reported, dict) and "/version" in reported and "/props" not in reported

    def _record_observed_lengths(self, prompt_len: int, visible_len: int) -> None:
        """Record prompt and total visible lengths (prompt + generated) with bounded sample storage (issue #1403)."""
        from .vllm_determinism import QSA_NONDETERMINISTIC_VISIBLE_LENGTH

        p_len = max(0, int(prompt_len))
        v_len = max(p_len, int(visible_len))
        self.prompt_length_count += 1
        self.min_prompt_length_seen = p_len if self.min_prompt_length_seen is None else min(self.min_prompt_length_seen, p_len)
        self.max_prompt_length_seen = p_len if self.max_prompt_length_seen is None else max(self.max_prompt_length_seen, p_len)
        if len(self.prompt_lengths_seen) < 512:
            self.prompt_lengths_seen.append(p_len)

        self.visible_length_count += 1
        self.max_visible_length_seen = v_len if self.max_visible_length_seen is None else max(self.max_visible_length_seen, v_len)
        if len(self.visible_lengths_seen) < 512:
            self.visible_lengths_seen.append(v_len)
        if v_len >= QSA_NONDETERMINISTIC_VISIBLE_LENGTH:
            self.visible_lengths_over_qsa_count += 1
            if len(self.visible_lengths_over_qsa_sample) < 16:
                self.visible_lengths_over_qsa_sample.append(v_len)

    def _effective_cache_prompt(self) -> bool | None:
        """The `cache_prompt` value to attach to llama-server requests, or None when omitted.

        vLLM controls prefix caching at server launch (`--enable-prefix-caching` / `--no-enable-prefix-caching`) and
        strict OpenAI-compatible endpoints reject unknown fields, so `cache_prompt` is only sent to llama-server.
        When `self.cache_prompt` is None, honors `/props` default `cache_prompt` if reported, and otherwise omits
        the field so a llama-server launched with `--no-cache-prompt` is not overridden back to True.
        """
        if not self.is_llama_server():
            return None
        if self.cache_prompt is not None:
            return self.cache_prompt
        props = self.server["reported"].get("/props")
        if isinstance(props, dict):
            gen = props.get("default_generation_settings")
            params = gen.get("params") if isinstance(gen, dict) else None
            if isinstance(params, dict) and isinstance(params.get("cache_prompt"), bool):
                return params["cache_prompt"]
        return None

    def request_body(self, base: dict[str, Any]) -> dict[str, Any]:
        """Build a completion or chat-completion payload, attaching `cache_prompt` only for llama-server (issue #1113)
        and any active `extra_request_fields` (e.g. Strata `cvec`, issue #1195)."""
        body = dict(base)
        effective = self._effective_cache_prompt()
        if effective is not None:
            body["cache_prompt"] = effective
        if self.extra_request_fields:
            body.update(self.extra_request_fields)
        return body

    def first_token_top_logprobs(
        self,
        prompt_ids: list[list[int]],
        *,
        top_logprobs: int | None = None,
        audit_mode: bool = False,
        expect_zero_apc_hits: bool | None = None,
        require_prompt_tokens_details: bool | None = None,
    ) -> list[dict[str, float]]:
        """Query 1-token prefill top-K logprobs via standard ``/v1/completions`` (``max_tokens=1, logprobs=K``).

        Defaults to ``top_logprobs=64`` for compatibility with ordinary servers capped below 200, and selects
        ``top_logprobs=200`` automatically when ``audit_mode=True`` or ``expect_zero_apc_hits=True`` (avoiding
        vLLM's empty ``logprob_token_ids`` bug). Validates finite numeric logprobs and optional
        ``prompt_tokens_details`` APC hit=0 enforcement (issues #1195, #1403).
        """
        import math

        from . import serve as serve_mod
        from .vllm_determinism import AUDIT_DEFAULT_TOP_LOGPROBS

        if self.model is None or not self.server:
            self.describe()
        headers = self._headers()
        eff_zero_apc = self.expect_zero_apc_hits if expect_zero_apc_hits is None else bool(expect_zero_apc_hits)
        eff_req_ptd = (
            self.require_prompt_tokens_details
            if require_prompt_tokens_details is None
            else bool(require_prompt_tokens_details)
        )
        eff_top_lp = (
            (AUDIT_DEFAULT_TOP_LOGPROBS if (audit_mode or eff_zero_apc) else 64)
            if top_logprobs is None
            else max(1, int(top_logprobs))
        )
        body_common = self.request_body({
            "model": self.model,
            "max_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "n": 1,
            "logprobs": eff_top_lp,
        })
        # Never transmit an empty `logprob_token_ids` array (vLLM bug returns empty/broken logprobs; issue #1403).
        if "logprob_token_ids" in body_common and not body_common["logprob_token_ids"]:
            body_common.pop("logprob_token_ids", None)

        def one(ids: list[int]) -> tuple[dict[str, float], int, int | None, bool]:
            reply = self.post(self.root + "/v1/completions", {**body_common, "prompt": list(ids)},
                              self.timeout, headers)
            choices = reply.get("choices") if isinstance(reply, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError(f"Server on {self.root} returned invalid choice for logprobs request: {reply!r:.200}")
            lp_block = choices[0].get("logprobs")
            if not isinstance(lp_block, dict):
                raise ValueError(f"Server on {self.root} returned no logprobs field for 1-token prefill (issue #1195)")
            if serve_mod._contains_nonfinite(lp_block):
                raise ValueError(
                    f"Server on {self.root} returned non-finite (NaN/Inf) logprobs for 1-token prefill (issue #1403)"
                )
            top_list = lp_block.get("top_logprobs")
            parsed: dict[str, float] | None = None
            if isinstance(top_list, list) and top_list and isinstance(top_list[0], dict):
                parsed = {}
                for k, v in top_list[0].items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        raise ValueError(
                            f"Server on {self.root} returned non-finite top_logprob {v!r} for token {k!r} (issue #1403)"
                        )
                    parsed[str(k)] = float(v)
            else:
                # Fallback for servers returning token_logprobs/tokens lists without top_logprobs dict.
                toks = lp_block.get("tokens")
                vals = lp_block.get("token_logprobs")
                if isinstance(toks, list) and isinstance(vals, list) and toks and vals:
                    v0 = vals[0]
                    if isinstance(v0, bool) or not isinstance(v0, (int, float)) or not math.isfinite(float(v0)):
                        raise ValueError(
                            f"Server on {self.root} returned non-finite token_logprob {v0!r} (issue #1403)"
                        )
                    parsed = {str(toks[0]): float(v0)}
            if not parsed:
                raise ValueError(
                    f"Server on {self.root} returned empty top_logprobs in {lp_block!r:.200} (issues #1195, #1403)"
                )
            cached, prompt_toks, ptd = serve_mod._extract_prompt_tokens_details(reply)
            if eff_zero_apc:
                if eff_req_ptd and cached is None:
                    raise ValueError(
                        f"Server on {self.root} omitted integer usage.prompt_tokens_details.cached_tokens during "
                        "deterministic audit; enable --enable-prompt-tokens-details (issue #1403)"
                    )
                if cached is not None and cached > 0:
                    raise ValueError(
                        f"Server on {self.root} reported APC cache hit (cached_tokens={cached}) during "
                        "deterministic audit; disable prefix caching with --no-enable-prefix-caching (issue #1403)"
                    )
            obs_len = prompt_toks if prompt_toks is not None else len(ids)
            return parsed, obs_len, cached, (cached is not None)

        max_workers = max(1, int(self.concurrency))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(one, prompt_ids))

        out: list[dict[str, float]] = []
        for parsed, obs_len, cached, saw_ptd in results:
            out.append(parsed)
            # Step-0 prefill only evaluates the prompt tokens (no multi-token decode growth).
            self._record_observed_lengths(obs_len, obs_len)
            if saw_ptd:
                self.prompt_tokens_details_seen += 1
            if cached is not None and cached > 0:
                self.apc_cached_tokens_total += int(cached)
                self.apc_hit_requests += 1
        return out

    def startup_self_test(
        self,
        *,
        prompt: str | None = None,
        warmup_requests: int = 2,
        max_tokens: int = 4,
        top_logprobs: int = 200,
        deterministic_audit: bool = True,
        expect_zero_apc_hits: bool | None = None,
        require_prompt_tokens_details: bool | None = None,
        check_apc_logit_parity: bool = False,
        apc_parity_repeats: int = 4,
        apc_parity_prompt: str | None = None,
        fail_on_apc_parity_mismatch: bool = True,
        require_apc_hit_in_parity: bool = False,
        check_repeatability: bool | None = None,
        repeatability_runs: int = 2,
        logit_atol: float = 1e-5,
        chunk_size: int | None = None,
        chunked_prefill_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Run the 4-point vLLM startup determinism & health self-test on this live server and attach the result to
        ``self.server['startup_self_test']`` for manifest recording (issue #1403)."""
        from . import serve as serve_mod

        if self.model is None or not self.server:
            self.describe()
        headers = self._headers()

        def _post_json(url: str, body: dict[str, Any]) -> dict[str, Any]:
            merged = self.request_body(body)
            if "logprob_token_ids" in merged and not merged["logprob_token_ids"]:
                merged.pop("logprob_token_ids", None)
            return self.post(url, merged, float(self.timeout), headers)

        eff_prompt = serve_mod.DEFAULT_STARTUP_SELF_TEST_PROMPT if prompt is None else prompt
        result = serve_mod.run_vllm_startup_self_test_with_post(
            _post_json,
            endpoint=self.root,
            model_id=str(self.model),
            prompt=eff_prompt,
            warmup_requests=warmup_requests,
            max_tokens=max_tokens,
            top_logprobs=top_logprobs,
            deterministic_audit=deterministic_audit,
            expect_zero_apc_hits=expect_zero_apc_hits,
            require_prompt_tokens_details=require_prompt_tokens_details,
            check_apc_logit_parity=check_apc_logit_parity,
            apc_parity_repeats=apc_parity_repeats,
            apc_parity_prompt=apc_parity_prompt,
            fail_on_apc_parity_mismatch=fail_on_apc_parity_mismatch,
            require_apc_hit_in_parity=require_apc_hit_in_parity,
            check_repeatability=check_repeatability,
            repeatability_runs=repeatability_runs,
            logit_atol=logit_atol,
            chunk_size=chunk_size,
            chunked_prefill_enabled=chunked_prefill_enabled,
        )
        self.server["startup_self_test"] = result
        return result

    def audit_determinism(
        self,
        server_args: list[str] | tuple[str, ...] | str | dict[str, Any] | None,
        *,
        stage: str = "eval",
        model_config: dict[str, Any] | None = None,
        model_name: str | None = None,
        prompt_lengths: list[int] | tuple[int, ...] | int | None = None,
        visible_lengths: list[int] | tuple[int, ...] | int | None = None,
        require_audit: bool = False,
        require_prompt_tokens_details: bool | None = None,
        min_max_logprobs: int | None = None,
        strict_qsa_length: bool = False,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Audit vLLM server flags across ``extract``/``edit``/``eval`` against the #1403 determinism preset,
        QSA visible length >= 2,052 guard (counting prompt + generated tokens), hybrid APC page granularity,
        and chunked-prefill tail alignment.

        Stores the full JSON-serializable audit record on ``self.server['vllm_determinism_audit']`` (persisted into
        the run manifest via ``self.record()``) and raises ``ValueError`` if ``require_audit=True`` fails or
        ``strict_qsa_length=True`` blocks a QSA visible length >= 2,052.
        """
        from . import vllm_determinism as vdet

        if model_config is not None:
            self.model_config = dict(model_config)
        self.audit_stage = str(stage or "eval")
        self._audit_model_name = model_name or self._audit_model_name
        self._audit_server_args = server_args
        self._audit_server_args_known = server_args is not None
        self._audit_require_audit = bool(require_audit)
        self._audit_require_ptd = require_prompt_tokens_details
        self._audit_min_max_logprobs = min_max_logprobs
        self._audit_strict_qsa = bool(strict_qsa_length)
        self._audit_reason = reason

        args_known = server_args is not None
        det = (
            dict(server_args)
            if isinstance(server_args, dict)
            else (vdet.inspect_vllm_cli_args(server_args) if args_known else None)
        )
        if det is not None:
            preset: dict[str, Any] = vdet.check_vllm_audit_preset(
                det,
                stage=stage,
                require_audit=require_audit,
                require_prompt_tokens_details=require_prompt_tokens_details,
                min_max_logprobs=min_max_logprobs,
                reason=reason,
            )
        else:
            # Unknown server launch flags (no server record supplied): do not fabricate vLLM defaults as actual
            # server settings when non-strict; still refuse if strict audit was explicitly requested (PR #1434 Minor 2).
            preset = {
                "stage": str(stage or "eval").strip().lower(),
                "require_audit": bool(require_audit),
                "server_args_known": False,
                "compliant": None,
                "allowed": not bool(require_audit),
                "overridden": False,
                "reason": (reason or "").strip() or None,
                "checks": {},
                "violations": (
                    ["vLLM server launch flags are unknown (supply --*-server-record to audit server flags)"]
                    if require_audit
                    else []
                ),
                "read_as": "vLLM server launch flags were not provided (no server record); flag preset unverified (issue #1403)",
            }
            if require_audit:
                preset["error"] = preset["violations"][0]

        obs_prompt_lengths: list[int] | tuple[int, ...] | int | None = (
            prompt_lengths
            if prompt_lengths is not None
            else (list(self.prompt_lengths_seen) if self.prompt_lengths_seen else None)
        )
        if visible_lengths is not None:
            obs_visible_lengths: list[int] | tuple[int, ...] | int | None = visible_lengths
        elif prompt_lengths is not None:
            obs_visible_lengths = prompt_lengths
        elif self.visible_lengths_seen:
            obs_visible_lengths = list(self.visible_lengths_seen)
        else:
            obs_visible_lengths = None

        ctx_limit = self.context_length()
        eff_model_name = model_name or self._audit_model_name or self.model
        qsa_guard = vdet.check_qsa_visible_length_guard(
            obs_visible_lengths,
            max_model_len=ctx_limit,
            config=self.model_config,
            model_name=eff_model_name,
            strict=strict_qsa_length,
        )
        # Preserve exact over-threshold totals even if >512 prompts ran (PR #1434 Minor 9).
        if visible_lengths is None and prompt_lengths is None and self.visible_length_count > len(self.visible_lengths_seen):
            qsa_guard["lengths_checked"] = int(self.visible_length_count)
            qsa_guard["max_visible_length"] = self.max_visible_length_seen
            qsa_guard["violating_count"] = int(self.visible_lengths_over_qsa_count)
            qsa_guard["violating_lengths_sample"] = list(self.visible_lengths_over_qsa_sample)
            if qsa_guard["applies"] and self.visible_lengths_over_qsa_count > 0:
                qsa_guard["nondeterministic_risk"] = True
                if strict_qsa_length:
                    qsa_guard["blocked"] = True
                    qsa_guard["error"] = qsa_guard.get("warning") or (
                        f"QSA observed visible length >= {qsa_guard['threshold']} tokens (max={self.max_visible_length_seen})"
                    )

        apc_eff = bool(det["prefix_caching"]["effective"]) if det is not None else (not self.expect_zero_apc_hits)
        hybrid_apc = vdet.diagnose_hybrid_apc_granularity(
            config=self.model_config,
            apc_enabled=apc_eff,
            prompt_lengths=obs_prompt_lengths,
            max_model_len=ctx_limit,
            page_size=(det.get("mamba_block_size") if det is not None else None),
            prefix_match_unit=(det.get("prefix_match_unit") if det is not None else None),
        )
        chunk_align = vdet.record_chunked_prefill_alignment(
            obs_prompt_lengths,
            chunk_size=((det.get("chunked_prefill") or {}).get("max_num_batched_tokens") if det is not None else None),
            chunked_prefill_enabled=((det.get("chunked_prefill") or {}).get("enabled") if det is not None else None),
        )
        audit_rec = {
            "stage": preset["stage"],
            "server_args_known": args_known,
            "determinism": det,
            "preset_check": preset,
            "qsa_length_guard": qsa_guard,
            "hybrid_apc_diagnostics": hybrid_apc,
            "chunked_prefill_alignment": chunk_align,
            "apc_observed": {
                "prompt_tokens_details_seen": self.prompt_tokens_details_seen,
                "apc_hit_requests": self.apc_hit_requests,
                "apc_cached_tokens_total": self.apc_cached_tokens_total,
            },
        }
        self.server["vllm_determinism_audit"] = audit_rec
        if not preset["allowed"]:
            raise ValueError(str(preset["error"]))
        if qsa_guard["blocked"]:
            raise ValueError(str(qsa_guard["error"]))
        return audit_rec

    # A stand-in carries no weights, so `real_device` falls through to the CPU.
    def parameters(self):
        return iter(())

    def _headers(self) -> dict:
        key = os.environ.get(API_KEY_ENV)
        return {"Authorization": f"Bearer {key}"} if key else {}

    def describe(self) -> dict:
        """What the server says about itself: the model ids it lists, and the version or properties the engine
        reports. A model the call did not name is read as the one model the server lists; a server that lists none
        or several is refused, since the record could not say which model generated."""
        headers = self._headers()
        try:
            listed = self.get(self.root + "/v1/models", 30, headers)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"No OpenAI-compatible server answered on {self.root}/v1/models: {exc} "
                               "(issue #957)") from exc
        entries = listed.get("data") if isinstance(listed, dict) else None
        ids = [str(m.get("id")) for m in entries if isinstance(m, dict)] if isinstance(entries, list) else []
        if self.model is None:
            if len(ids) != 1:
                raise ValueError(f"The server on {self.root} lists {ids or 'no model'}; name the one to generate on "
                                 "with --generation-server-model (issue #957)")
            self.model = ids[0]
            model_named_by = "the one model the server lists"
        else:
            if ids and self.model not in ids:
                raise ValueError(f"--generation-server-model names {self.model!r}, which the server on {self.root} "
                                 f"does not list ({ids}) (issue #957)")
            model_named_by = "--generation-server-model"
        entry = next((m for m in entries or [] if isinstance(m, dict) and str(m.get("id")) == self.model), {})
        reported: dict[str, Any] = {}
        # vLLM answers /version, llama.cpp /props, Strata /v1/telemetry. Each is read when it answers, and only the
        # fields that say which engine and which weights; a server that answers none of them is named as such.
        for path in ("/version", "/props", "/v1/telemetry"):
            try:
                data = self.get(self.root + path, 10, headers)
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                reported[path] = {k: data[k] for k in ("version", "build_info", "model_path", "total_slots",
                                                       "default_generation_settings", "instance", "engine")
                                  if k in data}
                gen = reported[path].get("default_generation_settings")
                if isinstance(gen, dict):
                    reported[path]["default_generation_settings"] = {
                        k: gen[k] for k in ("n_ctx", "model", "params") if k in gen}
        self.server = {
            "endpoint": self.root,
            "model": self.model,
            "model_named_by": model_named_by,
            "listed_model": {k: entry[k] for k in ("id", "owned_by", "root", "max_model_len") if k in entry},
            "reported": reported or "the server answered none of /version, /props and /v1/telemetry",
        }
        return self.server

    def accepts_completions(self) -> None:
        """Send one completion of a single token, so a server with no /v1/completions (Strata's server answers chat
        completions only) is refused before the run loads anything (issue #968). It is not counted as a request the
        run read."""
        if self.model is None or not self.server:
            self.describe()
        body = {"model": self.model, "prompt": "Hello", "max_tokens": 1, "temperature": 0.0}
        try:
            # The run's own request timeout: a server's first inference can take long while it warms up (PR review
            # round 1).
            reply = self.post(self.root + "/v1/completions", body, float(self.timeout), self._headers())
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"The server on {self.root} did not answer a completion on /v1/completions ({exc}); "
                               "the generation path sends token ids there, so a server that answers chat completions "
                               "only (Strata's) cannot serve it (issue #968)") from exc
        choices = reply.get("choices") if isinstance(reply, dict) else None
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"The server on {self.root} answered /v1/completions with {reply!r:.200}, not a "
                               "completion (issue #968)")
        from . import serve as serve_mod

        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        lp_raw = first_choice.get("logprobs")
        if lp_raw is not None and serve_mod._contains_nonfinite(lp_raw):
            raise RuntimeError(
                f"The server on {self.root} returned non-finite (NaN/Inf) logprobs on /v1/completions health probe "
                "(issue #1403)"
            )
        if self.expect_zero_apc_hits:
            cached, _pt, _ptd = serve_mod._extract_prompt_tokens_details(reply)
            if self.require_prompt_tokens_details and cached is None:
                raise RuntimeError(
                    f"The server on {self.root} omitted integer usage.prompt_tokens_details.cached_tokens on "
                    "/v1/completions probe; launch vLLM with --enable-prompt-tokens-details (issue #1403)"
                )
            if cached is not None and cached > 0:
                raise RuntimeError(
                    f"The server on {self.root} reported APC cache hit (cached_tokens={cached}) on /v1/completions "
                    "probe while expect_zero_apc_hits=True (issue #1403)"
                )

    def complete(self, prompt_ids: list[list[int]], max_new_tokens: int, tokenizer) -> list[Completion]:
        """The greedy completion of each prompt, in the order given. The requests are sent `concurrency` at a time,
        so the server can batch them."""
        # The server is described before the first request even when the call named the model, so the context it
        # lists is read below (PR review round 1).
        if self.model is None or not self.server:
            self.describe()
        # How the ids were made is read off the tokenizer they were made with, for the record (issue #985).
        if tokenizer is not None:
            from .chat_template import has_chat_template

            self.prompts_rendered_with.add("chat template" if has_chat_template(tokenizer)
                                           else "raw prompt")
        context = self.context_length()
        if context is not None:
            # vLLM cuts `max_tokens` down to what is left of the context without saying so, and answers `length` at a
            # count shorter than the run asked for. A prompt that leaves less than the budget is refused before it is
            # sent, so no reading is taken on a budget other than the one the record names (issue #962).
            longest = max((len(ids) for ids in prompt_ids), default=0)
            if longest + int(max_new_tokens) > context:
                raise ValueError(f"The generation server on {self.root} lists a context of {context} tokens "
                                 f"(max_model_len), and a prompt of {longest} tokens leaves "
                                 f"{max(context - longest, 0)} of the {max_new_tokens} the run asks for; start the "
                                 "server with a longer context, or ask for a smaller budget (issue #962)")
        body_common = self.request_body({"model": self.model, "max_tokens": int(max_new_tokens), **GREEDY_REQUEST})
        headers = self._headers()

        def one(ids: list[int]) -> tuple[Completion, int, int, int | None, bool]:
            from . import serve as serve_mod

            try:
                reply = self.post(self.root + "/v1/completions", {**body_common, "prompt": list(ids)}, self.timeout,
                                  headers)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"The generation server on {self.root} failed a completion: {exc} "
                                   "(issue #957)") from exc
            choices = reply.get("choices") if isinstance(reply, dict) else None
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise ValueError(f"The generation server on {self.root} returned {reply!r:.300} for one completion "
                                 "(issue #957)")
            completion = read_choice(choices[0], tokenizer)
            if len(completion.ids) > int(max_new_tokens) and completion.ids_from != RETOKENIZED:
                # A server that ignored `max_tokens` read a different budget than the run named. Text tokenized again
                # need not come back as the count the server generated, so its count is not read as the server's
                # (PR #958 review round 1). Validate per completion so a misconfigured server stops immediately
                # without submitting the rest of the prompt set (PR #1091 review round 4).
                raise ValueError(f"The generation server returned {len(completion.ids)} ids for a budget of "
                                 f"{max_new_tokens} (issue #957)")
            if (completion.finish_reason == "length" and completion.ids_from != RETOKENIZED
                    and len(completion.ids) < int(max_new_tokens)):
                # A reply that stopped on its length short of the budget was cut by the server (its context, or a cap
                # of its own), not by the run's budget: the probe would not count it as reaching the cap, and the
                # record would name a budget the generation did not read (issue #962). Text tokenized again need not
                # come back as the count the server generated, so its count is not read here.
                raise ValueError(f"The generation server stopped a generation on its length after "
                                 f"{len(completion.ids)} ids, short of the budget of {max_new_tokens}, so it read a "
                                 "budget other than the one the run named; start the server with a longer context "
                                 "(issue #962)")
            cached, prompt_toks, ptd = serve_mod._extract_prompt_tokens_details(reply)
            if self.expect_zero_apc_hits:
                if self.require_prompt_tokens_details and cached is None:
                    raise ValueError(
                        f"The generation server on {self.root} omitted integer usage.prompt_tokens_details.cached_tokens "
                        "while expect_zero_apc_hits=True; launch vLLM with --enable-prompt-tokens-details (issue #1403)"
                    )
                if cached is not None and cached > 0:
                    raise ValueError(
                        f"The generation server on {self.root} reported APC cache hit (cached_tokens={cached}) while "
                        "expect_zero_apc_hits=True; disable prefix caching with --no-enable-prefix-caching (issue #1403)"
                    )
            obs_prompt_len = prompt_toks if prompt_toks is not None else len(ids)
            usage = reply.get("usage") if isinstance(reply, dict) else None
            raw_comp_toks = usage.get("completion_tokens") if isinstance(usage, dict) else None
            gen_len = (
                int(raw_comp_toks)
                if isinstance(raw_comp_toks, int) and not isinstance(raw_comp_toks, bool) and raw_comp_toks >= 0
                else len(completion.ids)
            )
            # QSA visible length during autoregressive generation grows to prompt_tokens + completion_tokens (PR #1434 Major 6).
            obs_visible_len = obs_prompt_len + gen_len
            return completion, obs_prompt_len, obs_visible_len, cached, (cached is not None)

        from concurrent.futures import FIRST_COMPLETED, wait

        max_workers = max(1, int(self.concurrency))
        raw_out: list[tuple[Completion, int, int, int | None, bool] | None] = [None] * len(prompt_ids)
        # Bounded submission window: keep at most `max_workers` requests in flight and stop submitting immediately
        # on the first failure instead of queuing all prompts up front (PR #1091 review round 2).
        pool = ThreadPoolExecutor(max_workers=max_workers)
        in_flight: dict = {}
        next_idx = 0
        try:
            while next_idx < len(prompt_ids) and len(in_flight) < max_workers:
                in_flight[pool.submit(one, prompt_ids[next_idx])] = next_idx
                next_idx += 1
            while in_flight:
                done_futs, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                # Inspect every completed future for errors before submitting more prompts (PR #1091 review round 3).
                results = [(in_flight.pop(fut), fut.result()) for fut in done_futs]
                for idx, value in results:
                    raw_out[idx] = value
                while next_idx < len(prompt_ids) and len(in_flight) < max_workers:
                    in_flight[pool.submit(one, prompt_ids[next_idx])] = next_idx
                    next_idx += 1
        except BaseException:
            for fut in in_flight:
                fut.cancel()
            # Drain already-running requests before returning so callers (e.g. LoRA adapter unload) never race
            # with in-flight server inference (PR #1091 review round 5).
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
        out: list[Completion] = []
        for entry in raw_out:
            if entry is None:
                continue
            completion, obs_prompt_len, obs_visible_len, cached, saw_ptd = entry
            out.append(completion)
            self.ids_from[completion.ids_from] = self.ids_from.get(completion.ids_from, 0) + 1
            reason = str(completion.finish_reason)
            self.finish_reasons[reason] = self.finish_reasons.get(reason, 0) + 1
            self._record_observed_lengths(obs_prompt_len, obs_visible_len)
            if saw_ptd:
                self.prompt_tokens_details_seen += 1
            if cached is not None and cached > 0:
                self.apc_cached_tokens_total += int(cached)
                self.apc_hit_requests += 1
        self.requests += len(out)
        self.max_new_tokens_read.add(int(max_new_tokens))
        return out

    def context_length(self) -> int | None:
        """The context the server lists for the model (`max_model_len` on vLLM's /v1/models), or None when it lists
        none (issue #962)."""
        value = (self.server.get("listed_model") or {}).get("max_model_len")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    def addresses(self) -> list[tuple]:
        """The socket addresses the server's host resolves to now, read before the release command runs, so the check
        after it does not depend on the name still resolving (PR #959 review round 3): a release that removes a
        container can take its name out of the resolver together with the server."""
        import socket

        parts = urlsplit(self.root)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        infos = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
        return [(family, address) for family, _, _, _, address in infos]

    def answers(self, addresses: list[tuple] | None = None) -> bool:
        """Whether the server may still be running: anything but a refused connection reads as running.

        The port is probed on the addresses read before the release, not through the name, so a lookup that fails for a
        moment is not read as stopped (review round 2) and a name taken out with the server is not read as running
        (review round 3). A server that is shutting down can still accept a connection and answer an HTTP error, and a
        connection can time out while the process is alive, so only a refused connection is read as nothing listening
        there (review round 1). An address of a family this host does not support is passed over, and the reading is
        "stopped" only when at least one address refused and none answered (review rounds 4 and 5). With no
        addresses read before the release, the name is resolved now, and a lookup that fails is read as running.
        """
        import errno
        import socket

        if addresses is None:
            try:
                addresses = self.addresses()
            except OSError:
                return True
        # Only a family the host does not support at all is passed over. A route that is down (`ENETUNREACH`) can be
        # a moment's failure on the way to a server still running, so it is read as running (review round 5); a host
        # that reaches the server's name on such a route is named by its address in the URL instead.
        unusable = {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}
        refused = 0
        for family, address in addresses:
            try:
                with socket.socket(family, socket.SOCK_STREAM) as probe:
                    probe.settimeout(5)
                    probe.connect(address)
                return True
            except ConnectionRefusedError:
                refused += 1
            except OSError as exc:
                if exc.errno in unusable:
                    continue
                return True
        return refused == 0

    def release(self, command: str, timeout: float = 300.0, *, run: Callable | None = None,
                clock: Callable[[], float] | None = None, sleep: Callable[[float], None] | None = None,
                answers: Callable[[], bool] | None = None, settle: float | None = None,
                free_memory: Callable[[], dict | None] | None = None,
                on_attempt: Callable[[dict], None] | None = None) -> dict:
        """Run the command the call named to stop the server, and wait until nothing answers on it (issue #957).

        The weights are loaded on the same card and in the same memory the server held, so a server that still answers
        after the timeout fails the run instead of being loaded beside. A command that fails is refused the same way.

        The server is read as stopped only once its port has refused for `settle` seconds without a break (issue #963):
        a unit that restarts on failure refuses for a moment and then answers again. The record names what was
        checked, the port and the free memory nvidia-smi reads on each card, and not that the card was free.
        """
        import subprocess
        import time

        run = run or (lambda cmd: subprocess.run(cmd, shell=True, check=False).returncode)
        clock = clock or time.monotonic
        sleep = sleep or time.sleep
        if answers is None:
            # Read before the command runs; a lookup that keeps failing does not stop the command from running, and the
            # check after it then resolves the name each time and reads a failed lookup as running (review round 4).
            resolved = None
            for _ in range(10):
                try:
                    resolved = self.addresses()
                    break
                except OSError:
                    sleep(1.0)
            answers = lambda: self.answers(resolved)  # noqa: E731
        settle = RELEASE_SETTLE_SECONDS if settle is None else float(settle)
        free_memory = free_memory or card_memory_free
        free_before = free_memory()
        start = clock()
        # `ran` is None while the launch has not returned: a launch that raises may not have started the command
        # (a shell that could not be started) or may have (an interrupt while it ran), so it is not read as either
        # (PR review round 1).
        self.release_attempt = {"command": command, "launch_tried": True, "ran": None, "exit_code": None}
        # The attempt is handed over before the command is launched and again once it returns, before the wait for
        # the server to stop: a run killed while the command runs or while it waits has the attempt recorded
        # already (issue #1000, PR review rounds 2 and 3).
        if on_attempt is not None:
            on_attempt(dict(self.release_attempt))
        code = run(command)
        self.release_attempt.update(ran=True, exit_code=code)
        if on_attempt is not None:
            on_attempt(dict(self.release_attempt))
        if code != 0:
            raise SystemExit(f"--generation-server-release {command!r} exited with {code}, so the server may still "
                             "hold the card the weights are loaded on (issue #957)")
        refused_since: float | None = None
        while True:
            now = clock()
            if answers():
                # A refusal that did not last is not a stop: the server answered again (issue #963). The timeout bounds
                # the wait for the server to stop answering, and the settle period runs after it, so a short timeout
                # still reads a server that stops at once (PR review round 1).
                refused_since = None
                if now - start > float(timeout):
                    raise SystemExit(f"the generation server on {self.root} still answered {timeout:g} s after "
                                     f"--generation-server-release {command!r} ran (it did not keep refusing for "
                                     f"{settle:g} s), so the weights were not loaded beside it (issue #957, "
                                     "issue #963)")
            else:
                if refused_since is None:
                    refused_since = now
                if now - refused_since >= settle:
                    # Read at the last probe, so the time the record reads below is not counted (PR review round 2).
                    refused_for = round(now - refused_since, 1)
                    break
            sleep(1.0)
        stopped_at = round(refused_since - start, 1)
        free_after = free_memory()
        host = server_host(self.root)
        if answers():
            # The two readings above can take seconds, and a server that came back in that time would be loaded beside
            # (PR review round 3).
            raise SystemExit(f"the generation server on {self.root} answered again after it had refused for "
                             f"{settle:g} s, so the weights were not loaded beside it (issue #963)")
        self.release_record = {
            "command": command,
            "exit_code": code,
            "seconds_until_it_stopped_answering": stopped_at,
            "refused_for_seconds": refused_for,
            "probed_every_seconds": 1.0,
            "server_host": host,
            "card_memory_free_before_the_command": free_before if free_before is not None else "not read",
            "card_memory_free_after_it_stopped": free_after if free_after is not None else "not read",
            # Only what was checked: the port refused without a break, and the free memory as read. A port that
            # refuses does not say the server freed the card, and a server on another host held no card here.
            # The port is probed once a second, so a restart between two probes is not seen (PR review round 2).
            "read_as": (f"the server's port refused every probe, one a second, for {settle:g} s after the command "
                        "ran, after every generation it served and before the weights were loaded"
                        + {"this host": "",
                           "another host": "; the server runs on another host, so its port says nothing of the "
                                           "memory the weights are loaded in here",
                           "not established": "; whether the server runs on this host was not established, so its "
                                              "port may say nothing of the memory the weights are loaded in here",
                           }[host]),
        }
        return self.release_record

    @property
    def ids_are_the_models(self) -> bool:
        """Whether every generation so far was read on the ids the server handed back."""
        return all(source != RETOKENIZED for source in self.ids_from)

    def _check_reading(self):
        """The comparison with transformers as the record reads it: what it found, or why it was not run (issue
        #979, review round 1)."""
        if self.check is not None:
            return self.check
        if self.check_named:
            return (f"not checked: --generation-server-check {self.check_named} was named, but the run stopped before "
                    "the weights it is read on were loaded")
        return "not checked: the call named no --generation-server-check"

    def _prompt_reading(self) -> str:
        """How the prompt ids sent were made, as the transformers path makes them (issue #985): a tokenizer with a
        chat template renders the prompt with it and tokenizes without its own special tokens; one with none sends the
        raw prompt with its special tokens (`render_prompts`, `tokenize_rendered`)."""
        base = "the token ids the transformers path would have generated after"
        ways = {"chat template": "the run's chat template, tokenized without the tokenizer's own special tokens",
                "raw prompt": ("the raw prompt, the tokenizer naming no chat template, tokenized with the tokenizer's "
                               "own special tokens")}
        if not self.prompts_rendered_with:
            return f"{base}; no prompt was sent"
        return f"{base} (" + "; ".join(ways[w] for w in sorted(self.prompts_rendered_with)) + ")"

    def _release_reading(self):
        """The release as the record reads it: what ran, or why nothing ran (issue #979)."""
        if self.release_record is not None:
            return self.release_record
        if self.release_named:
            return (f"not released: --generation-server-release was named ({self.release_named!r}), but the run "
                    "stopped before it ran, so the server was left running and the weights were not loaded")
        return ("not released: the call named no --generation-server-release, so the weights were loaded with the "
                "server still running")

    def record(self) -> dict:
        from . import vllm_determinism as vdet
        from .chat_template import active_chat_template_kwargs

        # Refresh ONLY the runtime length & APC observations on an attached vLLM audit, preserving the original
        # strict preset_check (require_audit=True) and _audit_model_name untouched (PR #1434 Codex P2 + Claude Minor 1).
        existing_audit = self.server.get("vllm_determinism_audit")
        if isinstance(existing_audit, dict) and (self.prompt_length_count > 0 or self.visible_length_count > 0):
            det = existing_audit.get("determinism") if isinstance(existing_audit.get("determinism"), dict) else None
            obs_prompt_lengths = list(self.prompt_lengths_seen) if self.prompt_lengths_seen else None
            obs_visible_lengths = list(self.visible_lengths_seen) if self.visible_lengths_seen else None
            ctx_limit = self.context_length()
            eff_model_name = self._audit_model_name or self.model
            qsa_guard = vdet.check_qsa_visible_length_guard(
                obs_visible_lengths,
                max_model_len=ctx_limit,
                config=self.model_config,
                model_name=eff_model_name,
                strict=False,
            )
            if self.visible_length_count > len(self.visible_lengths_seen):
                qsa_guard["lengths_checked"] = int(self.visible_length_count)
                qsa_guard["max_visible_length"] = self.max_visible_length_seen
                qsa_guard["violating_count"] = int(self.visible_lengths_over_qsa_count)
                qsa_guard["violating_lengths_sample"] = list(self.visible_lengths_over_qsa_sample)
                if qsa_guard["applies"] and self.visible_lengths_over_qsa_count > 0:
                    qsa_guard["nondeterministic_risk"] = True
                    qsa_guard["warning"] = (
                        f"QSA architecture ({qsa_guard['qsa_reason']}) with observed visible length(s) >= "
                        f"{int(qsa_guard['threshold'])} tokens (max={self.max_visible_length_seen}, "
                        f"count={int(self.visible_lengths_over_qsa_count)}/{int(self.visible_length_count)}): "
                        "arXiv:2612.28716 demonstrates that visible length >= 2,052 (513 candidates) triggers native "
                        "GPU block-arrival reduction non-determinism (6 distinct logit digests across 6 runs). Keep "
                        "strict determinism audit sequences <= 2,051 visible tokens or record non-deterministic "
                        "caveat in manifest (issue #1403)."
                    )
            apc_eff = bool(det["prefix_caching"]["effective"]) if det is not None else (not self.expect_zero_apc_hits)
            hybrid_apc = vdet.diagnose_hybrid_apc_granularity(
                config=self.model_config,
                apc_enabled=apc_eff,
                prompt_lengths=obs_prompt_lengths,
                max_model_len=ctx_limit,
                page_size=(det.get("mamba_block_size") if det is not None else None),
                prefix_match_unit=(det.get("prefix_match_unit") if det is not None else None),
            )
            chunk_align = vdet.record_chunked_prefill_alignment(
                obs_prompt_lengths,
                chunk_size=((det.get("chunked_prefill") or {}).get("max_num_batched_tokens") if det is not None else None),
                chunked_prefill_enabled=((det.get("chunked_prefill") or {}).get("enabled") if det is not None else None),
            )
            prompts_sampled = self.prompt_length_count > len(self.prompt_lengths_seen)
            hybrid_apc["sampled"] = prompts_sampled
            hybrid_apc["total_prompts_seen"] = int(self.prompt_length_count)
            chunk_align["sampled"] = prompts_sampled
            chunk_align["total_prompts_seen"] = int(self.prompt_length_count)
            refreshed = dict(existing_audit)
            refreshed["qsa_length_guard"] = qsa_guard
            refreshed["hybrid_apc_diagnostics"] = hybrid_apc
            refreshed["chunked_prefill_alignment"] = chunk_align
            refreshed["apc_observed"] = {
                "prompt_tokens_details_seen": self.prompt_tokens_details_seen,
                "apc_hit_requests": self.apc_hit_requests,
                "apc_cached_tokens_total": self.apc_cached_tokens_total,
            }
            self.server["vllm_determinism_audit"] = refreshed

        ct_kwargs = active_chat_template_kwargs()
        out = {
            "read_on": "an OpenAI-compatible server (/v1/completions), not transformers (issue #957)",
            "server": dict(self.server),
            "request": self.request_body(GREEDY_REQUEST),
            "prompt_sent_as": self._prompt_reading(),
            "concurrency": int(self.concurrency),
            "requests": self.requests,
            "max_new_tokens_read": sorted(self.max_new_tokens_read),
            "ids_from": dict(self.ids_from),
            "finish_reasons": dict(self.finish_reasons),
            "checked_against_transformers": self._check_reading(),
            "released_before_the_weights_loaded": self._release_reading(),
            "api_key_read_from": (f"the environment ({API_KEY_ENV})" if os.environ.get(API_KEY_ENV)
                                  else "no key was sent"),
        }
        if ct_kwargs is not None:
            out["chat_template_kwargs"] = dict(ct_kwargs)
        if self.prompt_tokens_details_seen or self.apc_hit_requests or self.expect_zero_apc_hits:
            out["apc_audit"] = {
                "expect_zero_apc_hits": bool(self.expect_zero_apc_hits),
                "require_prompt_tokens_details": bool(self.require_prompt_tokens_details),
                "prompt_tokens_details_seen": int(self.prompt_tokens_details_seen),
                "apc_hit_requests": int(self.apc_hit_requests),
                "apc_cached_tokens_total": int(self.apc_cached_tokens_total),
            }
        return out
