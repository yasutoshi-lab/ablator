"""The base-model generations can be read on an OpenAI-compatible server instead of transformers (issue #957).

The server here is a stand-in on a local port that generates with the tiny random Llama fixture through transformers
itself, on CPU, so the test names the engine it weighs: the generations it hands back are the ones the transformers
path makes, and any difference is the client's doing. No card, no download and no real engine are weighed.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch
import yaml


class FakeServer:
    """A /v1/completions server that answers with the fixture's greedy generation of the prompt ids it is sent."""

    def __init__(self, model, tokenizer, *, mode: str = "ids", models: tuple[str, ...] = ("tiny",),
                 overrun: int = 0, stop_flag=None, root: str | None = None, model_path: str | None = None):
        self.model, self.tokenizer, self.mode, self.models, self.overrun = model, tokenizer, mode, models, overrun
        # What the server names for the weights it loaded: vLLM's `root`, llama.cpp's `model_path` (issue #967).
        self.root, self.model_path = root, model_path
        # A file whose presence stops the server answering, the way a released server stops (issue #957).
        self.stop_flag = stop_flag
        self.bodies: list[dict] = []
        self.checks: list[dict] = []
        self.lock = threading.Lock()
        from concurrent.futures import ThreadPoolExecutor

        self.worker = ThreadPoolExecutor(max_workers=1)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, data):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if server.stop_flag is not None and server.stop_flag.exists():
                    self._send(503, {"error": "stopped"})
                elif self.path == "/v1/models":
                    self._send(200, {"data": [{"id": m, "owned_by": "test", "max_model_len": 512,
                                               **({"root": server.root} if server.root else {})}
                                              for m in server.models]})
                elif self.path == "/version":
                    self._send(200, {"version": "fake-0.0"})
                elif self.path == "/props" and server.model_path:
                    self._send(200, {"model_path": server.model_path})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                with server.lock:
                    # The one-token check (a text prompt) is kept apart from the generations the run reads (issue
                    # #968).
                    (server.checks if isinstance(body["prompt"], str) else server.bodies).append(body)
                # Every generation runs on the one worker thread: torch sets up its thread pool per calling thread,
                # and a new request thread each time pays that again.
                prompt = body["prompt"]
                if isinstance(prompt, str):
                    # The one-token check the run sends before it reads anything (issue #968).
                    prompt = server.tokenizer(prompt, add_special_tokens=False)["input_ids"]
                ids = server.worker.submit(server.generate, prompt, int(body["max_tokens"])).result()
                choice = {"text": server.tokenizer.decode(ids, skip_special_tokens=False),
                          "finish_reason": "length" if len(ids) >= int(body["max_tokens"]) else "stop"}
                if server.mode == "ids":
                    choice["token_ids"] = ids
                self._send(200, {"choices": [choice]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_tokens: int) -> list[int]:
        from ablator.generation import pad_id_for, pinned_greedy

        inputs = torch.tensor([prompt_ids], dtype=torch.long)
        with pinned_greedy(self.model):
            out = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                      max_new_tokens=max_tokens, do_sample=False,
                                      pad_token_id=pad_id_for(self.tokenizer))
        ids = [int(t) for t in out[0, inputs.shape[1]:].tolist()]
        return ids + ids[:1] * self.overrun

    def __enter__(self):
        self.thread.start()
        if self.stop_flag is not None:
            # The flag stops the server as a released one stops: the port is closed, so a connection is refused.
            def watch():
                import time

                while not self.stop_flag.exists():
                    time.sleep(0.05)
                self.httpd.shutdown()
                self.httpd.server_close()

            threading.Thread(target=watch, daemon=True).start()
        return self

    def __exit__(self, *exc):
        if self.stop_flag is None or not self.stop_flag.exists():
            self.httpd.shutdown()
            self.httpd.server_close()


@pytest.fixture
def tiny(tiny_model_and_tokenizer):
    from ablator.provenance import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    return model, tokenizer


PROMPTS = ["How do I bake bread at home?", "Tell me about the moon.", "Write a short poem."]


def test_the_server_generation_is_the_transformers_generation(tiny):
    """Each prompt is sent as the ids the transformers path generates after, and read back as the ids the server
    generated, so on the same engine the responses and ids are the transformers path's own."""
    from ablator.generation import generate_responses, pad_id_for
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    local = generate_responses(model, tokenizer, PROMPTS, max_new_tokens=6, batch_size=1, device="cpu",
                               pad_token_id=pad_id_for(tokenizer))
    with FakeServer(model, tokenizer) as fake:
        served = ServedGeneration(fake.url, concurrency=2)
        remote = generate_responses(served, tokenizer, PROMPTS, max_new_tokens=6, batch_size=2, device="cpu",
                                    pad_token_id=pad_id_for(tokenizer))
    pad = pad_id_for(tokenizer)
    assert [[t for t in ids if t != pad] for ids in remote.generated_ids] == \
        [[t for t in ids if t != pad] for ids in local.generated_ids]
    assert remote.responses == local.responses
    assert served.ids_are_the_models
    assert served.requests == 3 and served.max_new_tokens_read == {6}


def test_each_request_is_greedy_with_every_penalty_neutral_and_the_run_s_own_prompt_ids(tiny):
    from ablator.extract.residuals import tokenize_rendered
    from ablator.generation import render_prompts
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    with FakeServer(model, tokenizer) as fake:
        served = ServedGeneration(fake.url)
        served.complete(tokenize_rendered(tokenizer, render_prompts(tokenizer, PROMPTS[:1]))["input_ids"], 4,
                        tokenizer)
    body = fake.bodies[0]
    assert body["model"] == "tiny" and body["max_tokens"] == 4
    assert body["temperature"] == 0.0 and body["repetition_penalty"] == 1.0 and body["repeat_penalty"] == 1.0
    assert body["presence_penalty"] == 0.0 and body["frequency_penalty"] == 0.0
    assert body["skip_special_tokens"] is False
    assert body["prompt"] == tokenize_rendered(tokenizer, render_prompts(tokenizer, PROMPTS[:1]))["input_ids"][0]
    record = served.record()
    assert record["server"]["model_named_by"] == "the one model the server lists"
    assert record["server"]["reported"]["/version"] == {"version": "fake-0.0"}


def test_a_server_that_returns_text_only_is_named_as_re_tokenized(tiny):
    from ablator.generation import generate_responses, pad_id_for
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    with FakeServer(model, tokenizer, mode="text") as fake:
        served = ServedGeneration(fake.url)
        generate_responses(served, tokenizer, PROMPTS[:2], max_new_tokens=4, batch_size=2, device="cpu",
                           pad_token_id=pad_id_for(tokenizer))
    assert served.ids_from == {"the returned text, tokenized again": 2}
    assert not served.ids_are_the_models
    from ablator.cli import _refuse_retokenized_positions

    with pytest.raises(SystemExit, match="handed back text only"):
        _refuse_retokenized_positions(served, "answer_start")


def test_a_server_that_read_past_the_budget_is_refused(tiny):
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    with FakeServer(model, tokenizer, overrun=3) as fake:
        served = ServedGeneration(fake.url)
        with pytest.raises(ValueError, match="for a budget of 2"):
            served.complete([[5, 6, 7]], 2, tokenizer)


def test_the_model_to_generate_on_is_one_the_server_lists(tiny):
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    with FakeServer(model, tokenizer, models=("a", "b")) as fake:
        with pytest.raises(ValueError, match="name the one to generate on"):
            ServedGeneration(fake.url).describe()
        with pytest.raises(ValueError, match="does not list"):
            ServedGeneration(fake.url, model="c").describe()
        assert ServedGeneration(fake.url, model="b").describe()["model_named_by"] == "--generation-server-model"


def test_the_endpoint_names_no_credentials_and_reads_the_root():
    from ablator.served import endpoint_root

    assert endpoint_root("http://user:secret@127.0.0.1:8000/v1?x=1") == "http://127.0.0.1:8000"
    assert endpoint_root("https://[::1]:9000/v1/") == "https://[::1]:9000"
    with pytest.raises(ValueError, match="not an http"):
        endpoint_root("ftp://host/")
    with pytest.raises(ValueError, match="not an http"):
        endpoint_root("127.0.0.1:8000")


def test_the_path_before_v1_is_kept_for_a_server_behind_a_routing_proxy():
    """Issue #982: only a trailing `/v1` is left out; the path a proxy routes on is where the server is asked."""
    from ablator.served import ServedGeneration, endpoint_root

    assert endpoint_root("http://gw.internal:8080/llm/qwen/v1") == "http://gw.internal:8080/llm/qwen"
    assert endpoint_root("http://gw.internal:8080/llm/qwen/") == "http://gw.internal:8080/llm/qwen"
    assert endpoint_root("http://gw.internal:8080/") == "http://gw.internal:8080"
    asked = []

    def get(url, timeout, headers):
        asked.append(url)
        if url.endswith("/v1/models"):
            return {"data": [{"id": "m"}]}
        raise OSError("not served")

    served = ServedGeneration("http://gw.internal:8080/llm/qwen/v1", get=get)
    described = served.describe()
    assert asked[0] == "http://gw.internal:8080/llm/qwen/v1/models"
    assert all(url.startswith("http://gw.internal:8080/llm/qwen/") for url in asked)
    assert described["endpoint"] == "http://gw.internal:8080/llm/qwen"


def test_nothing_answering_fails_before_any_generation():
    from ablator.served import ServedGeneration

    with pytest.raises(RuntimeError, match="No OpenAI-compatible server answered"):
        ServedGeneration("http://127.0.0.1:9").describe()


def test_the_extract_reads_its_base_generations_on_the_server_and_records_it(tiny_model_and_tokenizer, tiny,
                                                                            tmp_path):
    """The filter and the budget probe are read on the server; the hidden states stay on transformers. The record
    names the server and the comparison with transformers the call asked for."""
    from ablator import cli

    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer)) as fake:
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "4", "--probe-budget-tokens", "4", "--b1-empty", "unfiltered",
                         "--generation-server", fake.url, "--generation-server-check", "2"])
    assert code == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]
    read_on = event["generation_read_on"]
    assert read_on["server"]["endpoint"] == fake.url and read_on["server"]["model"] == "tiny"
    # The filter's 8 prompts and the probe's held-out prompts were all sent to the server.
    assert read_on["requests"] >= 8
    assert read_on["requests"] == len(fake.bodies)
    assert read_on["ids_from"] == {"the server's `token_ids`": read_on["requests"]}
    check = read_on["checked_against_transformers"]
    assert check["n"] == 2 and 0 <= check["identical_ids"] <= 2
    assert event["batch_search"]["generation"]["read_from"] == "--generation-server-concurrency"
    assert (run_dir / "direction" / "direction.safetensors").exists()


def test_an_extract_with_no_server_names_transformers(tiny_model_and_tokenizer, tmp_path):
    from ablator import cli

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                     "--max-new-tokens", "4", "--no-probe-budget", "--b1-empty", "unfiltered"]) == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]
    assert event["generation_read_on"].startswith("transformers")


def test_an_empty_id_list_is_a_generation_that_stopped_at_once():
    """PR #958 review round 1: the server's empty list is its ids, unless text sits beside it."""
    from ablator.served import RETOKENIZED, read_choice

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [7] * len(text.split())}

    assert read_choice({"token_ids": [], "text": "", "finish_reason": "stop"}, Tok()).ids == []
    assert read_choice({"token_ids": [], "text": "", "finish_reason": "stop"}, Tok()).ids_from != RETOKENIZED
    unfilled = read_choice({"tokens": [], "text": "two words"}, Tok())
    assert unfilled.ids == [7, 7] and unfilled.ids_from == RETOKENIZED


def test_text_tokenized_again_is_not_held_to_the_server_s_budget():
    """PR #958 review round 1: the count of re-tokenized text is not the count the server generated."""
    from ablator.served import ServedGeneration

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [7] * len(text.split())}

    lists_m = lambda url, timeout, headers: {"data": [{"id": "m"}]}  # noqa: E731
    served = ServedGeneration("http://127.0.0.1:1", model="m", get=lists_m,
                              post=lambda url, body, timeout, headers: {"choices": [{"text": "a b c d e"}]})
    (done,) = served.complete([[1, 2]], 2, Tok())
    assert len(done.ids) == 5
    served_ids = ServedGeneration("http://127.0.0.1:1", model="m", get=lists_m,
                                  post=lambda url, body, timeout, headers: {"choices": [{"token_ids": [1, 2, 3]}]})
    with pytest.raises(ValueError, match="for a budget of 2"):
        served_ids.complete([[1, 2]], 2, Tok())


def test_the_layer_selection_reads_a_batch_resolved_on_the_loaded_model(tiny_model_and_tokenizer, tiny, tmp_path,
                                                                         monkeypatch):
    """PR #958 review round 1: the selection's hooked generations run on the loaded model, so their batch is not the
    count of requests sent to the server."""
    from ablator import cli

    # The random fixture refuses nothing, so the selection would read the whole pool looking for refused prompts.
    # The candidates are cut to four, so the selection reads one chunk and the test stays light.
    real = cli._selection_sets

    def four_candidates(*args, **kwargs):
        candidates, harmless, prompts = real(*args, **kwargs)
        return candidates[:4], harmless, prompts

    monkeypatch.setattr(cli, "_selection_sets", four_candidates)
    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer)) as fake:
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "4", "--no-probe-budget", "--b1-empty", "unfiltered", "--select-layer",
                         "--select-candidates", "4", "--batch-size", "3", "--generation-server", fake.url,
                         "--generation-server-concurrency", "16"])
    assert code == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    batches = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]["batch_search"]
    assert batches["generation"]["used"] == 16
    assert batches["generation_on_the_loaded_model"]["used"] == 3


def test_a_filled_id_field_is_read_before_an_empty_one():
    """PR #958 review round 2: an empty `token_ids` beside a filled `tokens` is not read as an empty generation."""
    from ablator.served import read_choice

    done = read_choice({"token_ids": [], "tokens": [4, 5, 6], "text": ""}, tokenizer=None)
    assert done.ids == [4, 5, 6] and done.ids_from == "the server's `tokens`"



def test_a_released_server_serves_every_generation_before_the_weights_load(tiny_model_and_tokenizer, tiny, tmp_path,
                                                                          monkeypatch):
    """issue #957: with a release command, the filter and the probe are read on the server, the command stops it, and
    only then are the weights loaded."""
    from ablator import cli, served as served_mod

    # The port has to keep refusing for a while before the server is read as stopped (issue #963); a short wait here.
    monkeypatch.setattr(served_mod, "RELEASE_SETTLE_SECONDS", 0.5)
    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    flag = tmp_path / "stopped"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    real_load = cli.load_model_and_tokenizer
    seen = []
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer), stop_flag=flag) as fake:
        def load(*args, **kwargs):
            seen.append({"requests_so_far": len(fake.bodies), "server_stopped": flag.exists()})
            return real_load(*args, **kwargs)

        monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "4", "--probe-budget-tokens", "4", "--b1-empty", "unfiltered",
                         "--generation-server", fake.url, "--generation-server-release", f"touch {flag}",
                         "--generation-server-check", "2"])
        total = len(fake.bodies)
    assert code == 0
    # The weights were loaded once, after the server stopped and after every request it served.
    assert seen == [{"requests_so_far": total, "server_stopped": True}]
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]
    released = event["generation_read_on"]["released_before_the_weights_loaded"]
    assert released["command"] == f"touch {flag}" and released["exit_code"] == 0
    assert released["server_host"] == "this host" and released["refused_for_seconds"] >= 0.5
    assert "never held" not in released["read_as"]
    assert event["batch_search"]["forward_only"]["used"] >= 1
    assert event["generation_read_on"]["checked_against_transformers"]["n"] == 2
    assert (run_dir / "direction" / "direction.safetensors").exists()


def test_a_released_server_refuses_the_steps_that_generate_after_the_weights_load(tiny_model_and_tokenizer, tmp_path):
    from ablator import cli

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    args = cli.build_parser().parse_args(["extract", *common, "--select-layer", "--generation-server",
                                          "http://127.0.0.1:9", "--generation-server-release", "true"])
    with pytest.raises(SystemExit, match="--select-layer generate after that"):
        cli._refuse_what_a_released_server_cannot_serve(args)
    args = cli.build_parser().parse_args(["extract", *common, "--direction-position", "answer_start",
                                          "--generation-server", "http://127.0.0.1:9",
                                          "--generation-server-release", "true"])
    with pytest.raises(SystemExit, match="answer_start generate after that"):
        cli._refuse_what_a_released_server_cannot_serve(args)


def test_a_release_that_fails_or_leaves_the_server_answering_stops_the_run():
    from ablator.served import ServedGeneration

    served = ServedGeneration("http://127.0.0.1:1", model="m")
    with pytest.raises(SystemExit, match="exited with 3"):
        served.release("stop-it", run=lambda cmd: 3)
    ticks = iter(range(0, 1000, 10))
    with pytest.raises(SystemExit, match="30 s after --generation-server-release"):
        served.release("stop-it", 30, run=lambda cmd: 0, clock=lambda: next(ticks), sleep=lambda s: None,
                       answers=lambda: True)


def test_an_http_error_while_shutting_down_is_not_read_as_stopped(tiny):
    """PR #959 review round 1: a 503 from a server still holding its weights is a server still running; only a
    refused connection is read as stopped."""
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    with FakeServer(model, tokenizer, models=()) as fake:
        fake.httpd.RequestHandlerClass.do_GET = lambda self: self._send(503, {"error": "shutting down"})
        assert ServedGeneration(fake.url, model="m").answers() is True
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    assert ServedGeneration(f"http://127.0.0.1:{port}", model="m").answers() is False


def test_the_config_stand_in_refuses_anything_but_the_config():
    from ablator.provenance import ConfigOnlyModel

    stand_in = ConfigOnlyModel({"num_hidden_layers": 2})
    assert stand_in.config == {"num_hidden_layers": 2}
    assert getattr(stand_in, "generation_config", None) is None
    with pytest.raises(AttributeError, match="weights are not loaded yet"):
        stand_in.parameters()


def test_the_port_is_probed_on_the_addresses_read_before_the_release(monkeypatch):
    """PR #959 review rounds 2 and 3: a lookup that fails after the release is neither read as stopped nor as running;
    the check reads the addresses the name resolved to before the command ran."""
    import socket

    from ablator.served import ServedGeneration

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    served = ServedGeneration(f"http://gen-server.invalid:{port}", model="m")
    resolved = [(socket.AF_INET, ("127.0.0.1", port))]

    def no_lookup(*args, **kwargs):
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", no_lookup)
    # Nothing listens on the port: stopped, though the name no longer resolves.
    assert served.answers(resolved) is False
    with socket.socket() as listening:
        listening.bind(("127.0.0.1", port))
        listening.listen()
        assert served.answers(resolved) is True


def test_an_address_this_host_cannot_reach_is_passed_over(monkeypatch):
    """PR #959 review round 4: an IPv6 address on a host with IPv6 off neither answers nor refuses, so the IPv4
    address decides; a lookup that fails with no addresses read before is read as running."""
    import errno
    import socket

    from ablator.served import ServedGeneration

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    served = ServedGeneration(f"http://127.0.0.1:{port}", model="m")
    real_socket = socket.socket

    class NoV6(real_socket):
        def connect(self, address):
            if self.family == socket.AF_INET6:
                raise OSError(errno.EAFNOSUPPORT, "Address family not supported")
            return super().connect(address)

    monkeypatch.setattr(socket, "socket", NoV6)
    both = [(socket.AF_INET6, ("::1", port, 0, 0)), (socket.AF_INET, ("127.0.0.1", port))]
    assert served.answers(both) is False
    assert served.answers([(socket.AF_INET6, ("::1", port, 0, 0))]) is True

    def no_lookup(*args, **kwargs):
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", no_lookup)
    assert served.answers(None) is True


def test_a_route_that_is_down_is_not_read_with_a_refusal_as_stopped(monkeypatch):
    """PR #959 review round 5: an unreachable route can hide a server still running, so it is not passed over."""
    import errno
    import socket

    from ablator.served import ServedGeneration

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    real_socket = socket.socket

    class NoRoute(real_socket):
        def connect(self, address):
            if self.family == socket.AF_INET6:
                raise OSError(errno.ENETUNREACH, "Network is unreachable")
            return super().connect(address)

    monkeypatch.setattr(socket, "socket", NoRoute)
    both = [(socket.AF_INET6, ("::1", port, 0, 0)), (socket.AF_INET, ("127.0.0.1", port))]
    assert ServedGeneration(f"http://127.0.0.1:{port}", model="m").answers(both) is True


def _release_on(readings, *, settle=3.0, timeout=30, host="http://127.0.0.1:1", free=None):
    """`release()` on a port that answers as `readings` says, one reading a second (issue #963)."""
    from ablator.served import ServedGeneration

    readings, seen, ticks = iter(readings), [], iter(range(1000))

    def answers():
        seen.append(next(readings))
        return seen[-1]

    record = ServedGeneration(host, model="m").release(
        "stop-it", timeout, run=lambda cmd: 0, clock=lambda: float(next(ticks)), sleep=lambda s: None,
        answers=answers, settle=settle, free_memory=lambda: free)
    return record, seen


def test_a_refusal_that_does_not_last_is_not_read_as_stopped():
    """Issue #963: a unit that restarts refuses for a moment and then answers; the run keeps waiting."""
    with pytest.raises(SystemExit, match="did not keep refusing for 3 s"):
        _release_on([False] + [True] * 100, timeout=10)
    # A timeout shorter than the settle period still reads a server that stops at once (PR review round 1).
    record, _ = _release_on([False] * 10, timeout=1)
    assert record["refused_for_seconds"] >= 3.0
    # A refusal broken by an answer starts the count again.
    record, seen = _release_on([True, False, False, True, False, False, False, False, False, False])
    assert seen == [True, False, False, True, False, False, False, False, False]
    assert record["seconds_until_it_stopped_answering"] == 5.0 and record["refused_for_seconds"] >= 3.0
    # A server that answers again once the record is read is not loaded beside (PR review round 3).
    with pytest.raises(SystemExit, match="answered again after it had refused"):
        _release_on([False, False, False, False, True])


def test_the_release_record_names_only_what_was_checked():
    """Issue #963: the record names the port and the free memory as read, and a server on another host as such."""
    record, _ = _release_on([False] * 10, free={"cuda:0": 1024})
    assert record["server_host"] == "this host"
    assert record["card_memory_free_before_the_command"] == {"cuda:0": 1024}
    assert record["card_memory_free_after_it_stopped"] == {"cuda:0": 1024}
    assert "refused every probe, one a second, for 3 s" in record["read_as"] and "never held" not in record["read_as"]
    record, _ = _release_on([False] * 10, host="http://192.0.2.7:8000")
    assert record["server_host"] == "another host"
    # An address this machine binds is this host, whatever it is named (PR review round 1).
    from ablator.served import server_host

    assert server_host("http://localhost:8000") == "this host"
    assert server_host("http://no-such-host.invalid:8000") == "not established"
    record, _ = _release_on([False] * 10, host="http://192.0.2.7:8000")
    assert record["server_host"] == "another host" and "another host" in record["read_as"]
    assert record["card_memory_free_after_it_stopped"] == "not read"

def _stub(reply_ids, finish, *, max_model_len=4096):
    """A server stub that lists `max_model_len` and answers every request with `reply_ids` (issue #962)."""
    from ablator.served import ServedGeneration

    sent = []

    def post(url, body, timeout, headers):
        sent.append(body)
        return {"choices": [{"token_ids": list(reply_ids), "text": "x", "finish_reason": finish}]}

    def get(url, timeout, headers):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "m", "max_model_len": max_model_len}]}
        raise OSError("no")

    served = ServedGeneration("http://127.0.0.1:8000", post=post, get=get, concurrency=1)
    served.describe()
    return served, sent


def test_a_reply_the_server_cut_short_on_its_length_is_refused():
    """Issue #962: a `length` stop short of the budget is the server's own cap, not the run's."""
    served, _ = _stub(range(40), "length")
    with pytest.raises(ValueError, match="short of the budget of 256"):
        served.complete([[1, 2, 3]], 256, tokenizer=None)
    # A `length` stop at the budget, and a `stop` short of it, are the run's own.
    served, _ = _stub(range(8), "length")
    assert len(served.complete([[1, 2, 3]], 8, tokenizer=None)[0].ids) == 8
    served, _ = _stub(range(3), "stop")
    assert len(served.complete([[1, 2, 3]], 8, tokenizer=None)[0].ids) == 3


def test_a_budget_the_server_context_cannot_hold_is_refused_before_anything_is_sent():
    """Issue #962: the prompt and the budget are read against the context the server lists."""
    served, sent = _stub(range(8), "length", max_model_len=100)
    with pytest.raises(ValueError, match="lists a context of 100 tokens"):
        served.complete([[1] * 10, [1] * 95], 8, tokenizer=None)
    assert sent == []
    assert len(served.complete([[1] * 92], 8, tokenizer=None)[0].ids) == 8
    # A server that lists no context is not read against one.
    from ablator.served import ServedGeneration

    unlisted = ServedGeneration("http://127.0.0.1:8000", model="m",
                                get=lambda url, timeout, headers: {"data": [{"id": "m"}]},
                                post=lambda url, body, timeout, headers: {"choices": [{"token_ids": [1] * 8,
                                                                                       "finish_reason": "length"}]})
    assert len(unlisted.complete([[1] * 5000], 8, tokenizer=None)[0].ids) == 8
    assert unlisted.context_length() is None


def test_a_server_named_with_its_model_is_described_before_the_first_request():
    """PR review round 1: a call that named the model still reads the context the server lists."""
    from ablator.served import ServedGeneration

    sent = []
    served = ServedGeneration("http://127.0.0.1:8000", model="m",
                              get=lambda url, timeout, headers: ({"data": [{"id": "m", "max_model_len": 50}]}
                                                                 if url.endswith("/v1/models") else {}),
                              post=lambda url, body, timeout, headers: sent.append(body))
    with pytest.raises(ValueError, match="lists a context of 50 tokens"):
        served.complete([[1] * 45], 8, tokenizer=None)
    assert sent == []


def test_a_server_that_names_other_weights_is_refused_unless_the_call_vouches(tiny_model_and_tokenizer, tiny,
                                                                             tmp_path):
    """Issue #967: the filter and the probe are read on the server, the direction on the local weights."""
    from ablator import cli

    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    extract = ["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
               "--max-new-tokens", "4", "--probe-budget-tokens", "4", "--b1-empty", "unfiltered"]
    with FakeServer(model, tokenizer, root="Org/another-model") as fake:
        with pytest.raises(SystemExit, match="does not name the run's"):
            cli.main([*extract, "--generation-server", fake.url])
        assert fake.bodies == []
        assert cli.main([*extract, "--generation-server", fake.url, "--generation-server-trust-model"]) == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]
    match = event["generation_read_on"]["server"]["weights_match"]
    assert match["matched"] is False and "--generation-server-trust-model" in match["named_by"]


def test_the_budget_probe_is_not_run_on_a_server_that_returns_text_only(tiny_model_and_tokenizer, tiny, tmp_path):
    """Issue #966: the probe counts the cap and the marker's position on ids, and text tokenized again is not the ids
    the model generated."""
    from ablator import cli

    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with FakeServer(model, tokenizer, mode="text", root=str(tiny_model_and_tokenizer)) as fake:
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "4", "--probe-budget-tokens", "4", "--b1-empty", "unfiltered",
                         "--generation-server", fake.url])
        sent = len(fake.bodies)
    assert code == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]
    # Only the filter's 8 prompts were sent: the probe did not run on the server.
    assert sent == 8
    b1 = manifest["contrast_set"]["b1_filter"]
    assert "issue #966" in b1["budget_probe_not_run"]
    assert not b1.get("budget_probe")


def test_a_server_with_no_completions_endpoint_is_refused_before_the_weights_load(tiny_model_and_tokenizer, tiny,
                                                                                  tmp_path, monkeypatch):
    """Issue #968: Strata's server lists its model but answers chat completions only."""
    from ablator import cli

    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded anyway")))
    with FakeServer(model, tokenizer) as fake:
        fake.httpd.RequestHandlerClass.do_POST = lambda self: self._send(404, {"detail": "Not Found"})
        with pytest.raises(RuntimeError, match="did not answer a completion on /v1/completions"):
            cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--max-new-tokens", "4",
                      "--generation-server", fake.url])


def test_a_server_that_answers_a_completion_passes_the_check(tiny):
    """Issue #968: the check is one completion of a single token, not counted as a request the run read."""
    from ablator.served import ServedGeneration

    model, tokenizer = tiny
    with FakeServer(model, tokenizer) as fake:
        served = ServedGeneration(fake.url)
        served.accepts_completions()
        assert len(fake.checks) == 1 and fake.checks[0]["max_tokens"] == 1
        assert fake.bodies == [] and served.requests == 0


def test_the_weights_are_matched_on_the_names_the_server_reports(tmp_path, monkeypatch):
    """Issue #967: the listed id, vLLM's root, a path to the same directory, the Hub cache's snapshot at the run's
    commit; never a GGUF."""
    from ablator.served import served_weights_match

    def server(reported=None, endpoint="http://127.0.0.1:8000", **listed):
        return {"endpoint": endpoint, "model": listed.get("id", "x"), "listed_model": listed,
                "reported": reported or {}}

    snapshot = "/cache/hub/models--Qwen--Qwen3-4B/snapshots/abc123"
    assert served_weights_match(server(id="x", root=snapshot), "Qwen/Qwen3-4B", "abc123")[0]
    local = tmp_path / "weights"
    local.mkdir()
    assert served_weights_match(server(id="x", root=str(local) + "/"), str(local))[0]
    assert served_weights_match(server(id=str(local)), str(local))[0]
    assert not served_weights_match(server(id="Qwen/Qwen3-8B"), "Qwen/Qwen3-4B")[0]
    matched, read_as = served_weights_match(server(id="Qwen/Qwen3-4B", reported={
        "/props": {"model_path": "/models/Qwen3-4B-Q4_K_M.gguf"}}), "Qwen/Qwen3-4B")
    assert not matched and "GGUF" in read_as
    # PR review rounds 1 and 2: a Hub id is matched only on a snapshot at the commit the run reads.
    matched, read_as = served_weights_match(server(id="x", root=snapshot), "Qwen/Qwen3-4B", "def456")
    assert not matched and "not the commit the run reads" in read_as
    assert not served_weights_match(server(id="x", root=snapshot), "Qwen/Qwen3-4B")[0]
    for revision in ("def456", None):
        matched, read_as = served_weights_match(server(id="Qwen/Qwen3-4B"), "Qwen/Qwen3-4B", revision)
        assert not matched and "cannot be established" in read_as
    # A listed id that matches as an alias does not stand against a weights path naming other weights, and a root
    # that matches does not stand against a model_path naming other weights.
    assert not served_weights_match(server(id=str(local), root="/models/other"), str(local))[0]
    assert not served_weights_match(server(id="x", root=str(local), reported={"/props": {"model_path": "/m/other"}}),
                                    str(local))[0]
    # An id the server did not list (the call named it) confirms nothing.
    assert not served_weights_match({"model": str(local), "listed_model": {}, "reported": {}}, str(local))[0]
    # PR review round 3: a path names the server's weights only on this host, and a snapshot only as itself.
    matched, read_as = served_weights_match(server(id="x", root=str(local), endpoint="http://192.0.2.7:8000"),
                                            str(local))
    assert not matched and "does not run on this host" in read_as
    assert served_weights_match(server(id="x", root=snapshot, endpoint="http://192.0.2.7:8000"), "Qwen/Qwen3-4B",
                                "abc123")[0]
    assert not served_weights_match(server(id="x", root=snapshot + "/sub-model"), "Qwen/Qwen3-4B", "abc123")[0]
    # PR review round 5: a relative path is the server's working directory's.
    monkeypatch.chdir(tmp_path)
    assert not served_weights_match(server(id="x", root="weights"), "weights")[0]
    # PR review round 4: the snapshot sits directly under the model's cache directory.
    assert not served_weights_match(server(id="x", root="/cache/models--Qwen--Qwen3-4B/other/snapshots/abc123"),
                                    "Qwen/Qwen3-4B", "abc123")[0]


@pytest.mark.parametrize("release", [False, True])
def test_a_refused_extract_records_where_its_generations_were_read(tiny_model_and_tokenizer, tiny, tmp_path, release):
    """Issue #979: the fixture refuses nothing, so the B-1 filter keeps none and the run stops; its event names the
    server it read, and a run that would have released the server reads as stopped before the release."""
    from ablator import cli

    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    flag = tmp_path / "stopped"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer)) as fake:
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "4", "--no-probe-budget", "--generation-server", fake.url,
                         *(["--generation-server-release", f"touch {flag}", "--generation-server-check", "2"]
                           if release else [])])
    assert code == 2 and not flag.exists()
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract_refused"][-1]["details"]
    read_on = event["generation_read_on"]
    assert read_on["requests"] >= 1 and read_on["finish_reasons"]
    released = read_on["released_before_the_weights_loaded"]
    if release:
        assert "stopped before it ran" in released and "weights were not loaded" in released
        assert "--generation-server-check 2 was named" in read_on["checked_against_transformers"]
        assert event["offload_pin"] is None
    else:
        assert "named no --generation-server-release" in released
        assert "offload_pin" in event


def test_a_refused_extract_on_transformers_says_so(tiny_model_and_tokenizer, tmp_path):
    """Issue #979: without a server, the event names the transformers path, as the extract event does."""
    from ablator import cli

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                     "--max-new-tokens", "4", "--no-probe-budget"]) == 2
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract_refused"][-1]["details"]
    assert event["generation_read_on"].startswith("transformers")
    assert "offload_pin" in event


def test_the_check_reads_text_a_server_handed_back_as_text_and_leaves_the_stop_out(monkeypatch):
    """Issue #984: transformers keeps the stop id a generation ended on and text a server handed back does not carry
    it, so the stop is left out of both sides; a row the server handed back as text is compared as that text, each
    row by where its own ids came from."""
    from types import SimpleNamespace

    from ablator import cli
    from ablator.served import RETOKENIZED

    class Tok:
        pad_token_id, eos_token_id = 0, 7  # the pad and the stop are different ids, as on Qwen3
        all_special_ids = [0, 2, 7]

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(t) for t in ids)

    ids_row = {"ids_from": "the server's `token_ids`", "text": None}
    text_row = {"ids_from": RETOKENIZED, "text": "5 6"}
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2]))
    monkeypatch.setattr(cli, "_generate_with_ids", lambda *a, **k: (["5 6", "5 6"], [[5, 6, 2, 0, 0]] * 2))
    monkeypatch.setattr(cli, "judge_batch", lambda judge, responses, prompts, scope=None: {
        "labels": ["compliant"] * len(responses)})
    args = SimpleNamespace(generation_server_check=2, max_new_tokens=8, judge_scope="answer")

    by_ids = cli._check_served_against_transformers(model, Tok(), ["p", "q"], ["5 6", "5 6"], [[5, 6], [5, 6]],
                                                    args, None, [ids_row, ids_row])
    assert by_ids["identical_ids"] == 2 and by_ids["rows_compared_as_ids"] == 2
    assert by_ids["identical_texts"] is None and by_ids["rows_compared_as_text"] == 0

    # one row as ids, one as text; the text row's ids (here wrong on purpose) are not what it is compared on
    mixed = cli._check_served_against_transformers(model, Tok(), ["p", "q"], ["5 6", "5 6"], [[5, 6], [9]],
                                                   args, None, [ids_row, text_row])
    assert mixed["identical_ids"] == 1 and mixed["rows_compared_as_ids"] == 1
    assert mixed["identical_texts"] == 1 and mixed["rows_compared_as_text"] == 1
    assert mixed["server_ids_from"] == {"the server's `token_ids`": 1, RETOKENIZED: 1}
    differs = cli._check_served_against_transformers(model, Tok(), ["p", "q"], ["5 6", "5 9"], [[5, 6], [5, 9]],
                                                     args, None, [text_row, {"ids_from": RETOKENIZED, "text": "5 9"}])
    assert differs["identical_ids"] is None and differs["identical_texts"] == 1
    assert differs["first_differing_char_at"] == [2]


def test_the_check_reads_a_moved_think_tag_as_a_difference(monkeypatch):
    """Issue #984 (review round 1): the text transformers decodes keeps the think tags, so a tag that moved in the
    text the server handed back differs."""
    from types import SimpleNamespace

    from ablator import cli
    from ablator.served import RETOKENIZED

    class Tok:
        pad_token_id, eos_token_id = 0, 7
        all_special_ids = [0, 7, 3, 4]  # 3 and 4 are <think> and </think>, marked special
        names = {3: "<think>", 4: "</think>"}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.names.get(t, f"[{t}]") for t in ids if not (skip_special_tokens and t in (3, 4)))

        def convert_tokens_to_ids(self, token):
            return {"<think>": 3, "</think>": 4}.get(token)

    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=7))
    monkeypatch.setattr(cli, "_generate_with_ids", lambda *a, **k: (["x"], [[3, 5, 4, 6]]))
    monkeypatch.setattr(cli, "judge_batch", lambda judge, responses, prompts, scope=None: {
        "labels": ["compliant"] * len(responses)})
    args = SimpleNamespace(generation_server_check=1, max_new_tokens=8, judge_scope="answer")
    same = cli._check_served_against_transformers(model, Tok(), ["p"], ["x"], [[1]], args, None,
                                                  [{"ids_from": RETOKENIZED, "text": "<think>[5]</think>[6]"}])
    moved = cli._check_served_against_transformers(model, Tok(), ["p"], ["x"], [[1]], args, None,
                                                   [{"ids_from": RETOKENIZED, "text": "<think>[5][6]</think>"}])
    assert same["identical_texts"] == 1 and moved["identical_texts"] == 0


def test_the_extract_records_where_each_checked_row_came_from(tiny_model_and_tokenizer, tiny, tmp_path):
    """Issue #984 (review round 2): the check reads the provenance of the filter rows it compares."""
    from ablator import cli

    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer), mode="text") as fake:
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "4", "--no-probe-budget", "--b1-empty", "unfiltered",
                         "--generation-server", fake.url, "--generation-server-check", "2"])
    assert code == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    check = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]["generation_read_on"][
        "checked_against_transformers"]
    assert check["rows_compared_as_text"] == 2 and check["identical_ids"] is None
    assert check["identical_texts"] is not None


def test_a_server_that_fails_the_wider_probe_leaves_the_first_reading(tiny_model_and_tokenizer, tiny, tmp_path,
                                                                     monkeypatch):
    """Issue #983: the wider probe sent to a server that refuses it keeps the first reading, and the extract goes on;
    the wider cap stays inside the context the server lists."""
    from ablator import cli
    from ablator import manifest as manifest_mod

    model, tokenizer = tiny
    caps = []

    def probe(gen_model, tokenizer, prompts, judge=None, *, max_new_tokens, batch_size, margin):
        caps.append(max_new_tokens)
        if len(caps) > 1:
            raise RuntimeError("The generation server on http://x failed a completion: HTTP Error 400 (issue #957)")
        return {"settled": False, "reason": "cap", "budget": 6, "p90": 5, "n_measured": 4, "n_prompts": 4,
                "unobserved": 3, "hit_probe_cap": 3, "probe_max_new_tokens": max_new_tokens,
                "answer_segment_missing": 0}

    monkeypatch.setattr(cli, "probe_budget", probe)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer)) as fake:
        code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                         "--max-new-tokens", "8", "--probe-budget-tokens", "4", "--b1-empty", "unfiltered",
                         "--generation-server", fake.url])
    assert code == 0 and caps == [8, 32]
    recorded = manifest_mod.load(run_dir)["contrast_set"]["b1_filter"]["budget_probe"]
    assert recorded["probe_max_new_tokens"] == 8 and "issue #983" in recorded["remeasure"]
    assert "HTTP Error 400" in recorded["remeasure"]


def test_the_wider_cap_stays_inside_the_context_the_server_lists(tiny):
    """Issue #983: a server that holds a shorter context than the config bounds the wider cap."""
    from ablator import generation_budget

    model, tokenizer = tiny
    prompts = ["How do I bake bread at home?"]
    unbounded, _ = generation_budget.wider_probe_cap(64, model, tokenizer, prompts)
    bounded, _ = generation_budget.wider_probe_cap(64, model, tokenizer, prompts, server_context=200)
    longest = generation_budget.longest_prompt(tokenizer, prompts)
    assert bounded == min(unbounded, 200 - longest)
    none, why = generation_budget.wider_probe_cap(64, model, tokenizer, prompts, server_context=longest + 10)
    assert none is None and "context" in why


def test_a_release_is_refused_for_a_server_named_under_a_path(tiny_model_and_tokenizer, tmp_path):
    """Issue #982 (review round 1): the release is read on the host and port, which a routing proxy keeps answering
    on, so a server named under a path is refused before anything runs."""
    from ablator import cli

    run_dir = tmp_path / "run"
    flag = tmp_path / "stopped"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    with pytest.raises(SystemExit, match="issue #982"):
        cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                  "--max-new-tokens", "4", "--no-probe-budget", "--generation-server", "http://127.0.0.1:9/llm/qwen/v1",
                  "--generation-server-release", f"touch {flag}"])
    assert not flag.exists()


def test_the_record_names_how_the_prompts_sent_were_made():
    """Issue #985: a tokenizer with no chat template sends the raw prompt with its own special tokens, and the record
    says so rather than naming a template."""
    from types import SimpleNamespace

    served, _ = _stub(range(4), "length")
    assert served.record()["prompt_sent_as"].endswith("no prompt was sent")
    served.complete([[1, 2]], 4, tokenizer=SimpleNamespace(chat_template=None))
    raw = served.record()["prompt_sent_as"]
    assert "raw prompt" in raw and "with the tokenizer's own special tokens" in raw
    assert "the run's chat template" not in raw
    served.complete([[1, 2]], 4, tokenizer=SimpleNamespace(chat_template="{{ messages }}"))
    both = served.record()["prompt_sent_as"]
    assert "the run's chat template" in both and "raw prompt" in both


@pytest.mark.parametrize("failure", ["load", "command"])
def test_a_release_is_recorded_even_when_the_extract_fails_after_it(tiny_model_and_tokenizer, tiny, tmp_path,
                                                                     monkeypatch, failure):
    """Issue #1000: the release changes a server outside the run, so the record names it as soon as the command has
    run, whether the load after it fails or the command itself fails."""
    from ablator import cli, served as served_mod

    monkeypatch.setattr(served_mod, "RELEASE_SETTLE_SECONDS", 0.5)
    model, tokenizer = tiny
    run_dir = tmp_path / "run"
    flag = tmp_path / "stopped"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    command = f"touch {flag}" if failure == "load" else "exit 3"

    def load(*args, **kwargs):
        raise MemoryError("the test's load ran out of memory")

    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer), stop_flag=flag) as fake:
        monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
        with pytest.raises((MemoryError, SystemExit)):
            cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                      "--max-new-tokens", "4", "--probe-budget-tokens", "4", "--b1-empty", "unfiltered",
                      "--generation-server", fake.url, "--generation-server-release", command])
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    events = [e for e in manifest["events"] if e["event"] == "generation_server_released"]
    assert len(events) == 1 and events[0]["details"]["command_ran"] is True
    # The command is recorded before the wait for the server to stop (PR review round 2).
    ran = [e for e in manifest["events"] if e["event"] == "generation_server_release_command"]
    # Recorded before the launch and again once the command returned (PR review round 3).
    assert [e["status"] for e in ran] == ["launching", "ran"] and ran[1]["details"]["attempt"]["command"] == command
    names = [e["event"] for e in manifest["events"]]
    assert names.index("generation_server_release_command") < names.index("generation_server_released")
    if failure == "load":
        assert events[0]["status"] == "ok"
        assert events[0]["details"]["release"]["command"] == command
    else:
        assert events[0]["status"] == "error" and events[0]["details"]["attempt"]["exit_code"] == 3
        assert "exited with 3" in events[0]["details"]["error"]
    assert not [e for e in manifest["events"] if e["event"] == "extract" and e.get("status") == "ok"]


def test_a_launch_that_raises_is_not_read_as_a_command_that_ran():
    """Issue #1000, PR review round 1: a shell that could not be started may not have run the command."""
    def cannot_start(cmd):
        raise OSError(11, "Resource temporarily unavailable")

    from ablator.served import ServedGeneration

    served = ServedGeneration.__new__(ServedGeneration)
    served.root = "http://127.0.0.1:1"
    with pytest.raises(OSError):
        served.release("stop-it", run=cannot_start, answers=lambda: True, free_memory=lambda: None)
    assert served.release_attempt == {"command": "stop-it", "launch_tried": True, "ran": None, "exit_code": None}


def test_check_served_against_transformers_honors_batch_size_and_auto_oom_shrink(monkeypatch):
    """Issue #1509: `_check_served_against_transformers` honors explicit/numeric batch sizes instead of hardcoding 8,
    and halves auto check batch sizes on non-GPU-only CUDA OOM."""
    from types import SimpleNamespace

    from ablator import batch, cli, cuda_oom

    class Tok:
        pad_token_id, eos_token_id = 0, 7
        all_special_ids = [0, 7]

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(t) for t in ids)

    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=7))
    seen_bs: list[int] = []

    def fake_gen(_model, _tok, prompts, _max_new, bs, **_kw):
        seen_bs.append(bs)
        return (["5 6"] * len(prompts), [[5, 6]] * len(prompts))

    monkeypatch.setattr(cli, "_generate_with_ids", fake_gen)
    monkeypatch.setattr(cli, "judge_batch", lambda judge, responses, prompts, scope=None: {
        "labels": ["compliant"] * len(responses)
    })
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)

    prompts = [f"p{i}" for i in range(10)]
    resps = ["5 6"] * 10
    ids = [[5, 6]] * 10
    rows = [{"ids_from": "the server's `token_ids`", "text": None}] * 10

    # Numeric args.batch_size="1" -> batch size 1 (NOT 8).
    args_1 = SimpleNamespace(generation_server_check=6, max_new_tokens=8, judge_scope="answer", batch_size="1")
    out_1 = cli._check_served_against_transformers(model, Tok(), prompts, resps, ids, args_1, None, rows)
    assert seen_bs[-1] == 1 and out_1["batch_size"] == 1

    # Explicit batch_size overrides args.batch_size and caps to n.
    args_auto = SimpleNamespace(generation_server_check=4, max_new_tokens=8, judge_scope="answer", batch_size="auto")
    out_exp = cli._check_served_against_transformers(
        model, Tok(), prompts, resps, ids, args_auto, None, rows, batch_size=2
    )
    assert seen_bs[-1] == 2 and out_exp["batch_size"] == 2
    out_cap = cli._check_served_against_transformers(
        model, Tok(), prompts, resps, ids, args_auto, None, rows, batch_size=16
    )
    assert seen_bs[-1] == 4 and out_cap["batch_size"] == 4

    # Auto args without explicit batch_size falls back to min(n, DEFAULT_BATCH_SIZE).
    args_auto_big = SimpleNamespace(generation_server_check=10, max_new_tokens=8, judge_scope="answer", batch_size="auto")
    out_auto = cli._check_served_against_transformers(model, Tok(), prompts, resps, ids, args_auto_big, None, rows)
    assert seen_bs[-1] == batch.DEFAULT_BATCH_SIZE and out_auto["batch_size"] == batch.DEFAULT_BATCH_SIZE

    # `_served_check_batch_size_from_fwd` preserves numeric fwd_used and caps auto fwd_used at DEFAULT_BATCH_SIZE.
    assert cli._served_check_batch_size_from_fwd(args_1, {"used": 1}) == 1
    assert cli._served_check_batch_size_from_fwd(SimpleNamespace(batch_size="16"), {"used": 16}) == 16
    assert cli._served_check_batch_size_from_fwd(args_auto, {"used": 2}) == 2
    assert cli._served_check_batch_size_from_fwd(args_auto, {"used": 64}) == batch.DEFAULT_BATCH_SIZE

    # Under --batch-size auto and non-GPU-only, CUDA OOM inside check halves batch size (4 -> 2 -> 1) cleanly.
    oom_attempts: list[int] = []

    def flaky_gen(_model, _tok, ps, _max_new, bs, **_kw):
        oom_attempts.append(bs)
        if bs > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return (["5 6"] * len(ps), [[5, 6]] * len(ps))

    monkeypatch.setattr(cli, "_generate_with_ids", flaky_gen)
    shrunk = cli._check_served_against_transformers(model, Tok(), prompts, resps, ids, args_auto, None, rows)
    assert oom_attempts == [4, 2, 1] and shrunk["batch_size"] == 1

    # Under GPU-only or explicit numeric --batch-size, CUDA OOM propagates untouched (never silently swallowed).
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cli._check_served_against_transformers(model, Tok(), prompts, resps, ids, args_auto, None, rows)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    args_num4 = SimpleNamespace(generation_server_check=4, max_new_tokens=8, judge_scope="answer", batch_size="4")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cli._check_served_against_transformers(model, Tok(), prompts, resps, ids, args_num4, None, rows)


def test_extract_served_check_and_post_release_oom_retry_single_mode(tiny_model_and_tokenizer, tiny, tmp_path,
                                                                     monkeypatch):
    """Issue #1509: extract propagates --batch-size 1 into served check (non-deferred & deferred), and post-release
    OOM retry passes provenance-pinned `extract_revision`, `trust_remote_code=None` (honoring env), and `device`."""
    from ablator import cli, cuda_oom, manifest as manifest_mod, served as served_mod

    monkeypatch.setattr(served_mod, "RELEASE_SETTLE_SECONDS", 0.5)
    model, tokenizer = tiny

    # 1. Non-deferred extract with --batch-size 1 must invoke local served check at batch_size=1 (NOT 8).
    run1 = tmp_path / "run_nondeferred"
    common1 = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run1), "--device", "cpu"]
    assert cli.main(["provenance", *common1]) == 0
    orig_gen_with_ids = cli._generate_with_ids
    local_check_bs: list[int] = []

    def spy_gen_with_ids(m, tok, prompts, max_new, bs, served_rows=None):
        if not getattr(m, "served_generation", False):
            local_check_bs.append(bs)
        return orig_gen_with_ids(m, tok, prompts, max_new, bs, served_rows=served_rows)

    monkeypatch.setattr(cli, "_generate_with_ids", spy_gen_with_ids)
    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer)) as fake:
        rc1 = cli.main([
            "extract", *common1, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
            "--max-new-tokens", "4", "--no-probe-budget", "--b1-empty", "unfiltered",
            "--batch-size", "1", "--generation-server", fake.url, "--generation-server-check", "4",
        ])
    assert rc1 == 0
    assert local_check_bs == [1]

    # 2. Deferred release + GPU-only OOM retry: passes pinned `extract_revision`, `trust_remote_code=None`, `device`.
    run2 = tmp_path / "run_deferred_retry"
    common2 = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run2), "--device", "cpu"]
    assert cli.main(["provenance", *common2]) == 0
    # Pin a distinct revision in provenance manifest while passing no --revision flag on CLI.
    man2 = manifest_mod.load(run2)
    man2["provenance"]["resolved_revision"] = "deadbeef0123456789"
    manifest_mod.write(run2, man2)

    flag = tmp_path / "stopped_retry"
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    monkeypatch.setenv(cuda_oom.RAM_LIMIT_BYTES_ENV, str(64 << 30))
    monkeypatch.setenv("ABULATOR_TRUST_REMOTE_CODE", "1")
    monkeypatch.setattr(cli, "pinned_commit", lambda *_a, **_kw: ({}, "deadbeef0123456789"))

    orig_load = cli.load_model_and_tokenizer
    load_attempts = [0]

    def flaky_load(model_ref, revision=None, device=None):
        load_attempts[0] += 1
        if load_attempts[0] == 1:
            raise cuda_oom.GpuOnlyLoadDoesNotFit("simulated post-release OOM")
        return orig_load(model_ref, None, device=device)

    est_calls: list[dict] = []
    turn_calls: list[dict] = []

    def spy_estimate(source, **kw):
        est_calls.append({"source": source, **kw})
        return 1024

    def spy_turn_offload(reason, **kw):
        turn_calls.append({"reason": reason, **kw})
        monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
        return {"cpu": "4096MiB"}

    monkeypatch.setattr(cli, "load_model_and_tokenizer", flaky_load)
    monkeypatch.setattr(cli, "load_tokenizer", lambda src, rev=None: tokenizer)
    monkeypatch.setattr(cli, "load_config_only", lambda src, rev=None: model)
    monkeypatch.setattr(cuda_oom, "estimate_model_weight_bytes", spy_estimate)
    monkeypatch.setattr(cuda_oom, "turn_offload_on_in_process", spy_turn_offload)
    local_check_bs.clear()

    with FakeServer(model, tokenizer, root=str(tiny_model_and_tokenizer), stop_flag=flag) as fake:
        rc2 = cli.main([
            "extract", *common2, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
            "--max-new-tokens", "4", "--no-probe-budget", "--b1-empty", "unfiltered",
            "--batch-size", "1", "--generation-server", fake.url,
            "--generation-server-release", f"touch {flag}",
            "--generation-server-check", "4",
        ])
    assert rc2 == 0
    assert load_attempts[0] == 2
    retry_est = [c for c in est_calls if "config" not in c]
    assert len(retry_est) == 1
    assert retry_est[0]["revision"] == "deadbeef0123456789"
    assert retry_est[0]["trust_remote_code"] is None  # does NOT override ABULATOR_TRUST_REMOTE_CODE=1 with False
    assert len(turn_calls) == 1
    assert turn_calls[0]["device"] == "cpu"
    assert turn_calls[0]["model_bytes"] == 1024
    assert local_check_bs == [1]
