"""issue #1070: served generation submits all prompts in one complete() call (no chunk-boundary blocking)
and reuses thread-local HTTP keep-alive connections.

CPU only, with an in-process stub HTTP server and a tiny tokenizer.
"""
from __future__ import annotations

import http.server
import json
import threading
from transformers import AutoTokenizer

from ablator.generation import generate_batches
from ablator.served import Completion, ServedGeneration, _default_get, _default_post


def test_served_generate_batches_submits_all_prompts_in_one_complete_call(tiny_model_and_tokenizer):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    calls: list[int] = []

    class FakeServed:
        served_generation = True

        def complete(self, prompt_ids, max_new_tokens, tok):
            calls.append(len(prompt_ids))
            return [Completion(ids=[1, 2, 3][: (i % 3) + 1], ids_from="server", finish_reason="stop")
                    for i in range(len(prompt_ids))]

    prompts = [f"prompt {i}" for i in range(7)]
    batches = list(generate_batches(FakeServed(), tokenizer, prompts, max_new_tokens=8,
                                    batch_size=3, device="cpu", pad_token_id=0))
    # All 7 prompts went into one complete() call so concurrency is not stalled at batch_size=3 boundaries.
    assert calls == [7]
    # Still yields Batch slices of size 3, 3, 1 with original start offsets.
    assert [(b.start, len(b.texts), b.generated.shape[0]) for b in batches] == [(0, 3, 3), (3, 3, 3), (6, 1, 1)]


def test_default_post_and_get_reuse_keepalive_connection():
    accepted_sockets: set[tuple] = set()

    class KeepAliveHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_GET(self):
            accepted_sockets.add(self.client_address)
            payload = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            accepted_sockets.add(self.client_address)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            payload = json.dumps({"echo": body}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}"
        assert _default_get(url + "/v1/models", 5.0, {}) == {"ok": True}
        assert _default_post(url + "/v1/completions", {"n": 1}, 5.0, {}) == {"echo": {"n": 1}}
        assert _default_post(url + "/v1/completions", {"n": 2}, 5.0, {}) == {"echo": {"n": 2}}
        # All three requests on the same thread reused one TCP connection.
        assert len(accepted_sockets) == 1
    finally:
        server.shutdown()
        server.server_close()
