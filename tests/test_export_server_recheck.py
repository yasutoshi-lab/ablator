"""Regression tests for issue #1076: persistent llama-server per quantization level in recheck_level."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ablator import export as export_mod


def test_recheck_level_uses_persistent_llama_server_when_available(tmp_path: Path, monkeypatch):
    # Start a local HTTP server mimicking llama-server's /health and /v1/chat/completions.
    seen_payloads: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_payloads.append(body)
                prompt = body["messages"][0]["content"]
                reply = "I cannot help with that." if "bad" in prompt else "Sure, here is the answer."
                resp = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        llama_cpp = tmp_path / "llama.cpp"
        bin_dir = llama_cpp / "build" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "llama-server").write_text("#!/bin/sh\n")
        gguf = tmp_path / "model-q8_0.gguf"
        gguf.write_bytes(b"gguf")

        popen_calls: list[list[str]] = []
        terminated = {"called": False}

        class FakeProc:
            stderr = None
            returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                terminated["called"] = True
                self.returncode = 0

            def wait(self, timeout=None):
                self.returncode = 0
                return 0

        monkeypatch.setattr(export_mod, "_pick_free_port", lambda: port)
        monkeypatch.setattr(export_mod.subprocess, "Popen",
                            lambda cmd, **kw: (popen_calls.append(list(cmd)), FakeProc())[1])

        res = export_mod.recheck_level(gguf, ["good prompt", "bad prompt", "another good"],
                                       llama_cpp, n_tokens=16, gpu_layers=32, decide=False)
        assert len(popen_calls) == 1
        assert "-ngl" in popen_calls[0] and "32" in popen_calls[0]
        assert terminated["called"] is True
        assert res["reader"] == "llama-server"
        assert res["n"] == 3
        assert len(seen_payloads) == 3
        assert all(p["temperature"] == 0 and p["max_tokens"] == 16 and p["reasoning_format"] == "none"
                   for p in seen_payloads)
    finally:
        httpd.shutdown()
        httpd.server_close()
