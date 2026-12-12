"""issue #778: a server a launcher started is read by the engine and the checkpoint its record names."""
from __future__ import annotations

from ablator import publish

ENGINE = {"engine": "llama.cpp", "commit": "b" * 40, "gpu_archs": "86", "gguf": "/g/base.gguf",
          "source": {"repo": "org/m", "revision": "a" * 40, "outtype": "bf16",
                     "converter": {"engine": "llama.cpp", "commit": "b" * 40}}}


def side(args, engine=None):
    server = {"model_id": "m", "args": args}
    if engine is not None:
        server["engine"] = engine
    return {"server": server}


def test_the_served_commit_is_the_one_the_gguf_was_converted_from():
    assert publish.served_revision(side(["-m", "/g/base.gguf"], ENGINE)) == "a" * 40
    # a --revision flag still answers first, and a server with neither names none
    assert publish.served_revision(side(["--revision", "c" * 40], ENGINE)) == "c" * 40
    assert publish.served_revision(side(["-m", "/g/base.gguf"])) is None


def test_the_weight_flags_differ_by_design_and_the_engine_is_compared():
    base = side(["-m", "/g/base.gguf", "--alias", "base", "-c", "8"], ENGINE)
    edited = side(["-m", "/g/edited.gguf", "--alias=edited", "-c", "8"], {**ENGINE, "gguf": "/g/edited.gguf"})
    assert publish.server_settings(base) == publish.server_settings(edited)
    rebuilt = side(["-m", "/g/edited.gguf", "-c", "8"], {**ENGINE, "commit": "d" * 40})
    assert publish.server_settings(base) != publish.server_settings(rebuilt)
    other_type = side(["-m", "/g/edited.gguf", "-c", "8"], {**ENGINE, "source": {**ENGINE["source"], "outtype": "q8_0"}})
    assert publish.server_settings(base) != publish.server_settings(other_type)
    reconverted = side(["-m", "/g/edited.gguf", "-c", "8"],
                       {**ENGINE, "source": {**ENGINE["source"], "converter": {"engine": "llama.cpp",
                                                                               "commit": "e" * 40}}})
    assert publish.server_settings(base) != publish.server_settings(reconverted)
    other_cards = side(["-m", "/g/edited.gguf", "-c", "8"], {**ENGINE, "gpu_archs": "89"})
    assert publish.server_settings(base) != publish.server_settings(other_cards)
    # a server with no engine record reads as before: only the commit is left out, and a file or an alias the
    # record cannot check stays a setting the sides are compared on
    assert publish.server_settings(side(["--revision", "a" * 40, "--max-model-len", "8"])) == ["--max-model-len", "8"]
    assert publish.server_settings(side(["--model", "x", "--alias", "a"])) == ["--model", "x", "--alias", "a"]


def test_the_saved_digest_is_the_latest_writes_or_none():
    from ablator.artifacts import content_digest

    older = {"event": "save", "status": "ok", "details": {"hashes": {"a": "1"}}}
    newer = {"event": "save", "status": "ok", "details": {"sizes": {"a": 1}}}
    assert publish.saved_digest({"events": [older]}) == content_digest({"a": "1"})
    # the latest write recorded no hashes: no digest, not the older write's
    assert publish.saved_digest({"events": [older, newer]}) is None
