"""Reading a JSON-lines file one record per line.

A record written with `ensure_ascii=False` can carry U+2028, U+2029 or another character that `str.splitlines()`
treats as a line break, though JSON allows it unescaped inside a string. A JSONL file is split on the newline its
writer put between records, so such a record stays one line (issue #882; PR #349 review round 4 for a child's
stdout).
"""
from __future__ import annotations

from pathlib import Path


def lines(text: str) -> list[str]:
    """The lines of ``text``, split on ``\\n`` only. A ``\\r`` before it is dropped, as a JSON value never ends in
    one."""
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


def read_lines(path: Path | str, **read_text) -> list[str]:
    """The lines of the file at ``path``, read as UTF-8 unless ``read_text`` names otherwise."""
    read_text.setdefault("encoding", "utf-8")
    return lines(Path(path).read_text(**read_text))
