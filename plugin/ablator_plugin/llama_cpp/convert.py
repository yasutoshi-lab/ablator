"""A Hugging Face checkpoint converted to one GGUF with the vendored llama.cpp (issue #778).

The weights stay BF16 by default: the comparison between a base model and its edit holds only when both are served at
the precision they were measured at. A host that cannot hold the BF16 weights can ask for Q8_0, which is another model
to measure, not the BF16 one read faster: the type is in the file's name and in its sidecar, so a server record and a
card name which one was read (issue #819). Q4_K_M is made the same way but in two steps: the checkpoint's BF16 GGUF is
written first and `llama-quantize` reads it, so the 4-bit weights are rounded once from BF16 (issue #826). The file is named by the repository and the
revision it came from, and a sidecar records both and the llama.cpp commit that converted it, so a GGUF is never
read as another revision's. A local directory (an edited artifact) is named by its path and by the digest of its
files' content hashes, the ones a save records, so a GGUF of it is tied to the save that wrote it.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from .engine import LlamaCpp

OUTTYPE = "bf16"
# The types `convert_hf_to_gguf.py` writes on its own, by the name it takes and the one a file is named by (issue #819).
DIRECT = {"bf16": "BF16", "q8_0": "Q8_0"}
# The types `llama-quantize` makes from the BF16 GGUF, by the name the CLI takes and the one `llama-quantize` takes and a
# file is named by (issue #826).
QUANTIZED = {"q4_k_m": "Q4_K_M"}
OUTTYPES = {**DIRECT, **QUANTIZED}


def _type_name(outtype: str) -> str:
    if outtype not in OUTTYPES:
        raise ValueError(f"outtype {outtype!r}: one of {', '.join(OUTTYPES)}")
    return OUTTYPES[outtype]
# What a sidecar records beside the conversion it names: the file it describes, for a quantized type the BF16 file
# it was made from, and for a local checkpoint the digest of its tokenizer/config files so consumers like strata can
# verify the tokenizer without re-hashing multi-GB weight shards (issue #826, issue #1078).
RECORDED = ("file", "quantized_from", "tokenizer_digest")
TOKENIZER_SIDE_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "chat_template.jinja", "chat_template.json",
    "tokenizer.model", "vocab.json", "merges.txt", "vocab.txt", "spiece.model",
)
FULL_REVISION = re.compile(r"[0-9a-f]{40}")


def tokenizer_content_digest(directory: Path, hashes: dict[str, str] | None = None) -> str:
    """Content digest of only the tokenizer/config files in a local checkpoint directory (issue #1078)."""
    from ablator.artifacts import content_digest, hash_file

    directory = Path(directory)
    if hashes is not None:
        sub = {name: hashes[name] for name in TOKENIZER_SIDE_FILES if name in hashes}
    else:
        sub = {}
        for name in TOKENIZER_SIDE_FILES:
            p = directory / name
            if p.is_file():
                sub[name] = hash_file(p)
    return content_digest(sub)


def gguf_path(out_dir: Path, repo: str, revision: str, outtype: str = OUTTYPE) -> Path:
    return Path(out_dir) / repo.replace("/", "--") / f"{revision}-{_type_name(outtype)}.gguf"


def sidecar(gguf: Path) -> Path:
    return gguf.with_suffix(".json")


def fingerprint(gguf: Path) -> dict | None:
    """The file as the filesystem names it: its size, its inode and the time it was last written. A file written or
    replaced after its conversion has another, so the sidecar's source is not read for it (review round 12)."""
    try:
        st = Path(gguf).stat()
    except OSError:
        return None
    return {"size": st.st_size, "inode": st.st_ino, "device": st.st_dev, "mtime_ns": st.st_mtime_ns}


def verified_source(gguf: Path) -> dict | None:
    """The sidecar's source when the file is still the one the conversion wrote, else None."""
    made_from = read_source(gguf)
    if not made_from or made_from.get("file") is None or made_from.get("file") != fingerprint(gguf):
        return None
    return made_from


def read_source(gguf: Path) -> dict | None:
    """The repository, revision and converter a GGUF was made from, as its sidecar names them."""
    try:
        data = json.loads(sidecar(gguf).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def convert(engine: LlamaCpp, repo: str, revision: str, out_dir: Path, *, run: Callable = subprocess.run,
            snapshot: Callable | None = None, echo: Callable[[str], None] = print, outtype: str = OUTTYPE) -> Path:
    """The GGUF of ``repo`` at ``revision`` in ``outtype``: converted once, then read from ``out_dir``."""
    out = gguf_path(out_dir, repo, revision, outtype)
    if not FULL_REVISION.fullmatch(revision):
        raise ValueError(f"revision {revision!r}: a GGUF is named by the full 40-character commit it was converted "
                         "from, since a branch or a tag can come to name other weights")

    def source() -> Path:
        fetch = snapshot
        if fetch is None:
            from huggingface_hub import snapshot_download as fetch
        return Path(fetch(repo_id=repo, revision=revision))

    base = None
    if outtype in QUANTIZED:
        base = lambda: convert(engine, repo, revision, out_dir, run=run, snapshot=snapshot, echo=echo)
    return _convert(engine, out, repo, revision, source, run=run, echo=echo, outtype=outtype, base=base)


def convert_local(engine: LlamaCpp, directory: Path, out_dir: Path, *, run: Callable = subprocess.run,
                  echo: Callable[[str], None] = print, outtype: str = OUTTYPE,
                  _precomputed: tuple[str, str] | None = None) -> Path:
    """The GGUF of a local checkpoint directory in ``outtype``, named by its path and the digest of its content."""
    from ablator.artifacts import artifact_hashes, content_digest

    type_name = _type_name(outtype)
    directory = Path(directory).resolve()
    if not (directory / "config.json").is_file():
        raise ValueError(f"{directory} holds no config.json, so it is not a checkpoint to convert")
    if _precomputed is not None:
        digest, tok_digest = _precomputed
    else:
        hashes = artifact_hashes(directory)
        digest = content_digest(hashes)
        tok_digest = tokenizer_content_digest(directory, hashes)
    # The path is part of the key: two directories with one name and one content are two checkpoints, each named
    # by its own path in its sidecar (review round 3).
    import hashlib

    key = f"local--{directory.name}-{hashlib.sha256(str(directory).encode()).hexdigest()[:12]}"
    out = Path(out_dir) / key / f"{digest.split(':', 1)[1][:16]}-{type_name}.gguf"

    def unchanged(partial: Path) -> None:
        # The directory is read while the conversion runs; a save that wrote it meanwhile leaves a file of mixed
        # content under the digest read before, so the content is read again after it (review round 4).
        if content_digest(artifact_hashes(directory)) != digest:
            raise RuntimeError(f"{directory} changed while it was converted; convert it again once it is written")

    base = None
    if outtype in QUANTIZED:
        base = lambda: convert_local(engine, directory, out_dir, run=run, echo=echo,
                                     _precomputed=(digest, tok_digest))
    return _convert(engine, out, str(directory), digest, lambda: directory, run=run, echo=echo, check=unchanged,
                    outtype=outtype, base=base, extra_recorded={"tokenizer_digest": tok_digest})


def converted_by(converter) -> dict | None:
    """What decides a conversion's output: the engine and the pinned commit, not the cards the build was made for
    (issue #858). The BF16 and Q8_0 files come from `convert_hf_to_gguf.py` and the 4-bit one from `llama-quantize`,
    neither of which reads the CUDA kernels the cards select, so a rebuild for other cards converts the same file. The
    sidecar still names the whole build, as a record of what converted it."""
    if not isinstance(converter, dict):
        return None
    return {key: converter.get(key) for key in ("engine", "commit")}


def same_conversion(have: dict, want: dict, keys) -> bool:
    """Whether a sidecar names the conversion `want` asks for, on `keys`, the converter read by `converted_by`."""
    return all((converted_by(have.get(k)) == converted_by(want.get(k))) if k == "converter" else have.get(k) == want.get(k)
               for k in keys)


def _convert(engine: LlamaCpp, out: Path, repo: str, revision: str, source: Callable[[], Path], *,
             run: Callable, echo: Callable[[str], None], check: Callable[[Path], None] | None = None,
             outtype: str = OUTTYPE, base: Callable[[], Path] | None = None,
             extra_recorded: dict | None = None) -> Path:
    """``base``, for a quantized type, is the BF16 GGUF of the same checkpoint, converted first when it is missing."""
    want = {"repo": repo, "revision": revision, "outtype": outtype, "converter": engine.describe()}
    out.parent.mkdir(parents=True, exist_ok=True)
    # One conversion per output at a time: a second caller waits on the lock, then reads the file the first one
    # finished instead of writing beside it.
    with open(out.with_name(out.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            have = read_source(out)
            # The sidecar names the same conversion on the same keys: no key beyond what is recorded, and the
            # converter read on what decides the output (issue #858).
            if have is not None and set(have) - set(RECORDED) == set(want) and same_conversion(have, want, want):
                if "file" not in have:
                    # A sidecar from before the file was named in it: the file is still read, but nothing ties it to
                    # the sidecar's checkpoint, so a server reading it records no source (review rounds 13 and 14).
                    echo(f"{out}: converted before its sidecar named the file, so its source is not verified; "
                         "remove it and convert again for a server record that names the checkpoint")
                    return out
                elif have.get("file") != fingerprint(out):
                    raise RuntimeError(f"{out} was written after its conversion; remove it to convert again")
                if check is not None:
                    check(out)  # the content read before the lock is still the content (review round 6)
                echo(f"{out}: already converted")
                return out
            raise RuntimeError(f"{out} exists but its sidecar names {have}, not {want}; remove it to convert again")
        partial = out.with_name(f"{out.name}.{os.getpid()}.partial")
        partial.unlink(missing_ok=True)
        made_from = {}
        if outtype in QUANTIZED:
            bf16 = base()
            have = verified_source(bf16)
            if not have or not same_conversion(have, dict(want, outtype=OUTTYPE),
                                               ("repo", "revision", "outtype", "converter")):
                # A BF16 file whose sidecar does not name it, or names another checkpoint, is not one the 4-bit file
                # can name as its source (issue #826 review round 1).
                raise RuntimeError(f"{bf16} is not a verified BF16 conversion of {repo}@{revision[:19]}; remove it "
                                   "and its sidecar to convert again")
            # The BF16 file is named in the sidecar with its own fingerprint, so the 4-bit file is tied to the BF16
            # weights it was rounded from (issue #826).
            # The fingerprint is the one its sidecar was verified against, not one read again after it, so a file
            # replaced in between fails the check after quantization (review round 3).
            made_from = {"quantized_from": {"gguf": bf16.name, "file": have["file"]}}
            src = bf16
            cmd = [str(engine.program("llama-quantize")), str(bf16), str(partial), QUANTIZED[outtype]]
            echo(f"quantizing {bf16} to {out}")
        else:
            src = source()
            cmd = [str(engine.python), str(engine.root / "convert_hf_to_gguf.py"), str(src),
                   "--outtype", outtype, "--outfile", str(partial)]
            echo(f"converting {repo}@{revision[:19]} to {out}")
        res = run(cmd)
        if res.returncode != 0 or not partial.exists():
            partial.unlink(missing_ok=True)
            tool = "llama-quantize" if outtype in QUANTIZED else "convert_hf_to_gguf.py"
            raise RuntimeError(f"{tool} exited {res.returncode} on {src}")
        if made_from and fingerprint(src) != made_from["quantized_from"]["file"]:
            # The BF16 file was written or replaced while it was read, so the 4-bit file may hold other or mixed
            # weights than the ones its sidecar would name (issue #826 review round 2).
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"{src} changed while it was quantized; quantize it again once it is written")
        if check is not None:
            try:
                check(partial)
            except Exception:
                partial.unlink(missing_ok=True)
                raise
        # The sidecar is written before the file takes its name, so a GGUF under its final name always has one.
        recorded = {**(extra_recorded or {}), **made_from}
        sidecar(out).write_text(json.dumps({**want, **recorded}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        partial.rename(out)
        # The sidecar then names the file it describes, so a file written or replaced after it is not read as the
        # conversion (review round 12).
        _name_file(out, {**want, **recorded})
        return out


def _name_file(out: Path, want: dict) -> None:
    named = sidecar(out).with_name(sidecar(out).name + ".partial")
    named.write_text(json.dumps({**want, "file": fingerprint(out)}, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    named.rename(sidecar(out))
