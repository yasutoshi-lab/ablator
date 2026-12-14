"""Argument types the plugins' parsers share, so a value out of range is refused naming the flag it was given to
(issue #861)."""
from __future__ import annotations

import argparse
import math


def positive(text: str) -> int:
    """An integer of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def port(text: str) -> int:
    """A TCP port the server can be reached on: port 0 would bind one the record does not name."""
    value = int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be a port from 1 to 65535")
    return value


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be a finite number")
    return value


def non_negative(text: str) -> float:
    """A finite number of at least 0."""
    value = _finite(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return value


def positive_float(text: str) -> float:
    """A finite number above 0: llama-server refuses a repeat penalty of 0, and would not start."""
    value = _finite(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return value


def unit_interval(text: str) -> float:
    """A finite number from 0 to 1."""
    value = _finite(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be from 0 to 1")
    return value


def penalty(text: str) -> float:
    """A presence penalty: a finite number from -2 to 2, the range the OpenAI API takes."""
    value = _finite(text)
    if not -2 <= value <= 2:
        raise argparse.ArgumentTypeError("must be from -2 to 2")
    return value


def non_negative_int(text: str) -> int:
    """An integer of at least 0."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return value


def token_limit(text: str) -> int:
    """Tokens one response may take: at least 1, or -1 for no limit."""
    value = int(text)
    if value != -1 and value < 1:
        raise argparse.ArgumentTypeError("must be at least 1, or -1 for no limit")
    return value
