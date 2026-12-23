"""P8 Say Your Number (Serialsay): hear a serial number, find the build record.

What it is: speech recognition for strings of spoken digits, with the CTC loss
written from scratch, an attention model beside it, and a lookup that never
opens a record it isn't sure about.

Why it exists in a voice agent: callers read out account numbers, serials and
codes. The agent has to turn sound into digits without being told where each
digit starts.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
DATA_DIR = PROJECT_DIR / "data"
CACHE_DIR = DATA_DIR / "p08_cache"
SPEECH_COMMANDS_DIR = DATA_DIR / "speech_commands_v0.02"
FSDD_DIR = DATA_DIR / "fsdd" / "recordings"

SAMPLE_RATE_HZ = 16_000
PHONE_RATE_HZ = 8_000
WINDOW_MS = 25
HOP_MS = 10
N_MELS = 40
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
BLANK = 0                      # symbol 0 is the CTC blank, so digit d is symbol d + 1
N_SYMBOLS = 1 + len(DIGIT_WORDS)
SEED = 8


def cap_threads(n: int) -> None:
    """Cap NumPy and PyTorch at n threads. Environment variables alone are not enough."""
    import torch
    from threadpoolctl import threadpool_limits
    cap_threads.keep = threadpool_limits(n)     # kept alive, or the cap would be lifted
    torch.set_num_threads(n)


def to_symbols(digits: str) -> list[int]:
    return [int(c) + 1 for c in digits]


def to_digits(symbols) -> str:
    return "".join(str(int(s) - 1) for s in symbols)


def window_held_by_other(owner: str = "voice-stack-worker-2") -> bool:
    """True while another worker holds the shared machine's quiet window."""
    lock = PROJECT_DIR.parent / ".quiet-window"
    if not lock.exists():
        return False
    note = lock / "owner.txt"
    return owner not in (note.read_text() if note.exists() else "")
