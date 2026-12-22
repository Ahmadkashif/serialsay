"""Small helpers for tidy printouts, and for playing sound."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from p08_saynumber import SAMPLE_RATE_HZ

WIDTH = 78


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def kv(name: str, value) -> None:
    print(f"{name:<50} {value}")


def pct(v: float, places: int = 1) -> str:
    return f"{100 * v:.{places}f}%"


def span(low_high) -> str:
    return f"{100 * low_high[0]:.0f}% to {100 * low_high[1]:.0f}%"


def table(head: list[str], rows: list[list]) -> None:
    """First column left, the rest right."""
    cells = [[str(c) for c in row] for row in [head] + rows]
    widths = [max(len(r[k]) for r in cells) for k in range(len(head))]
    for i, row in enumerate(cells):
        print("  ".join(c.ljust(w) if k == 0 else c.rjust(w) for k, (c, w) in enumerate(zip(row, widths))).rstrip())
        if i == 0:
            print("  ".join("-" * w for w in widths))


def save_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE_HZ) -> Path:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.abs(audio).max()) or 1.0
    sf.write(path, audio * min(1.0, 0.9 / peak), rate, subtype="PCM_16")
    return path


def play(path: Path, wanted: bool = True) -> None:
    """Through aplay if there is one. The file's name is printed either way."""
    print(f"  audio: {path.name}")
    if wanted and shutil.which("aplay"):
        subprocess.run(["aplay", "-q", str(path)], check=False)
