"""Read one WAV file: digits, rough times, and the record behind them.

What it is: the whole path for one recording. Any sample rate works.
Why it exists in a voice agent: this is the call the rest of the build exists for.

Deck slides: "Watch it run", "A real posteriorgram".
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf
import torch

from p08_saynumber import BLANK, HOP_MS, SAMPLE_RATE_HZ, to_digits, to_symbols
from p08_saynumber.batches import collate, features
from p08_saynumber.ctc import label_frames
from p08_saynumber.decoders import Reading, greedy, prefix_beam

SHORTEST_MS = 200


class Transcript(NamedTuple):
    digits: str
    readings: list[Reading]
    log_probs: np.ndarray       # frames x symbols
    frame_ms: float
    times_ms: list[float]       # where each digit's spike is


def read_wav(path: Path) -> np.ndarray:
    """Mono, 16 kHz."""
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if rate != SAMPLE_RATE_HZ:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(rate, SAMPLE_RATE_HZ)
        x = resample_poly(x, SAMPLE_RATE_HZ // g, rate // g).astype(np.float32)
    return x


def transcribe(model, audio: np.ndarray, beam: int = 8) -> Transcript:
    """Greedy when beam is 0, otherwise prefix beam search."""
    if len(audio) < SAMPLE_RATE_HZ * SHORTEST_MS // 1000:
        return Transcript("", [], np.zeros((0, 11)), 0.0, [])
    batch = collate([(features(audio), [0])])
    with torch.no_grad():
        log_probs, frames = model(batch.x, batch.frames)
    lp = log_probs[0, : int(frames[0])]
    readings = prefix_beam(lp, beam, BLANK) if beam else [greedy(lp, BLANK)]
    digits = to_digits(readings[0].label)
    frame_ms = HOP_MS * float(batch.frames[0]) / len(lp)
    spans = label_frames(lp, to_symbols(digits), BLANK) if digits else []
    return Transcript(digits, readings, lp.numpy(), frame_ms, [a * frame_ms for a, _ in spans])
