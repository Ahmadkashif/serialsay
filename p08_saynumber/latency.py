"""How long one call takes, stage by stage.

What it is: times each stage on the same calls, one at a time, and divides the
total by the length of the audio. That ratio is the real-time factor.

Why it exists in a voice agent: the technician is waiting. This model reads the
whole recording at once, so its wait starts when the caller stops talking.

Deck slide: "Results".
"""
from __future__ import annotations

import time

import numpy as np
import torch

from p08_saynumber import SAMPLE_RATE_HZ, store
from p08_saynumber.batches import collate, features
from p08_saynumber.decoders import greedy, prefix_beam
from p08_saynumber.evaluate import BEAM, spoken, words_for
from p08_saynumber.lookup import decide
from p08_saynumber.study import open_desk
from p08_saynumber.train import load_model

STAGES = ("features", "network", "greedy", "beam search", "lookup")
WARMUP_CALLS = 3


def measure(calls: int, threads: int) -> dict:
    model, margin = load_model("ctc"), store.load("margin")["chosen"]
    book, words = open_desk("serial", 10.0).book, words_for("serial")
    times, audio_s = {s: [] for s in STAGES}, []
    for k in range(calls + WARMUP_CALLS):
        audio = spoken("serial", k, words[k], 10.0, True).audio
        marks = [time.perf_counter()]
        batch = collate([(features(audio), [0])])
        marks.append(time.perf_counter())
        with torch.no_grad():
            log_probs = model(batch.x, batch.frames)[0][0]
        marks.append(time.perf_counter())
        greedy(log_probs)
        marks.append(time.perf_counter())
        readings = prefix_beam(log_probs, BEAM)
        marks.append(time.perf_counter())
        decide(readings, book, margin, log_probs)
        marks.append(time.perf_counter())
        if k >= WARMUP_CALLS:
            audio_s.append(len(audio) / SAMPLE_RATE_HZ)
            for name, a, b in zip(STAGES, marks, marks[1:]):
                times[name].append(1000 * (b - a))
    used = [sum(times[s][k] for s in STAGES if s != "greedy") for k in range(calls)]     # greedy is an extra
    return {"calls": calls, "threads": threads, "audio_s": float(np.median(audio_s)),
            "rtf": float(sum(used) / 1000 / sum(audio_s)), "total_ms": float(np.median(used)),
            "stages": {s: [float(np.median(v)), float(np.percentile(v, 95))] for s, v in times.items()}}
