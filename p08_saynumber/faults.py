"""Planted mistakes, and the clue each one leaves.

What it is: seven faults that really happen, each run beside the healthy
version. None of them crashes, which is why the clues matter.

Why it exists in a voice agent: recognizers mostly fail by being quietly wrong.

Deck slide: "Break it".
"""
from __future__ import annotations

import math

import numpy as np
import torch

from p08_saynumber import SEED, ctc
from p08_saynumber.batches import store_for
from p08_saynumber.console import kv, pct


# [S22] each fault prints healthy against broken, and returns both
def no_blank(args) -> dict:
    """Merge repeats with no blank to keep real doubles apart."""
    path = [6, 6, 0, 6, 1, 1]
    healthy, broken = ctc.collapse(path), ctc.collapse([p for p in path if p != 0])
    say = lambda label: "".join(str(s - 1) for s in label)
    kv("with a blank between the fives", say(healthy))
    kv("without it", say(broken))
    return {"healthy": say(healthy), "broken": say(broken)}


def too_much_stride(args) -> dict:
    """A stride so big that there are fewer frames than digits."""
    label, frames = [d + 1 for d in (5, 5, 0, 2, 9, 1, 8, 3)], 240        # 8 digits in 2.4 seconds
    out = {}
    for stride in (4, 32):
        left = math.ceil(frames / stride)
        scores = torch.zeros(left, 11).log_softmax(-1)
        loss = float(-ctc.log_prob(scores, label))
        out[stride] = loss if loss < -ctc.IMPOSSIBLE / 2 else math.inf       # no path at all
        kv(f"stride {stride}: {left} frames for {ctc.frames_needed(label)} needed, loss", f"{out[stride]:.1f}")
    return {"healthy": round(out[4], 2), "broken": "infinite" if math.isinf(out[32]) else round(out[32], 2)}


def no_log(args) -> dict:
    """Multiply plain probabilities along a long call."""
    frames, p = 1200, 0.5
    plain = float(np.prod(np.full(frames, p)))
    logged = frames * math.log(p)
    kv(f"{frames} frames at {p}, multiplied", plain)
    kv("the same in logs", f"{logged:.1f}")
    return {"healthy": round(logged, 1), "broken": plain}


def _padded_batch(count: int = 40):
    from p08_saynumber.batches import collate
    from p08_saynumber.train import LONG, VAL_STRINGS
    store = store_for("val", LONG, VAL_STRINGS)
    order = np.argsort(store.frames)
    mixed = np.concatenate([order[: count - 2], order[-2:]])        # short strings beside the two longest
    return collate([store.item(int(i)) for i in mixed])


def no_mask(args) -> dict:
    """Let attention look at the padding."""
    from p08_saynumber.edit import cer
    from p08_saynumber.train import load_model
    model, batch = load_model("attention"), _padded_batch()
    refs = [row[:n].tolist() for row, n in zip(batch.targets, batch.lengths)]
    out = {use: cer(refs, [w.symbols for w in model.write(batch.x, batch.frames, use_mask=use)])
           for use in (True, False)}
    ends = -(-batch.frames // 4)
    looks = model.write(batch.x, batch.frames, use_mask=False)
    leaked = float(np.mean([float(w.weights[:, int(e):].sum(1).mean()) for w, e in zip(looks, ends) if w.symbols]))
    kv("CER with the mask", pct(out[True]))
    kv("CER without it", pct(out[False]))
    kv("share of attention on frames that don't exist", pct(leaked, 2))
    return {"healthy": out[True], "broken": out[False], "leaked": leaked}


def no_clipping(args) -> dict:
    """Train fast without a cap on the step."""
    from p08_saynumber import store
    from p08_saynumber.report import clipping_rows
    rows = clipping_rows([r for name in ("gru", "rnn") for r in store.load(f"clipping_{name}")])
    for r in rows:
        kv(f"{r['encoder']}, clip {r['clip'] or 'off'}: loss at the end, 3 seeds", r["ends"])
    return {"rows": rows}


def speaker_leak(args) -> dict:
    """Score the model on people it was trained on."""
    from p08_saynumber.edit import cer
    from p08_saynumber.make_digit_strings import speak
    from p08_saynumber.train import load_model
    from p08_saynumber.transcribe import transcribe
    model, out = load_model("ctc"), {}
    for split in ("train", "test"):
        rng, refs, hyps = np.random.default_rng(SEED), [], []
        for _ in range(200):
            digits = "".join(map(str, rng.integers(0, 10, 10)))
            spoken = speak(split, rng, digits=digits, snr_db=10.0)
            refs.append(digits), hyps.append(transcribe(model, spoken.audio, beam=0).digits)
        out[split] = cer(refs, hyps)
        kv(f"CER on 200 strings from {split} speakers, 10 dB", pct(out[split]))
    return {"healthy": out["test"], "broken": out["train"]}


def open_nearest(args) -> dict:
    """Skip the question and open the closest record."""
    from p08_saynumber import store
    from p08_saynumber.study import open_desk, open_nearest as run, summary
    margin, rows = store.load("margin")["chosen"], {"calls": 0, "wrong": 0, "safe": 0, "strangers": 0, "missing": 0}
    for snr in (20.0, 10.0, 5.0):
        desk = open_desk("serial", snr)
        trap, safe = run(desk), summary(desk, margin)
        rows["calls"] += trap["calls"]
        rows["wrong"] += trap["wrong"]
        rows["safe"] += safe["wrong_opened"]["count"]
        rows["strangers"] += trap["strangers"]
        rows["missing"] += trap["not_on_file"]
    kv("wrong record opened when it asks", pct(rows["safe"] / rows["calls"]))
    kv("wrong record opened when it doesn't", pct(rows["wrong"] / rows["calls"]))
    kv("callers not on file who got someone else's record", pct(rows["strangers"] / rows["missing"]))
    return rows


FAULTS = {"no-blank": no_blank, "too-much-stride": too_much_stride, "no-log": no_log, "no-mask": no_mask,
          "no-clipping": no_clipping, "speaker-leak": speaker_leak, "open-nearest": open_nearest}
