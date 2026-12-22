"""Write the data and audio behind the deck's widgets.

What it is: one JavaScript file with real frame scores, attention weights,
training curves and result tables, plus a few short WAV files.
Why it exists in a voice agent: the deck moves real numbers from this build, not
made-up ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from p08_saynumber import PHONE_RATE_HZ, SAMPLE_RATE_HZ, SEED, store, to_digits
from p08_saynumber.batches import collate, features
from p08_saynumber.console import save_wav
from p08_saynumber.demo import Picked, path_text, pick_all
from p08_saynumber.evaluate import listen, spoken, words_for
from p08_saynumber.make_digit_strings import add_noise, speak
from p08_saynumber.records import plan_calls
from p08_saynumber.train import load_model

ENVELOPE_POINTS = 240
LOOKUP_SERIALS = 400
CURVE_POINTS = 125


def _round(values, places: int = 3) -> list:
    return np.round(np.asarray(values, dtype=float), places).tolist()


def _envelope(x: np.ndarray) -> list:
    parts = np.array_split(np.abs(x), ENVELOPE_POINTS)
    return _round([p.max() for p in parts], 4)


def _string_example() -> dict:
    """The same string without noise, and the noise alone at 0 dB, so the page can mix them."""
    quiet = speak("test", np.random.default_rng(SEED), digits="4155029", snr_db=None)
    noisy = add_noise(quiet.audio, 0.0, "test", np.random.default_rng(SEED + 1))
    return {"digits": quiet.digits, "voice": _envelope(quiet.audio), "noise": _envelope(noisy - quiet.audio),
            "starts": _round([s * SAMPLE_RATE_HZ / 1000 / len(quiet.audio) for s in quiet.starts_ms])}


def _call(call: Picked) -> dict:
    d = call.decision
    return {"said": call.said, "heard": d.heard, "snr": call.snr_db, "action": d.action, "margin": round(d.margin, 2),
            "near": [list(c) for c in d.candidates], "path": path_text(call.scores),
            "probs": _round(np.exp(call.scores), 3)}


def _attention(name: str, k: int, model: str) -> dict:
    said = words_for(name)[k]
    batch = collate([(features(spoken(name, k, said, 20.0, False).audio), [0])])
    written = load_model(model).write(batch.x, batch.frames)[0]
    return {"said": said, "heard": to_digits(written.symbols), "weights": _round(written.weights, 3)}


def _attention_examples() -> list[dict]:
    """One good answer on a familiar length, and the first wrong one on a longer string."""
    short = listen("attention-short", "short", 20.0, False)[0]
    long = listen("attention-short", "long", 20.0, False)[0]
    good = next(k for k, h in enumerate(short) if h.greedy == h.said and len(h.said) == 6)
    bad = next(k for k, h in enumerate(long) if h.greedy != h.said)
    return [_attention("short", good, "attention-short"), _attention("long", bad, "attention-short")]


def _clipping() -> list[dict]:
    rows = []
    for encoder in ("gru", "rnn"):
        for t in store.load(f"clipping_{encoder}"):
            groups = np.array_split(np.array(t["loss"]), min(CURVE_POINTS, len(t["loss"])))
            rows.append({k: t[k] for k in ("encoder", "clip", "seed", "cer")} | {"loss": _round([g.max() for g in groups])})
    return rows


def write(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    calls = pick_all(store.load("margin")["chosen"])
    for name, call in calls.items():
        save_wav(out / "audio" / f"{name}.wav", resample_poly(call.audio(), PHONE_RATE_HZ, SAMPLE_RATE_HZ), PHONE_RATE_HZ)
    torch.manual_seed(SEED)
    runs = sorted(plan_calls("runs", 600, SEED)[1])
    desk = store.load("desk")
    data = {
        "string": _string_example(), "calls": {k: _call(c) for k, c in calls.items()},
        "reach": {k: _round(np.log10(np.maximum(v, 1e-30)), 2) for k, v in store.load("cells").items()},
        "clipping": _clipping(), "attention": _attention_examples(),
        "lengths": {m: {n: [round(v["cer"], 4), round(v["exact"], 4)] for n, v in s["by_length"].items()}
                    for m, s in store.load("lengths").items()},
        "scores": {m: {k: [s["cer"], s["cer_range"], s["exact"], s["exact_range"]]
                       for k, s in store.load(f"eval_{m}").items()} for m in ("ctc", "attention")},
        "curves": {k: desk[k]["curve"] for k in ("serial", "runs", "runs+check")}, "margin": desk["margin"],
        "density": store.load("density"), "serials": runs[:LOOKUP_SERIALS],
    }
    (out / "data.js").write_text("/* Written by ./vl -m p08_saynumber deck-data. */\nwindow.P08="
                                 + json.dumps(data, separators=(",", ":")) + ";\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"wrote {size / 1000:.0f} KB and {len(calls)} clips")
