"""Join single digits into spoken strings, with gaps, noise and a phone line.

What it is: pick a speaker, pick digits, join the clips with random gaps, add
noise at a chosen level, and maybe send it all down an 8 kHz phone line.

Why it exists in a voice agent: nobody has thousands of recorded serial numbers
with transcripts. Building them gives perfect labels and full control. The
price is that joined clips are easier than real speech: words never run
together, and there is no "oh" for zero and no "double five".

Deck slide: "Joined clips".
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from p08_saynumber import PHONE_RATE_HZ, SAMPLE_RATE_HZ, SPEECH_COMMANDS_DIR
from p08_saynumber.clips import SPLITS, by_speaker, fsdd, load_clips

GAP_MS = (50, 300)
LEAD_MS = 150                       # quiet before the first digit and after the last
SPEECH_RMS = 0.05
NOISE_PARTS = {"train": (0.0, 0.70), "val": (0.70, 0.85), "test": (0.85, 1.0)}
TRAIN_SNR_DB = (3.0, 25.0)
TRAIN_SPEED = (0.9, 1.1)
PHONE_SHARE = 0.5                   # share of training strings sent down the phone line
MU = 255.0


@dataclass(frozen=True)
class Spoken:
    audio: np.ndarray
    digits: str
    speaker: object
    starts_ms: tuple                # when each digit begins, known because we built it


@lru_cache(maxsize=None)
def noise_pool(split: str) -> tuple[np.ndarray, ...]:
    """Each noise file is cut in three, so test noise is never heard in training."""
    low, high = NOISE_PARTS[split]
    files = sorted((SPEECH_COMMANDS_DIR / "_background_noise_").glob("*.wav"))
    waves = [sf.read(f, dtype="float32")[0] for f in files]
    return tuple(w[int(low * len(w)):int(high * len(w))] for w in waves)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def add_noise(x: np.ndarray, snr_db: float, split: str, rng: np.random.Generator) -> np.ndarray:
    pool = noise_pool(split)
    noise = pool[rng.integers(len(pool))]
    noise = np.resize(np.roll(noise, -int(rng.integers(len(noise)))), len(x))
    return x + noise * rms(x) / rms(noise) * 10 ** (-snr_db / 20)


# 8 kHz and 8-bit mu-law, then back to 16 kHz so that one model takes both kinds of audio
def phone_line(x: np.ndarray) -> np.ndarray:
    low = np.clip(resample_poly(x, PHONE_RATE_HZ, SAMPLE_RATE_HZ), -1, 1)
    squeezed = np.sign(low) * np.log1p(MU * np.abs(low)) / np.log1p(MU)
    code = np.round((squeezed + 1) / 2 * MU)
    back = code / MU * 2 - 1
    opened = np.sign(back) * np.expm1(np.abs(back) * np.log1p(MU)) / MU
    return resample_poly(opened, SAMPLE_RATE_HZ, PHONE_RATE_HZ).astype(np.float32)


def change_speed(x: np.ndarray, speed: float) -> np.ndarray:
    """Faster and higher, or slower and lower, like a tape."""
    return np.interp(np.arange(0, len(x) - 1, speed), np.arange(len(x)), x).astype(np.float32)


# [S4] clips and gaps, end to end
def join(clips: list[np.ndarray], rng: np.random.Generator, gap_ms=GAP_MS) -> tuple[np.ndarray, tuple]:
    ms = SAMPLE_RATE_HZ // 1000
    parts, starts, at = [np.zeros(LEAD_MS * ms, np.float32)], [], LEAD_MS * ms
    for k, clip in enumerate(clips):
        starts.append(at / ms)
        gap = LEAD_MS if k == len(clips) - 1 else rng.uniform(*gap_ms)
        parts += [clip / rms(clip) * SPEECH_RMS, np.zeros(int(gap * ms), np.float32)]
        at += len(clip) + len(parts[-1])
    return np.concatenate(parts), tuple(starts)


def _clips_for(digits: str | None, length: int, split: str, rng) -> tuple[list, str, object]:
    """Without digits, the speaker comes first and only digits that person recorded are used."""
    if split == "fsdd":
        people, fetch = fsdd(), lambda clip: clip
    else:
        people, fetch = by_speaker(split, all_ten=digits is not None), load_clips().clip
    names = sorted(people)
    speaker = names[rng.integers(len(names))]
    mine = people[speaker]
    if digits is None:
        known = sorted(mine)
        digits = "".join(str(known[rng.integers(len(known))]) for _ in range(length))
    chosen = [mine[int(d)][rng.integers(len(mine[int(d)]))] for d in digits]
    return [fetch(c) for c in chosen], digits, speaker


def speak(split: str, rng: np.random.Generator, digits: str | None = None, lengths=(3, 8),
          snr_db: float | None = 20.0, phone: bool = False, speed: float = 1.0, gap_ms=GAP_MS) -> Spoken:
    """One spoken string. Pass digits to choose them, or lengths for random ones."""
    length = int(rng.integers(lengths[0], lengths[1] + 1))
    clips, digits, speaker = _clips_for(digits, length, split, rng)
    if speed != 1.0:
        clips = [change_speed(c, speed) for c in clips]
    x, starts = join(clips, rng, gap_ms)
    if snr_db is not None:
        x = add_noise(x, snr_db, "test" if split == "fsdd" else split, rng)
    return Spoken(phone_line(x) if phone else x, digits, speaker, starts)


def speak_for_training(split: str, rng: np.random.Generator, lengths) -> Spoken:
    """Random noise level, speed and line, so the model meets many conditions."""
    return speak(split, rng, lengths=lengths, snr_db=float(rng.uniform(*TRAIN_SNR_DB)),
                 phone=bool(rng.random() < PHONE_SHARE), speed=float(rng.uniform(*TRAIN_SPEED)))


assert set(NOISE_PARTS) == set(SPLITS)
