"""Features and batches: log-mel frames, padding, masks and length buckets.

What it is: audio becomes 40 log-mel bands every 10 ms. Strings of different
lengths are padded to the longest in the batch, and the true lengths travel
with them so that padding is never mistaken for sound.

Why it exists in a voice agent: calls have every length. Grouping similar
lengths wastes less time on padding.

Deck slide: "The model".
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Iterator, NamedTuple

import librosa
import numpy as np
import torch

from p08_saynumber import CACHE_DIR, HOP_MS, N_MELS, SAMPLE_RATE_HZ, SEED, WINDOW_MS, cap_threads, to_symbols
from p08_saynumber.make_digit_strings import speak_for_training

LOG_FLOOR = 1e-6
SPREAD = 2.0                    # rough spread of log-mel values, so that inputs are near size 1
BUCKET_BATCHES = 20
HOP = SAMPLE_RATE_HZ * HOP_MS // 1000
WINDOW = SAMPLE_RATE_HZ * WINDOW_MS // 1000


class Batch(NamedTuple):
    x: torch.Tensor             # batch x frames x mels, padded with 0
    frames: torch.Tensor
    targets: torch.Tensor       # batch x longest label, padded with 0
    lengths: torch.Tensor


@lru_cache(maxsize=1)
def _mel_bank() -> torch.Tensor:
    return torch.from_numpy(librosa.filters.mel(sr=SAMPLE_RATE_HZ, n_fft=WINDOW, n_mels=N_MELS).astype(np.float32))


def features(audio: np.ndarray) -> torch.Tensor:
    """frames x mels. Each band's average is taken out, which removes the line's own colour."""
    spec = torch.stft(torch.from_numpy(np.ascontiguousarray(audio, np.float32)), WINDOW, HOP,
                      window=torch.hann_window(WINDOW), return_complex=True).abs() ** 2
    mel = torch.log(_mel_bank() @ spec + LOG_FLOOR).T
    return (mel - mel.mean(0)) / SPREAD


def collate(items: list[tuple[torch.Tensor, list[int]]]) -> Batch:
    frames = torch.tensor([len(x) for x, _ in items])
    lengths = torch.tensor([len(y) for _, y in items])
    targets = torch.zeros(len(items), int(lengths.max()), dtype=torch.long)
    for row, (_, y) in zip(targets, items):
        row[: len(y)] = torch.tensor(y)
    x = torch.nn.utils.rnn.pad_sequence([x for x, _ in items], batch_first=True)
    return Batch(x, frames, targets, lengths)


class StringStore:
    """Ready-made training strings in one array: frames x mels, joined end to end."""

    def __init__(self, path) -> None:
        self.x = np.load(path / "x.npy", mmap_mode="r")
        self.frames, self.digits = np.load(path / "frames.npy"), np.load(path / "digits.npy")
        self.start = np.concatenate([[0], np.cumsum(self.frames)])

    def __len__(self) -> int:
        return len(self.frames)

    def item(self, i: int) -> tuple[torch.Tensor, list[int]]:
        x = np.array(self.x[self.start[i]:self.start[i + 1]], dtype=np.float32)
        return torch.from_numpy(x), to_symbols(str(self.digits[i]))


def _make_shard(job) -> tuple[np.ndarray, list, list]:
    split, lengths, count, seed = job
    cap_threads(1)
    rng = np.random.default_rng(seed)
    xs, digits = [], []
    for _ in range(count):
        spoken = speak_for_training(split, rng, lengths)
        xs.append(features(spoken.audio).numpy().astype(np.float16))
        digits.append(spoken.digits)
    return np.concatenate(xs), [len(x) for x in xs], digits


def store_for(split: str, lengths: tuple[int, int], count: int, workers: int = 1, seed: int = SEED) -> StringStore:
    """Build the strings once and keep them in the cache. The result doesn't depend on `workers`."""
    path = CACHE_DIR / f"strings_{split}_{lengths[0]}-{lengths[1]}_{count}_{seed}"
    if not (path / "digits.npy").exists():
        shard = 500
        jobs = [(split, lengths, min(shard, count - a), [seed, k, lengths[1]])
                for k, a in enumerate(range(0, count, shard))]
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                shards = list(pool.map(_make_shard, jobs))
        else:
            shards = [_make_shard(j) for j in jobs]
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "x.npy", np.concatenate([s[0] for s in shards]))
        np.save(path / "frames.npy", np.concatenate([s[1] for s in shards]))
        np.save(path / "digits.npy", np.array(sum((s[2] for s in shards), [])))
    return StringStore(path)


def bucketed(store: StringStore, batch: int, rng: np.random.Generator) -> Iterator[Batch]:
    """Endless batches. Strings are shuffled, then sorted by length inside groups of 20 batches."""
    while True:
        order = rng.permutation(len(store))
        for a in range(0, len(order), batch * BUCKET_BATCHES):
            group = order[a:a + batch * BUCKET_BATCHES]
            group = group[np.argsort(store.frames[group], kind="stable")]
            batches = [group[b:b + batch] for b in range(0, len(group), batch)]
            for k in rng.permutation(len(batches)):
                yield collate([store.item(i) for i in batches[k]])


def hide_patches(x: torch.Tensor, rng: np.random.Generator, most_mels: int = 6, most_frames: int = 12) -> torch.Tensor:
    """SpecAugment, kept small: blank out one group of bands and one short stretch of time."""
    x = x.clone()
    for row in x:
        band, start = rng.integers(most_mels + 1), rng.integers(N_MELS - most_mels)
        row[:, start:start + band] = 0
        span, at = rng.integers(most_frames + 1), rng.integers(max(1, len(row) - most_frames))
        row[at:at + span] = 0
    return x
