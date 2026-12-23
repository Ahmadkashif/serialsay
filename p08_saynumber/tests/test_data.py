"""Splits, strings and features."""
import numpy as np
import pytest

from p08_saynumber import SPEECH_COMMANDS_DIR
from p08_saynumber.batches import bucketed, collate, features, store_for
from p08_saynumber.clips import SPLITS, by_speaker, load_clips
from p08_saynumber.make_digit_strings import NOISE_PARTS, noise_pool, phone_line, rms, speak

pytestmark = pytest.mark.skipif(not SPEECH_COMMANDS_DIR.exists(), reason="Speech Commands isn't in data/")


def test_nobody_is_in_two_splits():
    people = [set(by_speaker(s)) for s in SPLITS]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])
    assert [len(p) for p in people[1:]] == [246, 241]


def test_noise_parts_do_not_overlap():
    ranges = sorted(NOISE_PARTS.values())
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
    assert len(noise_pool("test")) == 6


def test_string_is_what_was_asked_for():
    spoken = speak("test", np.random.default_rng(1), digits="5502918374", snr_db=None)
    assert spoken.digits == "5502918374" and len(spoken.starts_ms) == 10
    assert list(spoken.starts_ms) == sorted(spoken.starts_ms)
    again = speak("test", np.random.default_rng(1), digits="5502918374", snr_db=None)
    assert np.array_equal(spoken.audio, again.audio)


def test_noise_level_is_right():
    quiet = speak("test", np.random.default_rng(2), digits="12345678", snr_db=None).audio
    noisy = speak("test", np.random.default_rng(2), digits="12345678", snr_db=10.0).audio
    assert 20 * np.log10(rms(quiet) / rms(noisy - quiet)) == pytest.approx(10.0, abs=0.1)


def test_phone_line_removes_the_top_half():
    t = np.arange(16_000) / 16_000
    low, high = (0.1 * np.sin(2 * np.pi * f * t).astype(np.float32) for f in (1000, 6000))
    assert rms(phone_line(low)) == pytest.approx(rms(low), rel=0.05)
    assert rms(phone_line(high)) < 0.02 * rms(high) + 1e-3


def test_batches_pad_and_keep_lengths():
    a, b = features(np.random.default_rng(0).normal(size=8000)), features(np.random.default_rng(0).normal(size=16_000))
    batch = collate([(a, [1, 2]), (b, [3, 4, 5])])
    assert batch.x.shape == (2, 101, 40) and batch.frames.tolist() == [51, 101]
    assert batch.targets.tolist() == [[1, 2, 0], [3, 4, 5]]


def test_buckets_use_every_string_once_per_pass():
    store = store_for("val", (3, 6), 64)
    seen, batches = 0, bucketed(store, 16, np.random.default_rng(0))
    for _ in range(4):
        seen += int(next(batches).lengths.sum())
    assert seen == sum(len(str(d)) for d in store.digits)
