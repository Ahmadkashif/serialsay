"""Decoders against brute force, and on an alphabet that isn't digits (P11 relies on that)."""
import math
from itertools import product

import numpy as np
import pytest
import torch

from p08_saynumber import ctc
from p08_saynumber.decoders import greedy, margin, prefix_beam


def random_log_probs(frames, symbols, seed):
    torch.manual_seed(seed)
    return (2 * torch.randn(frames, symbols, dtype=torch.float64)).log_softmax(-1)


@pytest.mark.parametrize("seed", range(5))
def test_wide_beam_equals_brute_force(seed):
    lp = random_log_probs(5, 3, seed)
    truth = {}
    for path in product(range(3), repeat=5):
        label = ctc.collapse(path)
        truth[label] = truth.get(label, 0.0) + math.exp(lp[range(5), path].sum())
    found = prefix_beam(lp, beam=1000, prune=-math.inf)
    assert len(found) == len(truth)
    assert [r.score for r in found] == sorted((r.score for r in found), reverse=True)
    for reading in found:
        assert math.exp(reading.score) == pytest.approx(truth[reading.label])


def test_many_weak_paths_beat_one_strong_path():
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert greedy(lp).label == ()                       # best path: blank, blank = 0.36
    assert prefix_beam(lp)[0].label == (1,)             # 0.24 + 0.24 + 0.16 = 0.64


def test_letters_with_the_blank_last_and_a_scorer():
    """Same code, new alphabet: 'a', 'b', "'", space, and the blank at the end."""
    alphabet, blank = "ab' ", 4
    path = [0, 4, 0, 1, 1, 3, 2, 4]
    lp = np.full((len(path), 5), math.log(0.05))
    lp[range(len(path)), path] = math.log(0.8)
    spell = lambda label: "".join(alphabet[s] for s in label)
    assert spell(greedy(lp, blank).label) == "aab '"
    assert spell(prefix_beam(lp, 16, blank)[0].label) == "aab '"
    no_b = prefix_beam(lp, 16, blank, scorer=lambda prefix, s: -50.0 if alphabet[s] == "b" else 0.0)
    assert "b" not in spell(no_b[0].label)
    loss = ctc.ctc_loss(torch.tensor(lp)[:, None], torch.tensor([[0, 0, 1, 3, 2]]), [8], [5], blank)
    assert torch.isfinite(loss)


def test_margin_is_small_when_two_readings_are_close():
    sure = np.log(np.array([[0.01, 0.98, 0.01]]))
    torn = np.log(np.array([[0.01, 0.50, 0.49]]))
    assert margin(prefix_beam(sure)) > 3 > 0.1 > margin(prefix_beam(torn)) > 0


def test_reusable_files_know_nothing_about_digits():
    import inspect
    from p08_saynumber import decoders
    for module in (ctc, decoders):
        source = inspect.getsource(module)
        assert "import p08" not in source and "from p08" not in source
