"""Hand-written cells against PyTorch, and edit distance against jiwer."""
import random

import jiwer
import pytest
import torch

from p08_saynumber.cells import make_layer, reach, run_by_hand
from p08_saynumber.edit import align, cer, distance


@pytest.mark.parametrize("kind", ["rnn", "gru", "lstm"])
def test_cell_matches_pytorch(kind):
    layer = make_layer(kind, 5, 7, seed=3)
    xs = torch.randn(12, 5)
    assert torch.allclose(run_by_hand(kind, layer, xs), layer(xs)[0], atol=1e-6)


def test_gates_carry_the_gradient_further():
    rnn = reach("rnn", 60)
    gru = reach("gru", 60, keep_bias=3.0)
    assert gru[0] / gru[-1] > 1000 * rnn[0] / rnn[-1]


def test_cer_matches_jiwer():
    rng = random.Random(0)
    word = lambda: "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 12)))
    refs, hyps = [word() for _ in range(200)], [word() for _ in range(200)]
    assert cer(refs, hyps) == pytest.approx(jiwer.cer(refs, hyps))
    for r, h in zip(refs, hyps):
        assert sum(kind != "=" for kind, _, _ in align(r, h)) == distance(r, h)
        assert min(distance(r, h), 3) == min(distance(r, h, limit=2), 3)
