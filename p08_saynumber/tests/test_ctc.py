"""The hand-written CTC against brute force and PyTorch."""
from itertools import product

import pytest
import torch
import torch.nn.functional as F

from p08_saynumber import ctc

FRAMES, SYMBOLS = 5, 3


def random_log_probs(*shape, seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    return torch.randn(*shape, dtype=dtype).log_softmax(-1)


@pytest.mark.parametrize("seed", range(3))
def test_equals_brute_force_for_every_label(seed):
    lp, total = random_log_probs(FRAMES, SYMBOLS, seed=seed), 0.0
    for length in range(FRAMES + 1):
        for label in product(range(1, SYMBOLS), repeat=length):
            slow, fast = ctc.brute_force_log_prob(lp, label), ctc.log_prob(lp, label)
            assert torch.allclose(slow, fast, rtol=1e-10)
            total += fast.exp().item()
    assert total == pytest.approx(1.0, abs=1e-10)       # every path collapses to exactly one label


def batch(seed, blank=0, symbols=11, dtype=torch.float64):
    torch.manual_seed(seed)
    logits = torch.randn(40, 6, symbols, dtype=dtype, requires_grad=True)
    lengths = torch.tensor([1, 3, 5, 8, 12, 12])
    choices = torch.tensor([s for s in range(symbols) if s != blank])
    targets = choices[torch.randint(len(choices), (6, 12))]
    targets[4] = choices[0]                               # the same label twelve times over
    return logits, targets, torch.tensor([40, 31, 12, 25, 40, 33]), lengths


@pytest.mark.parametrize("dtype,blank", [(torch.float64, 0), (torch.float32, 0), (torch.float64, 10)])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_loss_and_gradient_match_pytorch(dtype, blank, reduction):
    for seed in range(5):
        logits, targets, frames, lengths = batch(seed, blank, dtype=dtype)
        mine = ctc.ctc_loss(logits.log_softmax(-1), targets, frames, lengths, blank, reduction)
        ref = F.ctc_loss(logits.log_softmax(-1), targets, frames, lengths, blank, reduction)
        assert ((mine - ref).abs() / ref.abs()).max() < 1e-4
        g_mine, = torch.autograd.grad(mine.sum(), logits)
        g_ref, = torch.autograd.grad(ref.sum(), logits)
        assert (g_mine - g_ref).norm() / g_ref.norm() < 1e-3


def test_joined_targets_and_empty_label():
    logits, targets, frames, lengths = batch(1)
    lengths = torch.tensor([0, 3, 5, 8, 12, 12])
    joined = torch.cat([t[:n] for t, n in zip(targets, lengths)])
    lp = logits.log_softmax(-1)
    assert torch.allclose(ctc.ctc_loss(lp, joined, frames, lengths, reduction="none"),
                          F.ctc_loss(lp, targets, frames, lengths, reduction="none"))


def test_forward_backward_gradient_equals_autograd():
    lp = random_log_probs(20, 6, seed=4).requires_grad_()
    label = [1, 1, 4, 2, 2]
    (-ctc.log_prob(lp, label)).backward()
    share = ctc.occupancy(lp.detach(), label)
    assert torch.allclose(-share, lp.grad, atol=1e-10)
    assert torch.allclose(share.sum(1), torch.ones(20, dtype=torch.float64))


def test_too_few_frames_is_impossible():
    assert ctc.frames_needed([5, 5]) == 3
    assert ctc.log_prob(random_log_probs(2, 6), [5, 5]) == float("-inf")
    assert ctc.log_prob(random_log_probs(3, 6), [5, 5]) > float("-inf")


def test_best_path_is_the_best_and_collapses_to_the_label():
    lp, label = random_log_probs(FRAMES, SYMBOLS, seed=7), (1, 1, 2)
    states = ctc.with_blanks(label)
    path = [states[s] for s in ctc.best_path(lp, label)]
    score = lp[range(FRAMES), path].sum().item()
    best = max(lp[range(FRAMES), p].sum().item() for p in product(range(SYMBOLS), repeat=FRAMES)
               if ctc.collapse(p) == label)
    assert ctc.collapse(path) == label and score == pytest.approx(best)
