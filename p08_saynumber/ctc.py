"""The CTC loss from scratch, in log space.

What it is: the network gives a probability for every symbol in every frame.
Nobody says which frame belongs to which label. CTC adds up the probability of
every path that collapses to the label, and the loss is minus the log of that.
A path collapses by merging repeats, then dropping blanks: "5 5 _ 5" -> "55".

The blank does two jobs. It fills the gaps where nothing is said, and it
separates a real double: without one between them, "5 5" merges into "5".

It is the HMM forward algorithm from P5 with a fixed left-to-right chain. The
states are the labels with blanks around them (L labels give 2L + 1 states).
Transition scores are all 1, and the frame's symbol probability is the emission.

Why it exists in a voice agent: it trains a recognizer from audio and text
alone, with no timing marks. P11 reuses this file, so nothing here knows
about digits.

Deck slides: "Every path that spells 55", "The forward table", "The gradient".
"""
from __future__ import annotations

from itertools import product

import torch

NEG_INF = float("-inf")
# Inside the tables, "impossible" is a huge finite number. With -inf, PyTorch's
# gradient of logsumexp over three impossible moves is 0/0, and training gets NaN.
IMPOSSIBLE = -1e30


# [S9] merge repeats, then drop blanks
def collapse(path, blank: int = 0) -> tuple[int, ...]:
    kept = [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]
    return tuple(int(s) for s in kept if s != blank)


# [S10] add up every path the slow way. Only for tiny examples: symbols ** frames paths
def brute_force_log_prob(log_probs: torch.Tensor, label, blank: int = 0) -> torch.Tensor:
    """log_probs is frames x symbols."""
    frames, symbols = log_probs.shape
    steps = torch.arange(frames)
    scores = [log_probs[steps, torch.tensor(path)].sum()
              for path in product(range(symbols), repeat=frames)
              if collapse(path, blank) == tuple(label)]
    return torch.logsumexp(torch.stack(scores), 0) if scores else log_probs.new_tensor(NEG_INF)


def frames_needed(label) -> int:
    """One frame per label, plus one blank between each pair of equal neighbours."""
    return len(label) + sum(a == b for a, b in zip(label, label[1:]))


def with_blanks(label, blank: int = 0) -> list[int]:
    """[a, b] -> [_, a, _, b, _]"""
    states = [blank]
    for symbol in label:
        states += [int(symbol), blank]
    return states


def can_skip(states: torch.Tensor, blank: int) -> torch.Tensor:
    """State s may be reached from s - 2 if it's a label and differs from the label before it."""
    skip = torch.zeros(len(states), dtype=torch.bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    return skip


def shift(row: torch.Tensor, by: int) -> torch.Tensor:
    """Move a row of log scores by `by` states. What falls in from outside is impossible."""
    return torch.cat([row.new_full((by,), IMPOSSIBLE), row[: len(row) - by]]) if len(row) >= by \
        else torch.full_like(row, IMPOSSIBLE)


# [S11] alpha[t, s]: all the ways to be in state s after frame t
def forward_table(log_probs: torch.Tensor, label, blank: int = 0) -> torch.Tensor:
    states = torch.tensor(with_blanks(label, blank))
    skip = can_skip(states, blank)
    emit = log_probs[:, states]
    first = torch.full((len(states),), IMPOSSIBLE, dtype=log_probs.dtype)
    first = torch.where(torch.arange(len(states)) < 2, emit[0], first)
    rows = [first]
    for t in range(1, len(log_probs)):
        before = rows[-1]
        two_back = torch.where(skip, shift(before, 2), torch.full_like(before, IMPOSSIBLE))
        rows.append(torch.logsumexp(torch.stack([before, shift(before, 1), two_back]), 0) + emit[t])
    return torch.stack(rows)


def backward_table(log_probs: torch.Tensor, label, blank: int = 0) -> torch.Tensor:
    """beta[t, s]: all the ways to finish from state s, not counting frame t itself.

    Running the forward pass on the reversed audio and reversed label gives the
    same table back to front, but with frame t counted, so frame t is taken out.
    """
    states = torch.tensor(with_blanks(label, blank))
    reversed_alpha = forward_table(log_probs.flip(0), list(label)[::-1], blank)
    return reversed_alpha.flip(0, 1) - log_probs[:, states]


def log_prob(log_probs: torch.Tensor, label, blank: int = 0) -> torch.Tensor:
    """A path may end on the last label or on the blank after it."""
    total = torch.logsumexp(forward_table(log_probs, label, blank)[-1, -2:], 0)
    return total if total > IMPOSSIBLE / 2 else total.new_tensor(NEG_INF)


# [S12] how much of the label's probability passes through each symbol in each frame
def occupancy(log_probs: torch.Tensor, label, blank: int = 0) -> torch.Tensor:
    """frames x symbols. Every row adds up to 1. The gradient of the loss is minus this."""
    states = torch.tensor(with_blanks(label, blank))
    through = forward_table(log_probs, label, blank) + backward_table(log_probs, label, blank)
    share = torch.exp(through - torch.logsumexp(through, 1, keepdim=True))
    return torch.zeros_like(log_probs).index_add_(1, states, share)


def ctc_loss(log_probs: torch.Tensor, targets: torch.Tensor, input_lengths, target_lengths,
             blank: int = 0, reduction: str = "mean") -> torch.Tensor:
    """Same arguments as torch.nn.functional.ctc_loss: log_probs is frames x batch x symbols.

    `targets` is batch x longest label, or all labels joined end to end.
    """
    losses, start = [], 0
    for i, (frames, length) in enumerate(zip(input_lengths, target_lengths)):
        label = targets[i, :length] if targets.dim() == 2 else targets[start:start + length]
        start += int(length)
        losses.append(-log_prob(log_probs[: int(frames), i], label.tolist(), blank))
    losses = torch.stack(losses)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return (losses / torch.as_tensor(target_lengths).clamp(min=1)).mean()


# The best single path, for timings: Viterbi instead of the sum
def best_path(log_probs: torch.Tensor, label, blank: int = 0) -> list[int]:
    """The most likely state for each frame, as an index into with_blanks(label)."""
    states = torch.tensor(with_blanks(label, blank))
    skip, emit = can_skip(states, blank), log_probs[:, states]
    score = torch.where(torch.arange(len(states)) < 2, emit[0], torch.full_like(emit[0], IMPOSSIBLE))
    came_from = []
    for t in range(1, len(log_probs)):
        two_back = torch.where(skip, shift(score, 2), torch.full_like(score, IMPOSSIBLE))
        best, step = torch.stack([score, shift(score, 1), two_back]).max(0)
        came_from.append(torch.arange(len(states)) - step)
        score = best + emit[t]
    last = len(states) - 1
    state = last if len(states) == 1 or score[last] >= score[last - 1] else last - 1
    path = [state]
    for pointers in reversed(came_from):
        path.append(int(pointers[path[-1]]))
    return path[::-1]


def label_frames(log_probs: torch.Tensor, label, blank: int = 0) -> list[tuple[int, int]]:
    """First and last frame of each label on the best path. CTC spikes, so these are rough."""
    path = best_path(log_probs, label, blank)
    spans = []
    for k in range(len(label)):
        frames = [t for t, state in enumerate(path) if state == 2 * k + 1]
        spans.append((frames[0], frames[-1]))
    return spans
