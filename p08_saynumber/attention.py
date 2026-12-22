"""An encoder-decoder with additive attention, on the same data as the CTC model.

What it is: the encoder is the same. A second network writes one digit at a
time. Before each digit it scores every encoder frame, turns the scores into
weights that add up to 1, and reads the weighted average.

Why it exists in a voice agent: it drops CTC's assumption that frames are
independent, and its weights show where it listened. But it needs the whole
recording before it starts, and nothing makes it move left to right. On long
strings it can skip digits or loop.

Deck slides: "Attention", "Longer than it was trained on".
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from p08_saynumber import N_SYMBOLS
from p08_saynumber.models import HIDDEN, Encoder, keep_mask

STOP = 0                    # CTC's blank isn't needed here, so symbol 0 means "start" and "stop"
SCORE_WIDTH = 128
EMBED = 32
LONGEST_ANSWER = 24         # a looping decoder is cut off here
SMOOTHING = 0.1


class Written(NamedTuple):
    symbols: list[int]
    score: float
    weights: torch.Tensor   # digits x frames
    stopped: bool           # False if it hit the limit


# [S16] score = v . tanh(W query + U frame): one number per frame, then softmax
class AdditiveAttention(nn.Module):
    def __init__(self, query: int, memory: int, width: int = SCORE_WIDTH) -> None:
        super().__init__()
        self.query, self.memory = nn.Linear(query, width, bias=False), nn.Linear(memory, width)
        self.score = nn.Linear(width, 1, bias=False)

    def forward(self, query, memory, memory_key, mask):
        """`mask` hides the padding. Without it, weight leaks onto frames that don't exist."""
        scores = self.score(torch.tanh(self.query(query)[:, None] + memory_key))[..., 0]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(-1)
        return (weights[:, None] @ memory)[:, 0], weights


class AttentionModel(nn.Module):
    kind = "attention"

    def __init__(self, encoder: str = "gru", stride: int = 4, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.config = {"encoder": encoder, "stride": stride, "hidden": hidden}
        self.encoder = Encoder(encoder, stride, hidden)
        width = self.encoder.width
        self.embed = nn.Embedding(N_SYMBOLS, EMBED)
        self.attend = AdditiveAttention(hidden, width)
        self.cell = nn.GRUCell(EMBED + width, hidden)
        self.head = nn.Linear(hidden + width, N_SYMBOLS)
        self.hidden = hidden

    def step(self, symbol, state, context, memory, key, mask):
        """Read the last digit, move the state, look at the sound, score the next digit."""
        state = self.cell(torch.cat([self.embed(symbol), context], -1), state)
        context, weights = self.attend(state, memory, key, mask)
        return self.head(torch.cat([state, context], -1)), state, context, weights

    def start(self, x, frames, use_mask: bool = True):
        memory, frames = self.encoder(x, frames)
        mask = keep_mask(frames, memory.shape[1]) if use_mask else None
        return (memory, self.attend.memory(memory), mask, memory.new_zeros(len(x), self.hidden),
                memory.new_zeros(len(x), memory.shape[-1]))

    # [S16] teacher forcing: the decoder is fed the right digit, not its own guess
    def forward(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores for every position, batch x (longest + 1) x symbols, and the attention weights."""
        memory, key, mask, state, context = self.start(batch.x, batch.frames)
        fed = torch.cat([torch.zeros_like(batch.targets[:, :1]), batch.targets], 1)
        scores, looks = [], []
        for k in range(fed.shape[1]):
            out, state, context, weights = self.step(fed[:, k], state, context, memory, key, mask)
            scores.append(out)
            looks.append(weights)
        return torch.stack(scores, 1), torch.stack(looks, 1)

    def loss(self, batch) -> torch.Tensor:
        scores, _ = self(batch)
        wanted = torch.cat([batch.targets, torch.zeros_like(batch.targets[:, :1])], 1)
        counted = torch.arange(wanted.shape[1])[None] <= batch.lengths[:, None]     # digits, then one stop
        return nn.functional.cross_entropy(scores[counted], wanted[counted], label_smoothing=SMOOTHING)

    # [S16] in use there is no teacher: each guess is fed back in
    @torch.no_grad()
    def write(self, x, frames, limit: int = LONGEST_ANSWER, use_mask: bool = True) -> list[Written]:
        memory, key, mask, state, context = self.start(x, frames, use_mask)
        symbol = torch.zeros(len(x), dtype=torch.long)
        symbols, scores, looks = [], [], []
        for _ in range(limit + 1):
            out, state, context, weights = self.step(symbol, state, context, memory, key, mask)
            best, symbol = out.log_softmax(-1).max(-1)
            symbols.append(symbol), scores.append(best), looks.append(weights)
            if (torch.stack(symbols) == STOP).any(0).all():
                break
        return [self._cut(torch.stack(symbols)[:, i], torch.stack(scores)[:, i], torch.stack(looks)[:, i])
                for i in range(len(x))]

    @staticmethod
    def _cut(symbols, scores, looks) -> Written:
        stops = (symbols == STOP).nonzero()
        end = int(stops[0]) if len(stops) else len(symbols)
        return Written(symbols[:end].tolist(), float(scores[:end + 1].sum()), looks[:end], bool(len(stops)))
