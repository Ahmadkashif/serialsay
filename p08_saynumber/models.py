"""The recognizer: a small conv front end, an encoder with memory, and a CTC head.

What it is: two strided convolutions turn 100 frames a second into 25. A
two-way GRU (or an LSTM, or more convolutions) reads them, and a linear layer
gives a score for the blank and each digit in every frame.

Why it exists in a voice agent: it is the smallest version of the recipe real
speech recognizers use. The stride makes it cheap, but it has a limit: CTC needs
at least one output frame per label, plus one between equal neighbours.

Deck slide: "The model, and why stride has a limit".
"""
from __future__ import annotations

import torch
from torch import nn

from p08_saynumber import N_MELS, N_SYMBOLS

ENCODERS = ("gru", "lstm", "conv", "rnn")
CONV_CHANNELS = 32
HIDDEN = 128                # each way
LAYERS = 2
CONV_WIDTH = 132            # chosen so the conv-only encoder has about as many weights as the GRU
CONV_BLOCKS = 5
DROPOUT = 0.1


def keep_mask(lengths: torch.Tensor, longest: int) -> torch.Tensor:
    """batch x time, True where there is real sound."""
    return torch.arange(longest)[None] < lengths[:, None]


# [S13] 40 ms per output frame with stride 4. Padding is wiped after each layer
class FrontEnd(nn.Module):
    def __init__(self, stride: int = 4) -> None:
        super().__init__()
        steps = {2: (2, 1), 4: (2, 2), 8: (2, 4), 16: (4, 4), 32: (4, 8)}[stride]
        c = CONV_CHANNELS
        self.steps = steps
        self.convs = nn.ModuleList([nn.Conv2d(1, c, 3, (steps[0], 2), 1), nn.Conv2d(c, c, 3, (steps[1], 2), 1)])
        self.norms = nn.ModuleList([nn.BatchNorm2d(c), nn.BatchNorm2d(c)])
        self.width = c * (N_MELS // 4)

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x[:, None]
        for conv, norm, step in zip(self.convs, self.norms, self.steps):
            x = torch.relu(norm(conv(x)))
            frames = (frames + step - 1) // step
            x = x * keep_mask(frames, x.shape[2])[:, None, :, None]
        return x.transpose(1, 2).flatten(2), frames


def flip_real(x: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """Reverse each string in time, but leave its padding at the end."""
    steps = torch.arange(x.shape[1])[None].expand(len(x), -1)
    order = torch.where(steps < frames[:, None], frames[:, None] - 1 - steps, steps)
    return x.gather(1, order[..., None].expand_as(x))


class Recurrent(nn.Module):
    """A two-way RNN: one reads forwards, one reads the reversed string.

    PyTorch's packed sequences give the same answers, but took 8 times longer on
    this CPU. Reversing only the real frames means padding always comes last, so
    it can't change anything before it.
    """

    def __init__(self, kind: str, width: int, hidden: int = HIDDEN) -> None:
        super().__init__()
        layer = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}[kind]
        sizes = [width] + [2 * hidden] * (LAYERS - 1)
        self.ahead = nn.ModuleList([layer(n, hidden, batch_first=True) for n in sizes])
        self.back = nn.ModuleList([layer(n, hidden, batch_first=True) for n in sizes])
        self.drop = nn.Dropout(DROPOUT)
        self.width = 2 * hidden

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        for k, (ahead, back) in enumerate(zip(self.ahead, self.back)):
            x = self.drop(x) if k else x
            x = torch.cat([ahead(x)[0], flip_real(back(flip_real(x, frames))[0], frames)], -1)
        return x * keep_mask(frames, x.shape[1])[..., None]


class Convolutions(nn.Module):
    """No memory: each output sees a fixed window of about 1.3 s."""

    def __init__(self, width: int, hidden: int = CONV_WIDTH) -> None:
        super().__init__()
        self.enter = nn.Linear(width, hidden)
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 7, padding=3) for _ in range(CONV_BLOCKS)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(CONV_BLOCKS)])
        self.width = hidden

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        mask = keep_mask(frames, x.shape[1])[..., None]
        x = self.enter(x) * mask
        for conv, norm in zip(self.convs, self.norms):
            x = (x + torch.relu(conv(norm(x).mul(mask).transpose(1, 2)).transpose(1, 2))) * mask
        return x


class Encoder(nn.Module):
    """Shared by both models. Returns batch x time x width, and the new lengths."""

    def __init__(self, kind: str = "gru", stride: int = 4, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.front = FrontEnd(stride)
        self.body = Convolutions(self.front.width) if kind == "conv" else Recurrent(kind, self.front.width, hidden)
        self.width = self.body.width

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, frames = self.front(x, frames)
        return self.body(x, frames), frames


# [S13] encoder, then one score per symbol per frame
class CTCModel(nn.Module):
    kind = "ctc"

    def __init__(self, encoder: str = "gru", stride: int = 4, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.config = {"encoder": encoder, "stride": stride, "hidden": hidden}
        self.encoder = Encoder(encoder, stride, hidden)
        self.head = nn.Linear(self.encoder.width, N_SYMBOLS)

    def forward(self, x: torch.Tensor, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Log probabilities, batch x time x symbols, and the output lengths."""
        states, frames = self.encoder(x, frames)
        return self.head(states).log_softmax(-1), frames

    def loss(self, batch) -> torch.Tensor:
        log_probs, frames = self(batch.x, batch.frames)
        return nn.functional.ctc_loss(log_probs.transpose(0, 1), batch.targets, frames, batch.lengths,
                                      zero_infinity=False)


def count_weights(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
