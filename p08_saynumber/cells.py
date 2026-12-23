"""One step of a vanilla RNN, a GRU and an LSTM, written out by hand.

What it is: the same formulas PyTorch runs, with its own weights, so the two
can be compared number for number. Training uses PyTorch's fast layers.

Why it exists in a voice agent: a digit is a second of sound, and a serial is
ten. The network needs a memory that lasts. The gates are what make it last,
and `reach` measures that as the size of the gradient after many steps.

Deck slides: "One step at a time", "Vanishing gradients and gates".
"""
from __future__ import annotations

import torch
from torch import nn

CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


def _weights(layer: nn.Module) -> tuple[torch.Tensor, ...]:
    return layer.weight_ih_l0, layer.weight_hh_l0, layer.bias_ih_l0, layer.bias_hh_l0


# [S5] new memory = squash(input + old memory)
def rnn_step(layer: nn.RNN, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    w_x, w_h, b_x, b_h = _weights(layer)
    return torch.tanh(x @ w_x.T + b_x + h @ w_h.T + b_h)


# [S6] two gates: how much old memory to read, and how much to keep
def gru_step(layer: nn.GRU, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    w_x, w_h, b_x, b_h = _weights(layer)
    x_reset, x_keep, x_new = (x @ w_x.T + b_x).chunk(3, -1)
    h_reset, h_keep, h_new = (h @ w_h.T + b_h).chunk(3, -1)
    reset = torch.sigmoid(x_reset + h_reset)
    keep = torch.sigmoid(x_keep + h_keep)
    candidate = torch.tanh(x_new + reset * h_new)
    return keep * h + (1 - keep) * candidate


# [S6] three gates and a separate cell. The cell is only scaled and added to
def lstm_step(layer: nn.LSTM, x: torch.Tensor, state) -> tuple[torch.Tensor, torch.Tensor]:
    h, cell = state
    w_x, w_h, b_x, b_h = _weights(layer)
    write, forget, new, show = (x @ w_x.T + b_x + h @ w_h.T + b_h).chunk(4, -1)
    cell = torch.sigmoid(forget) * cell + torch.sigmoid(write) * torch.tanh(new)
    return torch.sigmoid(show) * torch.tanh(cell), cell


def run_by_hand(kind: str, layer: nn.Module, xs: torch.Tensor) -> torch.Tensor:
    """xs is steps x inputs. Returns the memory after every step."""
    h = xs.new_zeros(layer.hidden_size)
    state, outputs = (h, h.clone()), []
    for x in xs:
        if kind == "lstm":
            state = lstm_step(layer, x, state)
            h = state[0]
        else:
            h = (rnn_step if kind == "rnn" else gru_step)(layer, x, h)
        outputs.append(h)
    return torch.stack(outputs)


def make_layer(kind: str, inputs: int, hidden: int, keep_bias: float = 0.0, seed: int = 0) -> nn.Module:
    """keep_bias > 0 starts the GRU's keep gate or the LSTM's forget gate half open or more."""
    torch.manual_seed(seed)
    layer = CELLS[kind](inputs, hidden)
    if keep_bias and kind != "rnn":
        with torch.no_grad():
            layer.bias_ih_l0[hidden:2 * hidden] += keep_bias
    return layer


# [S6] how much does the last output still depend on the first input?
def reach(kind: str, length: int, hidden: int = 32, keep_bias: float = 0.0, seed: int = 0) -> list[float]:
    """Gradient size of the last output with respect to the input at each step."""
    layer = make_layer(kind, 8, hidden, keep_bias, seed)
    torch.manual_seed(seed + 1)
    xs = torch.randn(length, 8, requires_grad=True)
    out, _ = layer(xs)
    out[-1].sum().backward()
    return xs.grad.norm(dim=1).tolist()
