"""Both models: padding changes nothing, and each can learn one batch by heart."""
import pytest
import torch

from p08_saynumber.batches import Batch
from p08_saynumber.ctc import ctc_loss
from p08_saynumber.models import CTCModel, Recurrent, count_weights
from p08_saynumber.train import MODELS, Plan, build, decode_simply, train_step


def toy_batch(pad: int = 0) -> Batch:
    torch.manual_seed(0)
    x = torch.zeros(3, 120 + pad, 40)
    frames = torch.tensor([120, 80, 100])
    for row, n in zip(x, frames):
        row[:n] = torch.randn(int(n), 40)
    return Batch(x, frames, torch.tensor([[1, 2, 3], [4, 4, 0], [9, 10, 1]]), torch.tensor([3, 2, 3]))


@pytest.mark.parametrize("encoder", ["gru", "lstm", "conv", "rnn"])
def test_padding_changes_nothing(encoder):
    model = build(Plan(encoder=encoder)).eval()
    short, long = toy_batch(), toy_batch(pad=60)
    with torch.no_grad():
        a, frames = model(short.x, short.frames)
        b, _ = model(long.x, long.frames)
    for i, n in enumerate(frames):
        assert torch.allclose(a[i, :n], b[i, :n], atol=1e-5)


def test_two_way_layer_equals_pytorch_packing():
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    torch.manual_seed(1)
    mine, x, frames = Recurrent("gru", 6, 5).eval(), torch.randn(3, 9, 6), torch.tensor([9, 4, 7])
    theirs = torch.nn.GRU(6, 5, 2, bidirectional=True, batch_first=True)
    with torch.no_grad():
        for k in range(2):
            for layer, end in ((mine.ahead[k], ""), (mine.back[k], "_reverse")):
                for name, value in layer.named_parameters():
                    getattr(theirs, name.replace("l0", f"l{k}") + end).copy_(value)
        packed = pack_padded_sequence(x, frames, batch_first=True, enforce_sorted=False)
        wanted = pad_packed_sequence(theirs(packed)[0], batch_first=True)[0]
        assert torch.allclose(mine(x, frames), wanted, atol=1e-6)


def test_attention_ignores_padding_and_its_weights_add_to_one():
    model = build(Plan(model="attention")).eval()
    a, looks = model(toy_batch())
    b, _ = model(toy_batch(pad=60))
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(looks.sum(-1), torch.ones(3, 4), atol=1e-5)
    assert looks[1, :, 20:].abs().max().item() == 0.0         # 80 frames become 20


@pytest.mark.parametrize("name", list(MODELS))
def test_can_learn_one_batch(name):
    model, batch = build(Plan(model=name)), toy_batch()
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(120):
        train_step(model, optimizer, batch, 5.0)
    answers = decode_simply(model.eval(), batch)
    assert answers == [[1, 2, 3], [4, 4], [9, 10, 1]]


def test_model_loss_equals_our_own_ctc():
    model, batch = CTCModel().eval(), toy_batch()
    log_probs, frames = model(batch.x, batch.frames)
    mine = ctc_loss(log_probs.transpose(0, 1), batch.targets, frames, batch.lengths)
    assert torch.allclose(mine, model.loss(batch), rtol=1e-4)


def test_encoders_are_about_the_same_size():
    sizes = [count_weights(CTCModel(e)) for e in ("gru", "conv")]
    assert max(sizes) / min(sizes) < 1.4
