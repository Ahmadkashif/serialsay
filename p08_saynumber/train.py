"""One training loop for both models, with gradient clipping and checkpoints.

What it is: AdamW with a short warm-up and a cosine fall, clipping by total
gradient size, and a check on validation speakers. The best checkpoint is kept,
and a run can stop and go on later.

Why it exists in a voice agent: recurrent networks can take one huge step and
lose what they learned. Clipping caps the step.

Deck slide: "Clipping".
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from p08_saynumber import BLANK, CACHE_DIR, SEED
from p08_saynumber.attention import AttentionModel
from p08_saynumber.batches import StringStore, bucketed, collate, hide_patches
from p08_saynumber.decoders import greedy
from p08_saynumber.edit import cer
from p08_saynumber.models import CTCModel, count_weights

MODELS = {"ctc": CTCModel, "attention": AttentionModel}
MODEL_DIR = CACHE_DIR / "models"
CLIP_NORM = 5.0
WARMUP_SHARE = 0.05
LOWEST_LR_SHARE = 0.02


@dataclass(frozen=True)
class Plan:
    """Everything that decides a run."""
    model: str = "ctc"
    encoder: str = "gru"
    steps: int = 2000
    batch: int = 16
    lr: float = 2e-3
    clip: float = CLIP_NORM         # 0 turns clipping off
    seed: int = SEED
    check_every: int = 400
    augment: bool = True
    hidden: int = 128


LONG, SHORT = (3, 12), (3, 6)       # digits per training string
STRINGS = {LONG: 24_000, SHORT: 16_000}
VAL_STRINGS = 300

# name -> (digits per string, plan). Runs with the same digits see the same strings in the same order
RUNS = {
    "ctc": (LONG, Plan(steps=3600)),                                      # the product model
    "attention": (LONG, Plan(model="attention", steps=3600)),
    "ctc-short": (SHORT, Plan(steps=4000)),
    "attention-short": (SHORT, Plan(model="attention", steps=4000)),
    "ctc-lstm": (SHORT, Plan(encoder="lstm", steps=4000)),
    "ctc-conv": (SHORT, Plan(encoder="conv", steps=4000)),
}


def build(plan: Plan) -> torch.nn.Module:
    torch.manual_seed(plan.seed)
    return MODELS[plan.model](plan.encoder, hidden=plan.hidden)


def learning_rate(step: int, plan: Plan) -> float:
    warmup = max(1, int(WARMUP_SHARE * plan.steps))
    if step < warmup:
        return plan.lr * (step + 1) / warmup
    done = (step - warmup) / max(1, plan.steps - warmup)
    return plan.lr * (LOWEST_LR_SHARE + (1 - LOWEST_LR_SHARE) * 0.5 * (1 + math.cos(math.pi * done)))


@torch.no_grad()
def decode_simply(model, batch) -> list[list[int]]:
    """Greedy answers for one batch, from either model."""
    if model.kind == "attention":
        return [w.symbols for w in model.write(batch.x, batch.frames)]
    log_probs, frames = model(batch.x, batch.frames)
    return [list(greedy(lp[:n], BLANK).label) for lp, n in zip(log_probs, frames)]


def check(model, store: StringStore, batch: int = 32) -> float:
    """CER on stored strings."""
    model.eval()
    refs, hyps, order = [], [], np.argsort(store.frames, kind="stable")
    for a in range(0, len(order), batch):
        items = [store.item(i) for i in order[a:a + batch]]
        refs += [y for _, y in items]
        hyps += decode_simply(model, collate(items))
    model.train()
    return cer(refs, hyps)


# [S7] one step. If the whole gradient is longer than `clip`, it is scaled down to `clip`
def train_step(model, optimizer, batch, clip: float) -> tuple[float, float]:
    """Returns the loss and the size of the gradient before clipping."""
    optimizer.zero_grad()
    loss = model.loss(batch)
    loss.backward()
    size = torch.nn.utils.clip_grad_norm_(model.parameters(), clip or float("inf"))
    optimizer.step()
    return loss.item(), size.item()


class Run:
    """A training run that saves itself, so it can stop and continue."""

    def __init__(self, name: str, plan: Plan) -> None:
        self.name, self.plan, self.dir = name, plan, MODEL_DIR / name
        self.model = build(plan)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), plan.lr, weight_decay=0.01)
        self.step, self.best, self.log, self.seconds = 0, math.inf, [], 0.0
        if (self.dir / "last.pt").exists():
            self._load()

    def _load(self) -> None:
        saved = torch.load(self.dir / "last.pt", weights_only=True)
        if saved["plan"] != asdict(self.plan):
            raise ValueError(f"{self.dir} holds a run with other settings. Use a new --name.")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        self.step, self.best, self.log, self.seconds = saved["step"], saved["best"], saved["log"], saved["seconds"]

    def _save(self, score: float) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        if score < self.best:
            self.best = score
            torch.save({"model": self.model.state_dict(), "config": self.model.config, "kind": self.model.kind},
                       self.dir / "best.pt")
        torch.save({"plan": asdict(self.plan), "model": self.model.state_dict(), "rng": torch.get_rng_state(),
                    "optimizer": self.optimizer.state_dict(), "step": self.step, "best": self.best,
                    "log": self.log, "seconds": self.seconds}, self.dir / "last.pt")
        (self.dir / "log.json").write_text(json.dumps(
            {"plan": asdict(self.plan), "weights": count_weights(self.model), "seconds": round(self.seconds),
             "best_cer": self.best, "log": self.log}))

    def fit(self, train: StringStore, val: StringStore, minutes: float = math.inf, say=print) -> float:
        """Train until the plan's last step, or until the minutes are up."""
        batches = bucketed(train, self.plan.batch, np.random.default_rng(self.plan.seed))
        hide = np.random.default_rng([self.plan.seed, 1])
        for _ in range(self.step):                      # skip what was already used
            hide_patches(next(batches).x, hide)
        started, before = time.time(), self.seconds
        self.model.train()
        recent = []
        while self.step < self.plan.steps:
            batch = next(batches)
            hidden = hide_patches(batch.x, hide)
            batch = batch._replace(x=hidden) if self.plan.augment else batch
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate(self.step, self.plan)
            recent.append(train_step(self.model, self.optimizer, batch, self.plan.clip))
            self.step += 1
            out_of_time = time.time() - started > 60 * minutes
            if self.step % self.plan.check_every == 0 or self.step == self.plan.steps or out_of_time:
                self.seconds = before + time.time() - started
                score = check(self.model, val)
                loss, size = np.mean([r[0] for r in recent]), np.max([r[1] for r in recent])
                self.log.append({"step": self.step, "loss": float(loss), "biggest_gradient": float(size), "cer": score})
                self._save(score)
                say(f"{self.name:<14} step {self.step:>5}  loss {loss:7.3f}  biggest gradient {size:8.1f}"
                    f"  validation CER {100 * score:5.1f}%  {self.seconds / 60:5.1f} min", flush=True)
                recent = []
            if out_of_time:
                break
        return self.best


def clipping_trial(encoder: str, clip: float, lr: float, seed: int, steps: int, train, val) -> dict:
    """A short run at a high learning rate. Nothing is saved but the curve."""
    plan = Plan(encoder=encoder, clip=clip, lr=lr, seed=seed, steps=steps)
    model = build(plan)
    optimizer = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    batches = bucketed(train, plan.batch, np.random.default_rng(seed))
    curve = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, plan)
        curve.append(train_step(model, optimizer, next(batches), clip))
        if not math.isfinite(curve[-1][0]):
            break
    alive = math.isfinite(curve[-1][0])
    return {"encoder": encoder, "clip": clip, "lr": lr, "seed": seed, "loss": [round(c[0], 4) for c in curve],
            "gradient": [round(c[1], 3) for c in curve], "cer": check(model, val) if alive else None}


def load_model(name: str) -> torch.nn.Module:
    path: Path = MODEL_DIR / name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"model '{name}'. Train it first: ./vl -m p08_saynumber train --name {name}")
    saved = torch.load(path, weights_only=True)
    model = MODELS[saved["kind"]](**saved["config"])
    model.load_state_dict(saved["model"])
    return model.eval()
