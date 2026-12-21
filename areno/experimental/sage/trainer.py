"""Single-GPU offline JEV updates using the public Trainer lifecycle."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from areno.api.backend.base import Backend, BackendCapabilities
from areno.api.models import TrainSequence


@dataclass(frozen=True)
class SageConfig:
    save_path: Path
    batch_size: int = 64
    mini_bs: int = 16
    epochs: int = 1
    lr: float = 1e-4
    seed: int = 20260920
    algo: str = "sage-jev"

    def __post_init__(self):
        if not 0 < self.mini_bs <= self.batch_size or self.epochs < 1 or not 0 < self.lr < math.inf:
            raise ValueError("require 0 < mini_bs <= batch_size, positive epochs and finite positive lr")


def _schedule(step: int, total: int) -> float:
    warmup = max(1, round(0.05 * total))
    if step < warmup:
        return (step + 1) / warmup
    return 0.55 + 0.45 * math.cos(math.pi * (step + 1 - warmup) / (total - warmup))


def _batch(model, rows: list[TrainSequence]):
    device = model.readout.device
    hidden = torch.stack([r.features["hidden"] for r in rows]).to(device, non_blocking=True)
    targets = [row.features["target"] for row in rows]
    counts = torch.tensor([len(values) for values in targets], device=device)
    padded = [values + [0.0] * (model.readout.size(0) - len(values)) for values in targets]
    target = torch.tensor(padded, dtype=torch.float32, device=device)
    return model(hidden, counts), target


class SageBackend(Backend):
    """Update only the decision tail; the shared feature prefix stays frozen."""

    def __init__(self, model, config: SageConfig, train_size: int, base_ref: str, *, start_step: int = 0):
        self.model, self.config, self.base_ref = model, config, base_ref
        self.total = math.ceil(train_size / config.batch_size) * config.epochs
        self.start_step = start_step
        self.params = [p for p in model.parameters() if p.requires_grad]

    @classmethod
    def capabilities(cls):
        return BackendCapabilities(algorithms=frozenset({"sage-jev"}))

    def initialize(self, ctx):
        if ctx.world_size != 1:
            raise ValueError("Sage JEV requires one device")
        self.optimizer = torch.optim.AdamW(
            self.params, lr=self.config.lr, weight_decay=0.0, fused=self.model.readout.is_cuda
        )

    def rollout_batch(self, *args, **kwargs):
        raise NotImplementedError("Sage JEV is an offline decision model")

    def train(self, ctx, batch_data, loss_fn, mini_bs, gradient_accumulation_steps=None):
        size = len(batch_data)
        if not size or mini_bs < 1 or gradient_accumulation_steps is not None:
            raise ValueError("an entire nonempty batch must correspond to one optimizer step")
        lr = self.config.lr * _schedule(self.start_step + ctx.global_step, self.total)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        totals = self.model.readout.new_zeros(2)
        for start in range(0, size, mini_bs):
            rows = batch_data[start : start + mini_bs]
            logits, target = _batch(self.model, rows)
            loss = loss_fn(target, logits)
            (loss * (len(rows) / size)).backward()
            totals[0] += loss.detach() * len(rows)
            totals[1] += (logits.argmax(-1) == target.argmax(-1)).sum()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        ce, accuracy, grad_norm = torch.cat([totals / size, norm[None]]).tolist()
        if not math.isfinite(ce):
            raise FloatingPointError("non-finite decision loss")
        self.optimizer.step()
        return {"loss": ce, "accuracy": accuracy, "grad_norm": grad_norm, "lr": lr, "samples": size}

    def save_checkpoint(self, ctx, path):
        self.model.save(Path(path), self.base_ref)
        return str(path)

    def close(self):
        self.optimizer = None


class SageTrainer:
    def __init__(self, config: SageConfig, *, instance, dataset, reward_fn, loss_fn):
        if not isinstance(config, SageConfig):
            raise ValueError("use python -m areno.experimental.sage for the Sage-Decision backend")
        if not dataset or reward_fn is not None:
            raise ValueError("expected labeled decision rows and no reward function")
        self.config, self.instance, self.dataset, self.loss_fn = config, instance, dataset, loss_fn

    def fit(self, *, on_step: Callable[[dict], None] | None = None, prepare_batch=None, start_step: int = 0):
        cfg = self.config
        rng = random.Random(cfg.seed)
        rows = list(self.dataset)
        cfg.save_path.mkdir(parents=True, exist_ok=True)
        step = 0
        with (cfg.save_path / "metrics.jsonl").open("w", encoding="utf-8") as handle:
            for epoch in range(cfg.epochs):
                rng.shuffle(rows)
                for i in range(0, len(rows), cfg.batch_size):
                    # Replay the seeded shuffle without computing features for completed batches.
                    if step < start_step:
                        step += 1
                        continue
                    batch = sorted(rows[i : i + cfg.batch_size], key=lambda row: len(row.tokens))
                    start = time.perf_counter()
                    if prepare_batch is not None and not prepare_batch(batch):
                        return step
                    result = self.instance.train(batch, self.loss_fn, mini_bs=cfg.mini_bs)
                    result["batch_seconds"] = time.perf_counter() - start
                    step += 1
                    result.update(step=step, epoch=epoch, tokens=sum(len(row.tokens) for row in batch))
                    handle.write(json.dumps(result, allow_nan=False) + "\n")
                    handle.flush()
                    if on_step is not None:
                        on_step(result)
                    if step <= 2 or step % 10 == 0:
                        print(json.dumps(result), flush=True)
        return step


@torch.no_grad()
def predictions(model, rows, mini_bs):
    batches = [_batch(model, rows[i : i + mini_bs]) for i in range(0, len(rows), mini_bs)]
    return tuple(torch.cat(tensors).cpu() for tensors in zip(*batches, strict=True))


@torch.no_grad()
def calibrate(logits, targets) -> float:
    """Fit temperature to dev CE by bisection on its derivative in inverse temperature."""
    scores = logits.masked_fill(torch.isneginf(logits), 0)
    lo, hi = 0.1, 10.0
    for _ in range(24):
        mid = (lo + hi) / 2
        derivative = (((logits * mid).softmax(-1) - targets) * scores).sum()
        if derivative > 0:
            hi = mid
        else:
            lo = mid
    return 2 / (lo + hi)


@torch.no_grad()
def evaluate(logits, target, temperature):
    from areno.experimental.sage import sage_loss

    scaled = logits / temperature
    probs = scaled.softmax(-1)
    return {
        "samples": len(target),
        "accuracy": float((probs.argmax(-1) == target.argmax(-1)).float().mean()),
        "nll": float(sage_loss(target, scaled)),
        "brier": float((probs - target).square().sum(-1).mean()),
        "temperature": float(temperature),
    }
