"""Adapt the WeMM-JEV 27B decision checkpoint on local JEV JSONL."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

from areno import LoraConfig, Trainer
from areno.api import CUDA, get_algorithm
from areno.api.trainer_factory import build_trainer
from areno.experimental.wemm import MODEL
from areno.experimental.wemm.cache import inputs, limit_memory, prepare_features
from areno.experimental.wemm.evaluation import decision_report
from areno.experimental.wemm.protocol import WeMMProtocol
from areno.experimental.wemm.trainer import WeMMBackend, WeMMConfig, calibrate, evaluate, predictions
from areno.models.qwen3_5.wemm import TARGETS, DecisionTail, WeMMBackbone


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Local ModelScope snapshot with readout.safetensors")
    parser.add_argument("--dataset", type=Path, required=True, help="JEV JSONL with train, dev and test splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mini-bs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--batch-tokens", type=int, default=4096, help="Padded tokens per frozen forward")
    parser.add_argument("--compare-bf16", type=int, default=0, help="Also score up to 32 test cases with streamed BF16")
    parser.add_argument("--reserve-gib", type=float, default=6, help="Leave this much VRAM free, plus 1 GiB for CUDA")
    return parser.parse_args(argv)


def read_data(file: Path, protocol: WeMMProtocol, seed: int):
    splits = {"train": [], "dev": [], "test": []}
    rng = random.Random(seed)
    with file.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                split = record["split"]
                splits[split].extend(protocol.rows(record, rng=rng if split == "train" else None))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid JEV row {number} in {file}: {exc}") from exc
    if not all(splits.values()):
        raise ValueError("provide nonempty train, dev and test splits")
    return splits


@torch.no_grad()
def compare_precision(args, rows, tail, quantized, device):
    ref = WeMMBackbone(args.ckpt, device, args.max_length, quantize=False)
    ref.table = ref.index.get_tensor("language_model.embed_tokens.weight")
    ids, lengths = inputs(rows, device)
    hidden = ref.features(ref.embed(ids), lengths)
    counts = torch.tensor([len(r.features["names"]) for r in rows], device=device)
    original = tail(hidden, counts).cpu()
    new = quantized[: len(rows)]
    gold = torch.tensor([r.features["target"].index(max(r.features["target"])) for r in rows])
    return {
        "samples": len(rows),
        "bf16_accuracy": float((original.argmax(-1) == gold).float().mean()),
        "int4_accuracy": float((new.argmax(-1) == gold).float().mean()),
        "agreement": float((original.argmax(-1) == new.argmax(-1)).float().mean()),
        "mean_max_probability_error": float((original.softmax(-1) - new.softmax(-1)).abs().amax(-1).mean()),
    }


def run(
    argv: list[str] | None = None,
    *,
    on_event: Callable[[dict], None] | None = None,
    on_checkpoint: Callable[[int, dict[str, bytes]], None] | None = None,
    save_interval: int = 0,
) -> tuple[dict, dict, dict[str, bytes] | None]:
    """A checkpoint sink keeps both periodic and final model weights off disk."""
    if save_interval < 0 or (save_interval and on_checkpoint is None):
        raise ValueError("a positive interval requires a checkpoint sink")
    args = parse_args(argv)
    if not 0 <= args.compare_bf16 <= 32:
        raise ValueError("compare-bf16 must be in 0..32")
    start = time.perf_counter()
    cfg = WeMMConfig(args.output, args.batch_size, args.mini_bs, args.epochs, args.lr, args.seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("WeMM JEV requires one BF16 CUDA device")
    device = torch.device("cuda", 0)
    cap = limit_memory(device, args.reserve_gib)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats(device)
    cfg.save_path.mkdir(parents=True, exist_ok=True)
    events = cfg.save_path / "events.jsonl"

    def report(data):
        line = json.dumps(data, allow_nan=False)
        with events.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)
        if on_event is not None:
            on_event(data)

    protocol = WeMMProtocol(args.ckpt, args.max_length)
    splits = read_data(args.dataset, protocol, cfg.seed)
    rows = [row for group in splits.values() for row in group]
    stream = WeMMBackbone(args.ckpt, device, args.max_length)
    lora = LoraConfig(rank=args.rank, alpha=2 * args.rank, target_modules=TARGETS)
    summary = {
        "gpu": torch.cuda.get_device_name(device),
        "reserve_gib": args.reserve_gib,
        "allocator_limit_mib": cap / 2**20,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "model": MODEL,
        "dataset": args.dataset.name,
        "splits": {key: len(group) for key, group in splits.items()},
        "tokens": sum(len(row.tokens) for row in rows),
        "max_tokens": max(len(row.tokens) for row in rows),
        "options": dict(Counter(len(r.features["names"]) for r in rows)),
        "layers": stream.config.num_hidden_layers,
        "train_layers": 1,
        "quantization": "INT4 group 64, BF16 final layer",
        "rank": args.rank,
        "seed": cfg.seed,
        "lr": cfg.lr,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "mini_bs": cfg.mini_bs,
        "batch_tokens": args.batch_tokens,
    }
    report({"phase": "init", "pid": os.getpid(), **summary})
    summary["feature_seconds"] = prepare_features(
        stream,
        rows,
        batch_tokens=args.batch_tokens,
        report=report,
    )
    torch.cuda.empty_cache()
    tail = DecisionTail(stream, protocol.config.copy(), lora, cfg.seed)
    summary["trainable_parameters"] = sum(p.numel() for p in tail.parameters() if p.requires_grad)
    sdk = Trainer(
        world_size=1,
        model_path=str(args.ckpt),
        backend_type=CUDA,
        backend_factory=partial(WeMMBackend, tail, cfg, len(splits["train"]), MODEL),
        metrics_log_dir=str(cfg.save_path / "tensorboard"),
    )
    loop = build_trainer(
        cfg, instance=sdk, dataset=splits["train"], reward_fn=None, loss_fn=get_algorithm(cfg.algo).make_loss_fn(cfg)
    )
    total_steps = math.ceil(len(splits["train"]) / cfg.batch_size) * cfg.epochs
    update_seconds = 0.0

    def step_complete(event: dict) -> None:
        nonlocal update_seconds
        update_seconds += event["step_train_time_s"]
        if on_event is not None:
            on_event(event)
        step = event["step"]
        # The calibrated, reload-verified final snapshot owns the last step.
        if on_checkpoint and save_interval and step < total_steps and step % save_interval == 0:
            on_checkpoint(step, tail.snapshot(MODEL))

    try:
        sdk.init()
        before = predictions(tail, splits["test"], cfg.mini_bs)
        summary["base_test"] = evaluate(*before, protocol.config["temperature"])
        report({"phase": "before", **summary["base_test"]})
        if args.compare_bf16:
            summary["precision_check"] = compare_precision(
                args, splits["test"][: args.compare_bf16], tail, before[0], device
            )
            report({"phase": "precision", **summary["precision_check"]})
        training = time.perf_counter()
        summary["steps"] = loop.fit(on_step=step_complete)
        torch.cuda.synchronize(device)
        summary["train_seconds"] = time.perf_counter() - training
        summary["mean_step_seconds"] = update_seconds / summary["steps"]
        train_tokens = sum(len(row.tokens) for row in splits["train"]) * cfg.epochs
        summary["train_tokens_per_second"] = train_tokens / summary["train_seconds"]
        report({"phase": "trained", "steps": summary["steps"], "mean_step_seconds": summary["mean_step_seconds"]})
        dev = predictions(tail, splits["dev"], cfg.mini_bs)
        temperature = calibrate(*dev)
        tail.decision["temperature"] = temperature
        summary["dev"] = evaluate(*dev, temperature)
        sdk.record_validation_stats(summary["dev"], step=summary["steps"])
        if on_checkpoint is None:
            final = cfg.save_path / "final"
            sdk.save_checkpoint(str(final))
        else:
            final = tail.snapshot(MODEL)
    finally:
        sdk.close()
    # Never keep a second copy of the suffix in VRAM during reload verification.
    del loop, sdk
    tail = None
    torch.cuda.empty_cache()
    restored = DecisionTail(stream, protocol.config.copy(), lora, cfg.seed)
    restored.restore(final)
    probe = splits["dev"][: cfg.mini_bs]
    actual = predictions(restored, probe, cfg.mini_bs)[0]
    torch.testing.assert_close(actual, dev[0][: len(probe)], rtol=0, atol=0)
    summary["reload_equal"] = True
    after = predictions(restored, splits["test"], cfg.mini_bs)
    summary["adapted_test"] = evaluate(*after, restored.decision["temperature"])
    summary["uncalibrated_test"] = evaluate(*after, 1.0)
    comparison = decision_report(
        splits["test"], before, after, protocol.config["temperature"], restored.decision["temperature"]
    )
    (cfg.save_path / "evaluation.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    summary["elapsed_seconds"] = time.perf_counter() - start
    summary["min_free_estimate_mib"] = (cap - torch.cuda.max_memory_reserved()) / 2**20 + args.reserve_gib * 1024
    summary["max_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    summary["max_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (cfg.save_path / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report({"phase": "complete", **summary})
    return summary, comparison, final if isinstance(final, dict) else None


def main():
    run()


if __name__ == "__main__":
    main()
