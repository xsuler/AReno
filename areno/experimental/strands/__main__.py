"""Continue a Strands v2 Gemma 4 decision checkpoint on local JEV JSONL."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from areno import LoraConfig, Trainer
from areno.api import CUDA, get_algorithm
from areno.api.trainer_factory import build_trainer
from areno.experimental.strands import MODEL
from areno.experimental.strands.cache import limit_memory, prepare_features
from areno.experimental.strands.evaluation import decision_report
from areno.experimental.strands.protocol import StrandsProtocol
from areno.experimental.strands.trainer import StrandsBackend, StrandsConfig, calibrate, evaluate, predictions
from areno.models.gemma4.strands import DecisionTail, GemmaStream


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Local ModelScope snapshot with readout.safetensors")
    parser.add_argument("--dataset", type=Path, required=True, help="JEV JSONL with train, dev and test splits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="Reusable BF16 hidden states, defaults to output/features")
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--train-layers", type=int, default=2)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--mini-bs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--window-tokens", type=int, default=786_432, help="Frozen activation budget in padded tokens")
    parser.add_argument("--batch-tokens", type=int, default=4608, help="Padded tokens per frozen forward")
    parser.add_argument("--reserve-gib", type=float, default=6, help="Leave this much VRAM free, plus 1 GiB for CUDA")
    return parser.parse_args()


def read_data(file: Path, protocol: StrandsProtocol, seed: int):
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


def main():
    args = parse_args()
    start = time.perf_counter()
    cfg = StrandsConfig(args.output, args.batch_size, args.mini_bs, args.epochs, args.lr, args.seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Strands JEV requires one BF16 CUDA device")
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

    protocol = StrandsProtocol(args.ckpt, args.max_length)
    splits = read_data(args.dataset, protocol, cfg.seed)
    rows = [row for group in splits.values() for row in group]
    stream = GemmaStream(args.ckpt, device, args.max_length, args.train_layers)
    lora = LoraConfig(rank=args.rank, alpha=2 * args.rank)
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
        "train_layers": args.train_layers,
        "rank": args.rank,
        "seed": cfg.seed,
        "lr": cfg.lr,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "mini_bs": cfg.mini_bs,
        "window_tokens": args.window_tokens,
        "batch_tokens": args.batch_tokens,
    }
    report({"phase": "init", "pid": os.getpid(), **summary})
    summary["feature_seconds"] = prepare_features(
        stream,
        rows,
        args.cache_dir or cfg.save_path / "features",
        window_tokens=args.window_tokens,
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
        backend_factory=partial(StrandsBackend, tail, cfg, len(splits["train"]), MODEL),
        metrics_log_dir=str(cfg.save_path / "tensorboard"),
    )
    loop = build_trainer(
        cfg, instance=sdk, dataset=splits["train"], reward_fn=None, loss_fn=get_algorithm(cfg.algo).make_loss_fn(cfg)
    )
    try:
        sdk.init()
        before = predictions(tail, splits["test"], cfg.mini_bs)
        summary["base_test"] = evaluate(*before, protocol.config["temperature"])
        report({"phase": "before", **summary["base_test"]})
        training = time.perf_counter()
        summary["steps"] = loop.fit()
        torch.cuda.synchronize(device)
        summary["train_seconds"] = time.perf_counter() - training
        summary["mean_step_seconds"] = summary["train_seconds"] / summary["steps"]
        train_tokens = sum(len(row.tokens) for row in splits["train"]) * cfg.epochs
        summary["train_tokens_per_second"] = train_tokens / summary["train_seconds"]
        report({"phase": "trained", "steps": summary["steps"], "mean_step_seconds": summary["mean_step_seconds"]})
        dev = predictions(tail, splits["dev"], cfg.mini_bs)
        temperature = calibrate(*dev)
        tail.decision["temperature"] = temperature
        summary["dev"] = evaluate(*dev, temperature)
        sdk.record_validation_stats(summary["dev"], step=summary["steps"])
        final = cfg.save_path / "final"
        sdk.save_checkpoint(str(final))
    finally:
        sdk.close()
    # Never keep a second copy of the suffix in VRAM during reload verification.
    del loop, sdk, tail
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
    summary["max_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    summary["max_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (cfg.save_path / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report({"phase": "complete", **summary})


if __name__ == "__main__":
    main()
