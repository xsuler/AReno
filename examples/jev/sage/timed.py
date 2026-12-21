"""Train a Sage decision adapter on mixed tasks for a wall-clock budget."""

from __future__ import annotations

import _thread
import argparse
import json
import math
import random
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from functools import partial
from pathlib import Path

import torch

from areno import LoraConfig, Trainer
from areno.api import CUDA
from areno.experimental.sage import MODEL, REVISION, sage_loss
from areno.experimental.sage.cache import blocks, choose_budget, inputs, limit_memory
from areno.experimental.sage.evaluation import decision_report
from areno.experimental.sage.protocol import SageProtocol
from areno.experimental.sage.trainer import SageBackend, SageConfig, calibrate, evaluate, predictions
from areno.models.qwen3_5.sage import TARGETS, DecisionTail, SageBackbone
from examples.jev.sage.business import SEED, key


def read_mixture(path: Path):
    records = {"train": [], "dev": [], "test": []}
    counts = defaultdict(Counter)
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            fingerprint = key(item)
            if not fingerprint or fingerprint in seen or len(item["targets"]) != 1:
                raise ValueError("Require unique inputs with one labeled question")
            seen.add(fingerprint)
            records[item["split"]].append(item)
            counts[item["source"]][item["split"]] += 1
    if not counts or any(set(v) != records.keys() for v in counts.values()):
        raise ValueError("Every source must have train, dev and test samples")
    return records, counts


def stream_batches(train, size, rng):
    # Bound padding without sorting entire epochs by domain or answer type.
    while True:
        order = list(train)
        rng.shuffle(order)
        for start in range(0, len(order), size * 8):
            window = sorted(order[start : start + size * 8], key=lambda item: item["length"])
            groups = [window[i : i + size] for i in range(0, len(window), size)]
            rng.shuffle(groups)
            yield from groups


@torch.no_grad()
def encode(stream, rows, budget):
    pending = list(blocks(sorted(rows, key=lambda r: len(r.tokens)), budget))[::-1]
    while pending:
        part = pending.pop()
        try:
            ids, lengths, positions = inputs(part, stream.device)
            features = stream.features(stream.embed(ids), lengths, positions).cpu()
        except torch.cuda.OutOfMemoryError:
            if len(part) == 1:
                raise
            half = len(part) // 2
            pending.extend((part[half:], part[:half]))
            continue
        if len(features) != len(part) or not torch.isfinite(features).all():
            raise ValueError("Expected one finite marker state per example")
        for row, vector in zip(part, features, strict=True):
            row.features["hidden"] = vector


def run(args):
    data, counts = read_mixture(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda", 0)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    limit_memory(device, args.reserve_gib)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = random.Random(SEED)
    protocol = SageProtocol(args.ckpt, 1536)
    total, step, samples, tokens = 0.0, 0, 0, 0
    best, best_step, best_dev, reference = None, None, None, None
    dev_metrics = None
    seen, recent = Counter(), deque(maxlen=10)
    source_scores = {}
    seq = 0
    last_emit = -100.0
    lr = args.lr

    def emit(phase, force=False):
        nonlocal seq, last_emit
        if not force and time.monotonic() - last_emit < 4:
            return
        last_emit = time.monotonic()
        batch_n = sum(m["samples"] for m in recent)
        rate = sum(m["tokens"] for m in recent) / max(1e-6, sum(m["elapsed"] for m in recent))
        sources = [
            {"name": name, **counts[name], "seen": seen[name], **source_scores.get(name, {})} for name in sorted(counts)
        ]
        info = {
            "seq": seq,
            "phase": phase,
            "seconds": round(total, 3),
            "duration": args.seconds,
            "step": step,
            "batch_size": args.batch_size,
            "samples": samples,
            "tokens": tokens,
            "tokens_per_second": round(rate, 2),
            "lr": lr,
            "sources": sources,
        }
        if batch_n:
            for k in ("loss", "accuracy"):
                info[k] = sum(m[k] * m["samples"] for m in recent) / batch_n
        if dev_metrics:
            info.update(dev_accuracy=dev_metrics["accuracy"], dev_nll=dev_metrics["nll"], selected_step=best_step)
        with (args.output / "progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(info, allow_nan=False) + "\n")
        print("SAGE", phase, step, samples, round(total, 1), round(rate), info.get("loss"), flush=True)
        seq += 1

    def render(items, shuffle=False):
        return [protocol.rows(item, rng=rng if shuffle else None)[0] for item in items]

    def validate():
        nonlocal best, best_step, best_dev, reference, dev_metrics
        out = predictions(tail, dev, args.batch_size)
        dev_metrics = evaluate(*out, calibrate(*out))
        if best_dev is None or dev_metrics["nll"] < best_dev["nll"]:
            best_dev, best_step = dev_metrics, step
            tail.decision["temperature"] = best_dev["temperature"]
            best = tail.snapshot(MODEL)
            reference = out[0][: args.batch_size].clone()
        emit("validate", True)

    emit("load", True)
    stream = SageBackbone(args.ckpt, device, 1536)
    stream.load()
    lora = LoraConfig(rank=64, alpha=128, target_modules=TARGETS)
    tail = DecisionTail(stream, protocol.config.copy(), lora, SEED)
    original = tail.snapshot(MODEL)
    emit("prepare", True)
    dev = render(data["dev"])
    with torch.no_grad():
        budget = choose_budget(stream, sorted(dev, key=lambda row: len(row.tokens)), 4096)
    longest = max(item["length"] for split in data.values() for item in split)
    budget = max(budget, longest + 16, 1536)
    for i in range(0, len(dev), args.batch_size):
        encode(stream, dev[i : i + args.batch_size], budget)
        emit("prepare")
    base_dev = evaluate(*predictions(tail, dev, args.batch_size), protocol.config["temperature"])
    print("SAGE dev before", base_dev, "budget", budget, flush=True)
    with tempfile.TemporaryDirectory() as temp:
        cfg = SageConfig(Path(temp), args.batch_size, args.batch_size, 3, args.lr, SEED)
        sdk = Trainer(
            world_size=1,
            model_path=str(args.ckpt),
            backend_type=CUDA,
            backend_factory=partial(SageBackend, tail, cfg, len(data["train"]), MODEL),
            metrics_log_dir=temp,
        )
        try:
            sdk.init()
            start = time.monotonic()
            next_eval = min(60, args.seconds)
            for items in stream_batches(data["train"], args.batch_size, rng):
                t = time.monotonic()
                if step and t - start >= args.seconds:
                    break
                rows = render(items, shuffle=True)
                encode(stream, rows, budget)
                metrics = sdk.train(rows, sage_loss, mini_bs=args.batch_size)
                torch.cuda.synchronize(device)
                delta = time.monotonic() - t
                step += 1
                n_tokens = sum(len(r.tokens) for r in rows)
                seen.update(item["source"] for item in items)
                tokens += n_tokens
                samples += len(rows)
                lr = metrics["lr"]
                total = time.monotonic() - start
                recent.append(dict(metrics, elapsed=delta, tokens=n_tokens))
                emit("train", step == 1)
                if total >= next_eval:
                    validate()
                    next_eval += 120
                expected_seconds = sum(m["elapsed"] for m in recent) / len(recent)
                if total + expected_seconds / 2 >= args.seconds:
                    break
            total = time.monotonic() - start
            validate()
        finally:
            sdk.close()
    # The test split is only scored after all selection decisions are complete.
    emit("test", True)
    test = render(data["test"])
    for i in range(0, len(test), args.batch_size):
        encode(stream, test[i : i + args.batch_size], budget)
        emit("test")
    tail.restore(original)
    before = predictions(tail, test, args.batch_size)
    tail.restore(best)
    check = predictions(tail, dev[: args.batch_size], args.batch_size)[0]
    torch.testing.assert_close(check, reference, rtol=0, atol=0)
    after = predictions(tail, test, args.batch_size)
    args.output.joinpath("final").mkdir()
    for name, payload in best.items():
        (args.output / "final" / name).write_bytes(payload)
    tail.restore(args.output / "final")
    torch.testing.assert_close(predictions(tail, dev[: args.batch_size], args.batch_size)[0], reference, rtol=0, atol=0)
    report = {
        "model": MODEL,
        "revision": REVISION,
        "seed": SEED,
        "seconds": total,
        "steps": step,
        "selected_step": best_step,
        "best_dev": best_dev,
        "base_dev": base_dev,
        "batch_size": args.batch_size,
        "samples": samples,
        "tokens": tokens,
        "lr": args.lr,
        "feature_budget": budget,
        "reload_equal": True,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "min_free_mib": min(args.free) / 2**20,
        "datasets": {},
        "overall": decision_report(test, before, after, protocol.config["temperature"], best_dev["temperature"]),
    }
    for name in counts:
        ids = [i for i, item in enumerate(data["test"]) if item["source"] == name]
        detail = decision_report(
            [test[i] for i in ids],
            tuple(x[ids] for x in before),
            tuple(x[ids] for x in after),
            protocol.config["temperature"],
            best_dev["temperature"],
        )
        report["datasets"][name] = dict(counts[name], seen=seen[name], **detail)
        source_scores[name] = {
            "base": detail["base"]["accuracy"],
            "tuned": detail["adapted"]["accuracy"],
            "macro_f1": detail["adapted"]["macro_f1"],
        }
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    dev_metrics = best_dev
    emit("complete", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--reserve-gib", type=float, default=6.0)
    args = parser.parse_args()
    if not 0 < args.seconds <= 86400 or not 1 <= args.batch_size <= 256 or not 0 < args.lr < 1:
        parser.error("Invalid duration, batch size or learning rate")
    args.free = [torch.cuda.mem_get_info(0)[0]]
    stopped = threading.Event()

    def sample():
        while not stopped.wait(0.1):
            free = torch.cuda.mem_get_info(0)[0]
            args.free.append(free)
            if free < math.ceil(args.reserve_gib * 2**30):
                print("GPU headroom below the requested reserve. Stopping.", flush=True)
                _thread.interrupt_main()
                break

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        run(args)
    finally:
        stopped.set()
        thread.join()
    print("SAGE minimum free MiB", min(args.free) / 2**20, flush=True)


if __name__ == "__main__":
    main()
