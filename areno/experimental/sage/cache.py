"""Bounded execution and in-memory, answer-only activations for Sage-Decision."""

from __future__ import annotations

import math
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from areno.api.models import TrainSequence


def limit_memory(device: torch.device, reserve_gib: float) -> int:
    """Cap the caching allocator, leaving an extra GiB for CUDA and other libraries."""
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError("invalid VRAM reserve")
    free, total = torch.cuda.mem_get_info(device)
    limit = min(
        int(total * torch.cuda.memory.get_per_process_memory_fraction(device)),
        free - math.ceil((reserve_gib + 1) * 2**30),
    )
    if limit <= 0:
        raise ValueError("insufficient free GPU memory for requested reserve")
    torch.cuda.set_per_process_memory_fraction(limit / total, device)
    return limit


def blocks(rows: list[TrainSequence], budget: int):
    """Bound padded tokens, including the final short batch."""
    start = width = 0
    for i, row in enumerate(rows):
        length = len(row.tokens)
        if length > budget:
            raise ValueError(f"one prompt needs {length} tokens, exceeding the {budget} token budget")
        if max(length, width) * (i - start + 1) > budget:
            yield rows[start:i]
            start, width = i, 0
        width = max(width, length)
    if start < len(rows):
        yield rows[start:]


def inputs(rows, device):
    ids = pad_sequence([torch.tensor(row.tokens) for row in rows], batch_first=True)
    lengths = torch.tensor([len(row.tokens) for row in rows], device=device)
    positions = pad_sequence([torch.tensor(row.features["positions"]) for row in rows], batch_first=True).to(device)
    return ids, lengths, positions


def _encode(stream, rows):
    ids, lengths, positions = inputs(rows, stream.device)
    values = stream.features(stream.embed(ids), lengths, positions)
    return values.view(len(rows), positions.size(1), -1).cpu()


def choose_budget(stream, rows, maximum: int, *, encode=_encode) -> int:
    """Probe actual longest examples. Prefer larger batches within 3% of peak throughput."""
    width = len(rows[-1].tokens)
    if maximum < width:
        raise ValueError("one prompt exceeds the feature token budget")
    high = min(len(rows), maximum // width)
    sizes = sorted({min(high, max(1, n // width)) for n in (512, 1024, 2048, 4096, maximum)})
    results = {}
    for n in sizes:
        try:
            if not results:
                # Initialize GEMM and recurrent kernels outside the timings.
                encode(stream, rows[-1:])
            start = time.perf_counter()
            encode(stream, rows[-n:])
            results[n] = n / max(time.perf_counter() - start, 1e-9)
        except torch.cuda.OutOfMemoryError:
            break
    if not results:
        # Try just one example after the failed call's activations are released.
        torch.cuda.empty_cache()
        encode(stream, rows[-1:])
        return width
    speed = max(results.values())
    return max(n for n, rate in results.items() if rate >= speed * 0.97) * width


@torch.no_grad()
def prepare_features(stream, rows: list[TrainSequence], *, batch_tokens: int, report) -> float:
    start = time.perf_counter()
    # Every field of a request has the same complete prompt. Run it once and
    # distribute the marker states by field index, including partial labels.
    prompts: dict[tuple[int, ...], list[TrainSequence]] = {}
    for row in rows:
        prompts.setdefault(tuple(row.tokens), []).append(row)
    ordered = sorted((fields[0] for fields in prompts.values()), key=lambda r: len(r.tokens))
    depth = stream.config.num_hidden_layers

    def loaded(layer):
        if layer % 4 == 0 or layer == depth:
            report({"phase": "load", "layer": layer, "layers": depth})

    stream.load(loaded)
    # A single long prompt must not increase the padded batch size for short prompts.
    cutoff = min(batch_tokens, 4096)
    regular = [r for r in ordered if len(r.tokens) <= cutoff]
    long_rows = ordered[len(regular) :]
    if len(ordered[-1].tokens) > batch_tokens:
        raise ValueError("feature token budget is smaller than the longest prompt")
    budget = choose_budget(stream, regular, cutoff) if regular else cutoff
    report({"phase": "cache", "batch_tokens": budget, "rows": len(rows), "prompts": len(ordered)})
    # Sorting by length limits wasted padding. Splitting after OOM also covers
    # attention workspaces whose size varies nonlinearly with row count.
    done = 0
    pending = [[r] for r in reversed(long_rows)] + list(blocks(regular, budget))[::-1]
    while pending:
        group = pending.pop()
        try:
            features = _encode(stream, group)
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
            half = len(group) // 2
            pending.extend((group[half:], group[:half]))
            continue
        if not torch.isfinite(features).all():
            raise FloatingPointError("non-finite frozen Sage features")
        for row, values in zip(group, features, strict=True):
            fields = prompts.pop(tuple(row.tokens))
            for question in fields:
                question.features["hidden"] = values[question.features["field"]]
            done += len(fields)
        if not pending or len(pending) % 10 == 0:
            report(
                {
                    "phase": "encode",
                    "done": done,
                    "rows": len(rows),
                    "batch_tokens": budget,
                    "seconds": time.perf_counter() - start,
                }
            )
    # The optimizer only needs the last layer, which is reloaded in BF16.
    stream.layers.clear()
    del stream.table
    return time.perf_counter() - start
