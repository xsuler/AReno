"""Length-bucketed, bounded, reusable frozen hidden states for TP1 training."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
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


def layout(rows, device):
    return (
        torch.tensor([len(row.tokens) for row in rows], device=device),
        torch.tensor([row.features["state_len"] for row in rows], device=device),
    )


def _inputs(rows, device):
    tokens = pad_sequence([torch.tensor(row.tokens) for row in rows], batch_first=True)
    return (tokens.to(device), *layout(rows, device))


def _signature(stream) -> bytes:
    # A changed checkpoint, boundary or prompt must not reuse old activations.
    key = hashlib.sha256(b"areno-strands-bf16-v1")
    key.update((stream.path / "config.json").read_bytes())
    key.update(str(stream.first).encode())
    for name in sorted(set(stream.index.weight_map.values())):
        path = stream.path / name
        stat = path.stat()
        key.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return key.digest()


def _file(root, signature, group):
    key = hashlib.sha256(signature)
    for row in group:
        key.update(json.dumps((row.tokens, row.features["state_len"])).encode())
    return root / f"{key.hexdigest()}.safetensors"


@dataclass(frozen=True)
class _HiddenRow:
    path: Path
    index: int
    shape: tuple[int, int, int]
    dtype: torch.dtype


def hidden_rows(rows: list[TrainSequence]) -> list[torch.Tensor]:
    """Map just the current microbatch. Windows charges private mappings against commit space."""
    mapped: dict[Path, torch.Tensor] = {}
    result = []
    for row in rows:
        ref = row.features["hidden"]
        if isinstance(ref, torch.Tensor):
            result.append(ref)
            continue
        if ref.path not in mapped:
            batch = load_file(ref.path)["hidden"]
            if batch.dtype != ref.dtype or batch.shape != ref.shape:
                raise ValueError(f"invalid cached hidden states in {ref.path}")
            mapped[ref.path] = batch
        result.append(mapped[ref.path][ref.index, : len(row.tokens)])
    return result


@torch.no_grad()
def prepare_features(stream, rows, cache_dir: Path, *, window_tokens: int, batch_tokens: int, report):
    """Stream the prefix once per window and retain file references for later epochs."""
    if batch_tokens > window_tokens:
        raise ValueError("batch_tokens must not exceed window_tokens")
    cache_dir.mkdir(exist_ok=True, parents=True)
    signature = _signature(stream)
    ordered = sorted(rows, key=lambda row: len(row.tokens))
    groups = list(blocks(ordered, batch_tokens))
    files = [_file(cache_dir, signature, group) for group in groups]
    start = time.perf_counter()
    missing = [i for i, path in enumerate(files) if not path.exists()]
    required = sum(len(groups[i]) * len(groups[i][-1].tokens) for i in missing) * stream.config.hidden_size * 2
    report({"phase": "cache", "batches": len(groups), "missing": len(missing), "missing_bytes": required})
    if required > shutil.disk_usage(cache_dir).free:
        raise OSError(f"cache needs at least {required / 2**30:.2f} GiB free at {cache_dir}")
    cursor = 0
    while cursor < len(missing):
        selected, padded = [], 0
        while cursor < len(missing):
            i = missing[cursor]
            size = len(groups[i]) * len(groups[i][-1].tokens)
            if padded + size > window_tokens:
                break
            selected.append(i)
            padded += size
            cursor += 1

        def progress(layer):
            if layer % 10 == 0 or layer == stream.first:
                report({"phase": "encode", "layer": layer, "batches": cursor, "seconds": time.perf_counter() - start})

        inputs = [_inputs(groups[i], stream.device) for i in selected]
        states = stream.encode(inputs, progress)
        for index, tensor in zip(selected, states, strict=True):
            path = files[index]
            temp = path.with_suffix(".tmp")
            save_file({"hidden": tensor.cpu().contiguous()}, temp)
            temp.replace(path)
        del tensor, inputs, states

    for group, path in zip(groups, files, strict=True):
        shape = (len(group), len(group[-1].tokens), stream.config.hidden_size)
        for i, row in enumerate(group):
            row.features["hidden"] = _HiddenRow(path, i, shape, stream.config.dtype)
    return time.perf_counter() - start
