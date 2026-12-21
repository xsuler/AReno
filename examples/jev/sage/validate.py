"""Disposable GPU validation. Emit metrics and verify a memory-only training round trip."""

import json
import sys
import threading

import torch

from areno.experimental.sage.__main__ import run
from areno.experimental.sage.cache import limit_memory


def main():
    device = torch.device("cuda", 0)
    limit_memory(device, 6)
    measurements = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            measurements.append(torch.cuda.mem_get_info(device)[0])
            stop.wait(0.1)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        summary, report, parts = run(sys.argv[1:], on_checkpoint=lambda *args: None)
    finally:
        stop.set()
        monitor.join()
    if not summary["reload_equal"] or parts is None:
        raise RuntimeError("in-memory round trip failed")
    for key in (
        "steps",
        "batch_size",
        "trainable_parameters",
        "max_allocated_mib",
        "reload_equal",
        "mean_step_seconds",
        "feature_seconds",
        "train_seconds",
        "max_reserved_mib",
        "elapsed_seconds",
    ):
        print("SAGE", key, summary[key], flush=True)
    for key in ("base", "adapted"):
        print(
            "SAGE",
            key,
            json.dumps({k: report[key][k] for k in ("accuracy", "macro_f1", "nll", "ece", "brier")}),
            flush=True,
        )
    print("SAGE min_free_mib", min(measurements) / 2**20, flush=True)
    if min(measurements) < 6 * 2**30:
        raise RuntimeError("insufficient observed VRAM reserve")
    print("SAGE validated", flush=True)


if __name__ == "__main__":
    main()
