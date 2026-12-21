"""Disposable GPU validation. Emit metrics and verify a memory-only training round trip."""

import json
import sys
import threading

import torch

from areno.experimental.wemm.__main__ import run
from areno.experimental.wemm.cache import limit_memory
from areno.models.qwen3_5.wemm import GROUP, _linear, _pack, quantize_rows


@torch.no_grad()
def check_packing():
    weight = torch.randn((1152, 256), device="cuda", dtype=torch.bfloat16)
    codes, params = quantize_rows(weight)
    q = torch.stack([codes >> 4, codes & 15], dim=-1).float().view(1152, -1, GROUP)
    scale, zero = params.float().transpose(0, 1).unbind(-1)
    expected = ((q - 8) * scale[:, :, None] + zero[:, :, None]).flatten(1).bfloat16()
    projection = torch.nn.Linear(256, 1152, device="cuda", dtype=torch.bfloat16, bias=False)
    projection.weight.copy_(weight)
    _pack(projection)
    actual = _linear(projection, torch.eye(256, device="cuda", dtype=torch.bfloat16)).T
    torch.testing.assert_close(actual, expected, atol=0.033, rtol=0.01)
    print("WEMM INT4 verified", flush=True)


def main():
    device = torch.device("cuda", 0)
    limit_memory(device, 6)
    check_packing()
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
        "mean_step_seconds",
        "feature_seconds",
        "train_seconds",
        "max_reserved_mib",
        "elapsed_seconds",
    ):
        print("WEMM", key, summary[key], flush=True)
    for key in ("base", "adapted"):
        print(
            "WEMM",
            key,
            json.dumps({k: report[key][k] for k in ("accuracy", "macro_f1", "nll", "ece", "brier")}),
            flush=True,
        )
    print("WEMM min_free_mib", min(measurements) / 2**20, flush=True)
    if min(measurements) < 6 * 2**30:
        raise RuntimeError("insufficient observed VRAM reserve")
    print("WEMM validated", flush=True)


if __name__ == "__main__":
    main()
