"""Score text JEV questions with the same INT4 forward used for training."""

import argparse
import json
from pathlib import Path

import torch

from areno import LoraConfig
from areno.experimental.wemm.cache import blocks, inputs, limit_memory
from areno.experimental.wemm.protocol import WeMMProtocol
from areno.models.qwen3_5.wemm import TARGETS, DecisionTail, WeMMBackbone


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    limit_memory(device, 6)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    protocol = WeMMProtocol(args.ckpt, 768)
    questions = protocol.questions(request)
    rows = [protocol.encode(request.get("state", ""), question) for question in questions.values()]
    stream = WeMMBackbone(args.ckpt, device, 768)
    stream.load()
    lora = (
        LoraConfig(adapter_path=str(args.adapter))
        if args.adapter
        else LoraConfig(rank=64, alpha=128, target_modules=TARGETS)
    )
    tail = DecisionTail(stream, protocol.config.copy(), lora, 20260920).eval()
    if args.adapter:
        tail.restore(args.adapter)
    results = []
    for group in blocks(rows, 1536):
        ids, lengths = inputs(group, device)
        hidden = stream.features(stream.embed(ids), lengths)
        counts = torch.tensor([len(r.features["names"]) for r in group], device=device)
        p = (tail(hidden, counts) / tail.decision["temperature"]).softmax(-1)
        for row, probabilities in zip(group, p.tolist(), strict=True):
            names = row.features["names"]
            results.append(dict(zip(names, probabilities[: len(names)], strict=True)))
    print(json.dumps(dict(zip(questions, results, strict=True)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
