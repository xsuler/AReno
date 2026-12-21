"""Score a text request, or compare the base model with Strands golden vectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from areno import LoraConfig
from areno.api.models import TrainSequence
from areno.experimental.strands.cache import _inputs, blocks, limit_memory
from areno.experimental.strands.protocol import StrandsProtocol
from areno.models.gemma4.strands import DecisionTail, GemmaStream


def golden_rows(root: Path, protocol: StrandsProtocol, max_length: int) -> tuple[list[TrainSequence], int]:
    """Check every text prompt boundary, then select by length only."""
    rows, checked = [], 0
    with (root / "golden_vectors.jsonl").open(encoding="utf-8") as data:
        for number, line in enumerate(data, 1):
            vector = json.loads(line)
            if vector["images"]:
                continue
            request = vector["request"]
            for name, question in protocol.questions(request).items():
                expected = vector["questions"][name]
                row = protocol.encode(request.get("state", ""), question)
                n = len(row.features["names"])
                if (
                    row.tokens != vector["state_ids"] + expected["question_ids"]
                    or row.features["state_len"] != len(vector["state_ids"])
                    or expected["codes"] != protocol.codes[:n]
                    or len(expected["probabilities"]) != n
                ):
                    raise ValueError(f"golden vector mismatch on line {number}, question {name}")
                checked += 1
                if len(row.tokens) <= max_length:
                    row.features["reference"] = expected["probabilities"]
                    rows.append(row)
    return rows, checked


@torch.no_grad()
def score(stream: GemmaStream, rows: list[TrainSequence], config: dict, adapter: Path | None) -> None:
    """Score a single bounded window and retain the original question order."""
    groups = list(blocks(sorted(rows, key=lambda row: len(row.tokens)), 4096))
    if sum(len(g) * len(g[-1].tokens) for g in groups) > 524288:
        raise ValueError("split this request into smaller groups of questions")
    inputs = [_inputs(g, stream.device) for g in groups]
    states = stream.encode(inputs)
    lora = LoraConfig(adapter_path=str(adapter)) if adapter else LoraConfig(rank=64, alpha=128)
    model = DecisionTail(stream, config, lora, seed=20260920).eval()
    if adapter:
        model.restore(adapter)
    for group, batch, hidden in zip(groups, inputs, states, strict=True):
        counts = torch.tensor([len(row.features["names"]) for row in group], device=stream.device)
        logits = model(hidden, batch[1], batch[2], counts)
        probs = (logits / model.decision["temperature"]).softmax(-1).tolist()
        for row, values in zip(group, probs, strict=True):
            row.features["probabilities"] = values[: len(row.features["names"])]


def agreement(rows: list[TrainSequence]) -> dict:
    """Use the numerical gates in strands-decider/tests/core_conformance.py."""
    if not rows:
        raise ValueError("no eligible golden questions")
    hits, errors = 0, []
    for row in rows:
        ours, ref = row.features["probabilities"], row.features["reference"]
        hits += ours.index(max(ours)) == ref.index(max(ref))
        errors.append(max(abs(a - b) for a, b in zip(ours, ref, strict=True)))
    n = len(rows)
    top1, mean = hits / n, sum(errors) / n
    return {
        "questions": n,
        "top1": top1,
        "mean_abs_dp": mean,
        "max_abs_dp": max(errors),
        "passed": n >= 1000 and top1 >= 0.98 and mean <= 0.02,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="The complete final directory from training")
    parser.add_argument("--reserve-gib", type=float, default=6)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--request", type=Path, help="A JSON object with state and questions")
    group.add_argument("--verify", action="store_true", help="Check text references up to 3072 tokens")
    args = parser.parse_args()
    if args.verify and args.adapter:
        parser.error("the golden vectors describe the base checkpoint only")
    device = torch.device("cuda", 0)
    limit_memory(device, args.reserve_gib)
    protocol = StrandsProtocol(args.ckpt, 32768 if args.verify else 3072)
    if args.verify:
        rows, checked = golden_rows(args.ckpt, protocol, 3072)
    else:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        questions = protocol.questions(request)
        rows = [protocol.encode(request.get("state", ""), q) for q in questions.values()]
    layers = 2
    if args.adapter:
        metadata = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        layers = len(metadata["layers_to_transform"])
    stream = GemmaStream(args.ckpt, device, 3072, layers)
    score(stream, rows, protocol.config, args.adapter)
    if args.verify:
        result = agreement(rows)
        print(json.dumps({"text_prompts_checked": checked, **result}, allow_nan=False))
        if not result["passed"]:
            raise SystemExit(1)
    else:
        output = {}
        for key, row in zip(questions, rows, strict=True):
            probs = dict(zip(row.features["names"], row.features["probabilities"], strict=True))
            output[key] = {"top_option": max(probs, key=probs.get), "probabilities": probs}
        print(json.dumps(output, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
