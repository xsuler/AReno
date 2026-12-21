"""Paired reporting on the same ordered, held-out decision questions."""

from __future__ import annotations

from collections import Counter

import torch

from areno.api.models import TrainSequence
from areno.experimental.wemm.trainer import evaluate


def confidence(probs: torch.Tensor, counts: torch.Tensor, ordinal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized confidence for categorical questions and unsmoothed ordinal scores."""
    levels = torch.arange(probs.shape[-1], dtype=probs.dtype, device=probs.device)
    expected = (probs * levels).sum(-1)
    variance = ((levels - expected[:, None]).square() * probs).sum(-1)
    span = (counts - 1).clamp_min(1)
    categorical = (counts * probs.amax(-1) - 1) / span
    score = 1 - 2 * variance.sqrt() / span
    return torch.where(ordinal, score, categorical).clamp(0, 1), expected


def _decisions(rows, logits: torch.Tensor, target: torch.Tensor, temperature: float) -> dict:
    kinds = [r.features.get("kind", "choice") for r in rows]
    counts = torch.tensor([len(r.features["names"]) for r in rows], device=logits.device)
    ordinal = torch.tensor([kind == "score" for kind in kinds], device=logits.device)
    probs = (logits / temperature).softmax(-1)
    conf, expected = confidence(probs, counts, ordinal)
    correct = (logits.argmax(-1) == target.argmax(-1)).float()
    bins = (conf.double() * 10).long().clamp(max=9)
    # Each bin's contribution is its fraction of rows times the absolute calibration gap.
    errors = torch.zeros(10, device=logits.device).scatter_add_(0, bins, correct - conf.float())
    result = evaluate(logits, target, temperature)
    result.update(
        mean_confidence=float(conf.mean()),
        ece=float(errors.abs().sum() / len(rows)),
        total_variation=float((probs - target).abs().sum(-1).mean() * 0.5),
    )
    if ordinal.any():
        result["score_mae"] = float((expected[ordinal] - target[ordinal].argmax(-1)).abs().mean())

    def group(mask):
        n = int(mask.sum())
        if not n:
            return None
        return {"samples": n, "accuracy": float(correct[mask].mean()), "mean_confidence": float(conf[mask].mean())}

    result["by_kind"] = {
        name: group(torch.tensor([k == name for k in kinds], device=logits.device)) for name in sorted(set(kinds))
    }
    bands = {"low": conf < 0.5, "mid": (conf >= 0.5) & (conf < 0.9), "high": conf >= 0.9}
    result["by_confidence"] = {name: values for name, mask in bands.items() if (values := group(mask))}
    return result


def _macro_f1(actual: list[str], predicted: list[str]) -> float:
    truth, guesses = Counter(actual), Counter(predicted)
    hits = Counter(a for a, b in zip(actual, predicted, strict=True) if a == b)
    classes = truth.keys() | guesses.keys()
    return sum(2 * hits[k] / (truth[k] + guesses[k]) for k in classes) / len(classes)


@torch.no_grad()
def decision_report(
    rows: list[TrainSequence],
    before: tuple[torch.Tensor, torch.Tensor],
    after: tuple[torch.Tensor, torch.Tensor],
    base_temperature: float,
    adapted_temperature: float,
) -> dict:
    """Use option names across rows, even when option order varies. Never include input text."""
    if not rows or len(rows) != len(before[0]) or before[0].shape != after[0].shape:
        raise ValueError("evaluation requires matching, nonempty predictions")
    if not torch.equal(before[1], after[1]) or before[1].shape != before[0].shape:
        raise ValueError("evaluation targets must match")

    def labels(scores):
        return [str(row.features["names"][index]) for row, index in zip(rows, scores.argmax(-1).tolist(), strict=True)]

    actual, original, adapted = labels(before[1]), labels(before[0]), labels(after[0])
    base = _decisions(rows, *before, base_temperature)
    tuned = _decisions(rows, *after, adapted_temperature)
    base["macro_f1"] = _macro_f1(actual, original)
    tuned["macro_f1"] = _macro_f1(actual, adapted)
    improved = regressed = 0
    confusions = Counter()
    mistakes = []
    for i, (truth, old, new) in enumerate(zip(actual, original, adapted, strict=True), 1):
        improved += old != truth and new == truth
        regressed += old == truth and new != truth
        if truth != new:
            confusions[truth, new] += 1
            if len(mistakes) < 20:
                mistakes.append({"index": i, "actual": truth, "base": old, "adapted": new})
    return {
        "base": base,
        "adapted": tuned,
        "improved": improved,
        "regressed": regressed,
        "confusions": [{"actual": a, "predicted": p, "count": n} for (a, p), n in confusions.most_common(20)],
        "mistakes": mistakes,
    }
