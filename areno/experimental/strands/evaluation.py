"""Paired reporting on the same ordered, held-out decision questions."""

from __future__ import annotations

from collections import Counter

import torch

from areno.api.models import TrainSequence
from areno.experimental.strands.trainer import evaluate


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
    base = evaluate(*before, base_temperature)
    tuned = evaluate(*after, adapted_temperature)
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
