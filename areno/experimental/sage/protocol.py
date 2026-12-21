"""Sage-Decision 1.5 text schema, chat rendering and answer positions.

The prompt and symbol ordering follow Shanghai AI Laboratory's Apache-2.0
inference.py for Sage-Decision-1.5-9B. This implementation uses a bounded
text-only codebook and never imports code from a downloaded snapshot.
"""

from __future__ import annotations

import json
import math
import random
import string
from pathlib import Path

from areno.api.models import TrainSequence

MAX_CHOICES = 255
MAX_FIELDS = 8
MARKER_ID = 248077
_SYSTEM = (
    "You are a careful decision assistant. Use the state and decision schema in "
    "the user message to make the requested decisions. For every field, choose "
    "exactly one answer symbol (e.g. A, B, C, ...) from its listed options and "
    "return one valid JSON object mapping each field name to its chosen symbol. "
    "Use the field names and symbols exactly as given. Do not include "
    "explanations, Markdown, or extra text."
)
_NOUL = {
    "false": "The answer is no (negative, or disagree with the claim).",
    "true": "The answer is yes (affirmative, or align with the claim).",
}


def _distribution(target, names: list[str]) -> list[float]:
    if isinstance(target, dict):
        if set(target) != set(names):
            raise ValueError("target keys must match the options")
        values = [float(target[name]) for name in names]
    else:
        label = str(target).lower() if isinstance(target, bool) else str(target)
        values = [float(name == label) for name in names]
    if any(not math.isfinite(p) or p < 0 for p in values) or not math.isclose(sum(values), 1.0, abs_tol=1e-5):
        raise ValueError("expected a valid option or probability distribution")
    return values


def _choices(question: dict, rng: random.Random | None) -> tuple[str, list[str], list[str]]:
    criteria = question.get("criteria")
    kind = question.get("type")
    if kind is None:
        if isinstance(criteria, list):
            kind = "score"
        elif isinstance(criteria, dict) and not criteria.keys() <= _NOUL.keys():
            kind = "choice"
        else:
            kind = "noul"
    if question.get("multiple"):
        raise ValueError("one option per decision is required")
    if kind == "choice" and isinstance(criteria, dict) and 2 <= len(criteria) <= MAX_CHOICES:
        names = list(criteria)
        if not all(isinstance(k, str) and k for k in names):
            raise ValueError("expected nonempty string option names")
        if rng is not None:
            rng.shuffle(names)
        return kind, names, [f"{k}: {criteria[k]}" for k in names]
    if kind == "score" and isinstance(criteria, list) and 2 <= len(criteria) <= 10:
        levels = list(map(str, criteria))
        if len(set(levels)) != len(levels) or not all(levels):
            raise ValueError("levels must be distinct and nonempty")
        return kind, [str(i) for i in range(len(levels))], [f"{i}: {v}" for i, v in enumerate(levels)]
    if kind == "noul" and (criteria is None or isinstance(criteria, dict)):
        descriptions = dict(_NOUL)
        for name, desc in (criteria or {}).items():
            key = {"yes": "true", "no": "false", "0": "false", "1": "true"}.get(name, name)
            if key not in _NOUL:
                raise ValueError("invalid binary options")
            descriptions[key] = str(desc)
        return kind, list(_NOUL), ["no: " + descriptions["false"], "yes: " + descriptions["true"]]
    raise ValueError(f"invalid {kind} criteria")


class SageProtocol:
    """Share the same prompt across fields, with one supervised position per field."""

    def __init__(self, path: str | Path, max_length: int):
        from tokenizers import Tokenizer

        path = Path(path)
        model = json.loads((path / "config.json").read_text(encoding="utf-8"))
        policy = model.get("sage_decision_attention", {})
        if (
            policy.get("mode") != "noncausal_full_attention"
            or policy.get("full_attention_layers") != 8
            or policy.get("gated_delta_net_layers") != 24
            or policy.get("head") != "marker"
            or not 0 < max_length <= 32768
        ):
            raise ValueError("expected the Sage-Decision-1.5-9B marker checkpoint and valid length")
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if self._ids("<decision>") != [MARKER_ID]:
            raise ValueError("unexpected decision marker")
        self.codes = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
        for value in range(0x4E00, 0xA000):
            if len(self.codes) == MAX_CHOICES:
                break
            if len(self._ids(chr(value))) == 1:
                self.codes.append(chr(value))
        encoded = [self._ids(symbol) for symbol in self.codes]
        if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != MAX_CHOICES:
            raise ValueError("invalid Sage single-token codebook")
        self.config = {
            "format_id": "sage-decision-1.5",
            "temperature": 1.13924391,
            "codes": self.codes,
            "token_ids": [ids[0] for ids in encoded],
            "marker_id": MARKER_ID,
        }

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    @staticmethod
    def questions(request: dict) -> dict:
        if any(request.get(k) for k in ("images", "videos", "video", "audio")):
            raise ValueError("Sage JEV only accepts text")
        fields = request["questions"]
        if not isinstance(fields, dict) or not 1 <= len(fields) <= MAX_FIELDS:
            raise ValueError("expected one to eight questions")
        if not all(isinstance(k, str) and k and isinstance(q, dict) for k, q in fields.items()):
            raise ValueError("expected named questions")
        return fields

    def render(self, request: dict, targets: dict | None = None, *, rng: random.Random | None = None) -> list[TrainSequence]:
        fields = self.questions(request)
        if targets is not None and (
            not isinstance(targets, dict)
            or not targets
            or not targets.keys() <= fields.keys()
            or any(v is None for v in targets.values())
        ):
            raise ValueError("each target must name a question and provide an answer")
        state = json.dumps(request.get("state"), ensure_ascii=False, indent=2, allow_nan=False)
        lines = ["Return one answer for every field using the supplied answer symbols.", "", "## State", state, "## Decision schema"]
        rows = []
        for field, question in fields.items():
            kind, names, options = _choices(question, rng)
            lines.append(f"{field}: {question.get('instructions', '')}")
            lines.extend(f"    {symbol} = {value}" for symbol, value in zip(self.codes, options))
            rows.append((field, kind, names))
        body = "\n".join(lines)
        if any(tag in body for tag in ("<decision>", "<decision_option>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>")):
            raise ValueError("reserved control token in input")
        skeleton = json.dumps(dict.fromkeys(fields, "<decision>"), ensure_ascii=False, indent=4)
        tokens = self._ids(
            f"<|im_start|>system\n{_SYSTEM}<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{skeleton}<|im_end|>\n"
        )
        if len(tokens) > self.max_length:
            raise ValueError(f"prompt length {len(tokens)} exceeds {self.max_length}, refusing to truncate options")
        positions = [i - 1 for i, tok in enumerate(tokens) if tok == MARKER_ID]
        if len(positions) != len(rows) or positions[0] < 0:
            raise ValueError("invalid decision markers")
        return [
            TrainSequence(
                tokens=tokens,
                features={
                    "kind": kind,
                    "names": names,
                    "field": i,
                    "position": positions[i],
                    "positions": positions,
                    "target": _distribution(targets[key], names) if targets is not None else None,
                },
            )
            for i, (key, kind, names) in enumerate(rows)
            if targets is None or key in targets
        ]

    def encode(self, state, question: dict, target=None, *, rng: random.Random | None = None) -> TrainSequence:
        request = {"state": state, "questions": {"answer": question}}
        return self.render(request, None if target is None else {"answer": target}, rng=rng)[0]

    def rows(self, record: dict, *, rng: random.Random | None = None) -> list[TrainSequence]:
        self.questions(record["request"])
        if not isinstance(record["targets"], dict):
            raise ValueError("expected named decision targets")
        return self.render(record["request"], record["targets"], rng=rng)
