"""Text JEV records at the Strands Decider v2 answer boundary."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from areno.api.jev.schema import candidate_ids
from areno.api.models import TrainSequence

_HEADERS = {
    "choice": "Select exactly one option.",
    "score": "Rate the state against the ordered levels below (lowest first).",
    "noul": "Decide whether the statement is true of the state.",
}
_NOUL = {"false": "the statement does not hold for this state", "true": "the statement holds for this state"}


def _content(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False, indent=2)
    raise ValueError("expected text or JSON object/array")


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


class StrandsProtocol:
    """Build state and question separately, never appending a target token."""

    def __init__(self, path: str | Path, max_length: int):
        from tokenizers import Tokenizer

        path = Path(path)
        self.config = json.loads((path / "decision_config.json").read_text(encoding="utf-8"))
        expected = {
            "interface": "strands-decider",
            "format_version": 1,
            "prompt": "strands-chat",
            "attention_mode": "prefix_bidir",
            "pooling": "last",
        }
        if (
            any(self.config.get(k) != v for k, v in expected.items())
            or "text" not in self.config["inputs"]
            or self.config.get("provenance", {}).get("base_model") != "google/gemma-4-31B-it"
        ):
            raise ValueError("expected a text-capable Strands v2 prefix_bidir checkpoint")
        for key in ("temperature", "final_logit_softcapping"):
            if not 0 < self.config[key] < math.inf:
                raise ValueError(f"invalid {key}")
        if not 0 < max_length <= self.config["max_length_validated"]:
            raise ValueError("max_length outside the validated checkpoint range")
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        # Controls are inserted by ID. User text spelling a control stays ordinary text.
        self.tokenizer.encode_special_tokens = True
        self.bos, self.open, self.close = (self.tokenizer.token_to_id(s) for s in ("<bos>", "<|turn>", "<turn|>"))
        if (self.bos, self.open, self.close) != (2, 105, 106):
            raise ValueError("incompatible Gemma turn tokens")
        self.codes = self.config["codes"]
        token_ids = self.config["token_ids"]
        if (
            len(self.codes) != 255
            or len(set(token_ids)) != 255
            or [self._ids(c) for c in self.codes] != [[i] for i in token_ids]
        ):
            raise ValueError("incompatible single-token readout codes")

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, state, question: dict, target=None, *, rng: random.Random | None = None) -> TrainSequence:
        criteria = question.get("criteria")
        if "type" not in question:
            if isinstance(criteria, list):
                inferred = "score"
            elif isinstance(criteria, dict) and not criteria.keys() <= _NOUL.keys():
                inferred = "choice"
            else:
                inferred = "noul"
            question = {**question, "type": inferred}
        kind = question["type"]
        if kind == "choice" and isinstance(criteria, dict) and 2 <= len(criteria) <= len(self.codes):
            details = criteria
        elif kind == "score" and isinstance(criteria, list) and 2 <= len(criteria) <= 10:
            details = {str(i): value for i, value in enumerate(criteria)}
        elif kind == "noul" and (criteria is None or isinstance(criteria, dict) and criteria.keys() <= _NOUL.keys()):
            details = {**_NOUL, **(criteria or {})}
        else:
            raise ValueError(f"invalid {kind} criteria")
        names = candidate_ids(question)
        if rng is not None and kind == "choice":
            rng.shuffle(names)
        state = _content(state)
        prefix = [self.bos, self.open] + self._ids("user\n<state>\n" + (state + "\n" if state else "") + "</state>\n")
        lines = [f'<question type="{kind}">', _HEADERS[kind]]
        instructions = _content(question.get("instructions"))
        if instructions:
            lines.append(instructions)
        lines.append("<options>")
        for code, name in zip(self.codes, names):
            title = " ".join(name.split())
            detail = " ".join(_content(details[name]).split())
            lines.append(f"{code}." + (f" {title}" if title else "") + (f" — {detail}" if detail else ""))
        lines.extend(["</options>", "Answer with the code of one option.", "</question>"])
        ids = prefix + self._ids("\n".join(lines)) + [self.close] + self._ids("\n") + [self.open] + self._ids("model\n")
        if len(ids) > self.max_length:
            raise ValueError(f"prompt length {len(ids)} exceeds {self.max_length}, refusing to truncate options")
        return TrainSequence(
            tokens=ids,
            features={
                "state_len": len(prefix),
                "names": names,
                "target": None if target is None else _distribution(target, names),
            },
        )

    @staticmethod
    def questions(request: dict) -> dict:
        if request.get("images") or request.get("audio") is not None:
            raise ValueError("Strands JEV only accepts text")
        questions = request["questions"]
        if not isinstance(questions, dict) or not questions or not all(isinstance(q, dict) for q in questions.values()):
            raise ValueError("expected named questions")
        return questions

    def rows(self, record: dict, *, rng: random.Random | None = None) -> list[TrainSequence]:
        request = record["request"]
        questions, targets = self.questions(request), record["targets"]
        if (
            not isinstance(targets, dict)
            or not targets
            or not targets.keys() <= questions.keys()
            or any(v is None for v in targets.values())
        ):
            raise ValueError("each target must name a question and provide an answer")
        return [self.encode(request.get("state", ""), questions[key], value, rng=rng) for key, value in targets.items()]
