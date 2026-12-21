"""Pre-tokenized JEV inputs and calibrated responses for local and hosted execution."""

import json
from pathlib import Path

from .batching import MAX_TOKENS


def responses(questions, rows, scores, *, systemone=False):
    answers = {}
    for name, row, values in zip(questions, rows, scores, strict=True):
        names = row.features["names"]
        kind = row.features["kind"]
        probs = dict(zip(names, values[: len(names)], strict=True))
        top = max(probs, key=probs.get)
        answer = {"type": kind}
        if not systemone:
            answer.update(top_option=top, probabilities=probs)
        elif kind != "noul":
            answer["probabilities"] = probs
        if kind == "choice":
            answer["choice"] = top
            if systemone:
                n = len(names)
                answer["confidence"] = max(0.0, min(1.0, (n * probs[top] - 1) / (n - 1)))
        elif kind == "noul":
            answer["noul"] = probs["true"]
        else:
            answer["score"] = sum(i * p for i, p in enumerate(probs.values()))
            if systemone:
                levels = questions[name]["criteria"]
                answer["legend"] = dict(zip(names, levels, strict=True))
                center = (len(names) - 1) / 2
                baseline = sum(abs(i - center) for i in range(len(names))) / len(names)
                distance = sum(abs(i - int(top)) * p for i, p in enumerate(probs.values()))
                answer["confidence"] = max(0.0, 1 - distance / baseline)
        answers[name] = answer
    return answers


class SageScorer:
    """Scorer for AReno serve and embedded, dynamically batched JEV workers."""

    def __init__(self, model_path, checkpoint, *, paired=False, local=False):
        import torch

        from .cache import limit_memory
        from .execution import Execution
        from .protocol import SageProtocol

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA required")
        model = Path(model_path)
        self.paired = paired
        self.protocol = SageProtocol(model, MAX_TOKENS)
        if local and limit_memory(torch.device("cuda", 0), 6) < 15000 * 1024**2:
            raise RuntimeError("Insufficient VRAM for local Sage serving")
        self.execution = Execution(model, Path(checkpoint), paired, graphs=not local)
        self.temperature = self.execution.tail.decision["temperature"]
        # Admission limit is separate from the shape-specific GPU microbatch budget.
        free_mib = torch.cuda.mem_get_info()[0] // 1024**2
        self.limit = 8 if local else min(256, max(16, (free_mib - 1024) // 256 * 16))

    def stats(self):
        import torch

        return {
            "max_running_requests": self.limit,
            "graph_replays": self.execution.replays,
            "graph_tokens": self.execution.budget or 0,
            "peak_mib": torch.cuda.max_memory_reserved() // 1024**2,
        }

    def close(self):
        self.execution = None

    def decide(self, state, questions):
        """AReno JEV transport. Multiple questions share the same prompt tokens."""
        try:
            names, rows = self.encode({"state": state, "questions": questions})
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("Invalid decision request") from exc
        return responses(names, rows, self.score(rows), systemone=True), len(rows[0].tokens)

    def score(self, rows, callback=lambda *_: None):
        import torch

        # A request has one shared noncausal prompt with a marker per question.
        # Score it once, including when the evaluation targets only a subset.
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault(tuple(row.tokens), []).append(i)
        ordered = sorted(groups, key=len)
        results = [None] * len(rows)
        width = 510 if self.paired else 255
        done = 0
        start = 0
        while start < len(ordered):
            end = start + 1
            tokens = len(ordered[start])
            while end < len(ordered) and end - start < self.limit and tokens + len(ordered[end]) <= MAX_TOKENS:
                tokens += len(ordered[end])
                end += 1
            batch = ordered[start:end]
            start = end
            flat = torch.tensor([tok for row in batch for tok in row], dtype=torch.long)
            outputs = self.execution.run(flat, list(map(len, batch))).cpu().tolist()
            for prompt, output in zip(batch, outputs, strict=True):
                for index in groups[prompt]:
                    offset = rows[index].features["field"] * width
                    results[index] = output[offset : offset + width]
                    done += 1
            callback(done, 32, done / len(rows))
        scores = torch.tensor(results, dtype=torch.float32)
        if scores.shape != (len(rows), width) or not torch.isfinite(scores).all():
            raise RuntimeError("Invalid decision scores")
        counts = torch.tensor([len(r.features["names"]) for r in rows])
        mask = torch.arange(255)[None, :] >= counts[:, None]
        tuned = scores[:, -255:].masked_fill(mask, -torch.inf)
        if not self.paired:
            return (tuned / self.temperature).softmax(-1).tolist()
        from areno.experimental.sage.evaluation import decision_report

        base = scores[:, :255].masked_fill(mask, -torch.inf)
        targets = torch.zeros_like(tuned)
        for row, t in zip(rows, targets, strict=True):
            values = row.features["target"]
            t[: len(values)] = torch.tensor(values)
        return decision_report(
            rows, (base, targets), (tuned, targets), self.protocol.config["temperature"], self.temperature
        )

    def encode(self, request):
        questions = self.protocol.questions(request)
        return questions, self.protocol.render(request)

    def predict(self, request):
        questions, rows = self.encode(request)
        return responses(questions, rows, self.score(rows))

    def predict_many(self, work):
        # Reject invalid input per caller, without dropping other requests in the same prefill.
        packed, valid, answers = [], [], {}
        for item in work:
            try:
                questions, rows = self.encode(item["input"])
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                answers[item["id"]] = {"error": "invalid_request"}
                continue
            model = item["input"].get("model") if isinstance(item["input"], dict) else None
            valid.append((item["id"], questions, rows, len(packed), model))
            packed.extend(rows)
        if packed:
            scores = self.score(packed)
            for key, questions, rows, start, model in valid:
                result = responses(questions, rows, scores[start : start + len(rows)], systemone=bool(model))
                if model:
                    result = {
                        "model": model,
                        "answers": result,
                        "usage": {"input_tokens": len(rows[0].tokens), "output_tokens": 0},
                    }
                answers[key] = result
        return answers

    def evaluate(self, path, callback):
        if not self.paired:
            raise ValueError("Evaluation requires both policies")
        rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record["split"] != "test":
                    raise ValueError("Only the evaluation split is accepted")
                rows.extend(self.protocol.rows(record))
        return self.score(rows, callback)
