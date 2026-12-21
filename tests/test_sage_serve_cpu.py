"""Sage serving dispatch, shape budgets and shared noncausal inputs."""

from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from areno.api.jev.serve import create_decision_app
from areno.api.models import BackendType
from areno.experimental.sage import serve
from areno.experimental.sage.batching import MAX_TOKENS, chunks, graph_budget


def test_sage_decision_transport(tmp_path, monkeypatch):
    (tmp_path / "decision_config.json").write_text('{"format_id":"sage-decision-1.5"}')
    closed = []

    class FakeScorer:
        def __init__(self, model, checkpoint):
            assert model == "base" and checkpoint == tmp_path

        def decide(self, state, questions):
            return {"valid": {"noul": 0.25}}, 42

        def close(self):
            closed.append(True)

    monkeypatch.setattr(serve, "SageScorer", FakeScorer)
    with TestClient(create_decision_app("base", tmp_path, backend_type=BackendType.CUDA)) as client:
        assert client.get("/health").json()["ready"]
        reply = client.post("/v1/systemone", json={"state": "a", "questions": {"valid": {"type": "noul"}}})
        assert reply.json()["answers"]["valid"]["noul"] == 0.25
        assert reply.json()["usage"]["input_tokens"] == 42
    assert closed == [True]
    with pytest.raises(ValueError, match="single-GPU"):
        with TestClient(create_decision_app("base", tmp_path, backend_type=BackendType.CUDA, tp_size=2)):
            pass


def test_sage_shared_prompt_and_temperature():
    scorer = serve.SageScorer.__new__(serve.SageScorer)
    scorer.limit, scorer.temperature, scorer.paired = 32, 2.0, False

    def run(ids, lengths):
        assert ids.tolist() == [9, 8, 7] and lengths == [3]
        output = torch.zeros(1, 510)
        output[0, 0] = output[0, 256] = 2
        return output

    scorer.execution = SimpleNamespace(run=run)
    rows = [
        SimpleNamespace(tokens=[9, 8, 7], features=dict(field=i, kind="choice", names=["a", "b"]))
        for i in range(2)
    ]
    scorer.encode = lambda request: (["one", "two"], rows)
    answers, tokens = scorer.decide("text", {})
    assert tokens == 3
    assert answers["one"]["choice"] == "a" and answers["two"]["choice"] == "b"
    assert answers["one"]["probabilities"]["a"] == pytest.approx(0.73105858)


def test_bounded_graph_shapes():
    lengths = [1, 128, 129, 1536, 1537, MAX_TOKENS] * 5
    budget = graph_budget(4096)
    seen = []
    for group, size, width in chunks(lengths, budget):
        assert size * width <= budget or size == 1
        assert all(lengths[i] <= width for i in group)
        seen.extend(group)
    assert sorted(seen) == list(range(len(lengths)))


def test_systemone_and_legacy_in_one_batch():
    scorer = serve.SageScorer.__new__(serve.SageScorer)
    fields = {"a": {}, "b": {}, "c": {"criteria": ["low", "high"]}}
    rows = [
        SimpleNamespace(tokens=[5, 6], features=dict(kind=kind, names=names))
        for kind, names in (("noul", ["false", "true"]), ("choice", ["L", "R"]), ("score", ["0", "1"]))
    ]
    scorer.encode = lambda request: (fields, rows)
    scorer.score = lambda items: [[0.25, 0.75]] * len(items)
    result = scorer.predict_many([{"id": 1, "input": {"model": "test"}}, {"id": 2, "input": {}}])
    assert result[1]["model"] == "test"
    assert result[1]["usage"] == {"input_tokens": 2, "output_tokens": 0}
    answers = result[1]["answers"]
    assert answers["a"] == {"type": "noul", "noul": 0.75}
    assert answers["b"]["choice"] == "R" and answers["b"]["confidence"] == 0.5
    assert answers["c"]["score"] == 0.75 and answers["c"]["confidence"] == 0.5
    assert answers["c"]["legend"] == {"0": "low", "1": "high"}
    assert result[2]["b"]["top_option"] == "R"
