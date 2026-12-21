"""No downloads, device workers or CUDA kernels required."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest
import torch

from areno.api import CUDA, get_algorithm, list_algorithms
from areno.api.models import TrainSequence
from areno.api.trainer_factory import build_trainer
from areno.experimental.sage import sage_loss
from areno.experimental.sage.cache import blocks, choose_budget, limit_memory
from areno.experimental.sage.evaluation import decision_report
from areno.experimental.sage.protocol import SageProtocol
from areno.experimental.sage.trainer import SageConfig, calibrate, evaluate
from examples.jev.sage.banking77 import records, split_rows


def test_paired_decision_report_uses_option_names():
    rows = [
        TrainSequence(tokens=[0], features={"names": names, "state": "private"})
        for names in (["a", "b"], ["b", "a"], ["a", "b"], ["b", "a"])
    ]
    labels = torch.tensor([[1.0, 0.0]] * 4)
    before = (torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]), labels)
    after = (torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), labels)
    report = decision_report(rows, before, after, 1.5, 1.0)
    assert report["base"]["accuracy"] == 0.5
    assert report["adapted"]["accuracy"] == 0.75
    assert report["base"]["macro_f1"] == 0.5
    assert report["adapted"]["macro_f1"] == pytest.approx((4 / 5 + 2 / 3) / 2)
    assert report["improved"] == 2 and report["regressed"] == 1
    assert report["confusions"] == [{"actual": "b", "predicted": "a", "count": 1}]
    assert report["mistakes"] == [{"index": 4, "actual": "b", "base": "b", "adapted": "a"}]
    assert "private" not in json.dumps(report)
    with pytest.raises(ValueError, match="targets"):
        decision_report(rows, before, (after[0], 1 - labels), 1.5, 1.0)


def test_sage_confidence_bands_and_ordinal_error():
    rows = [
        TrainSequence(tokens=[0], features={"kind": kind, "names": [str(i) for i in range(n)]})
        for kind, n in (("choice", 2), ("noul", 2), ("score", 3))
    ]
    logits = torch.tensor([[0.9, 0.1, 0.0], [0, 1, 0], [0.25, 0.5, 0.25]]).log()
    targets = torch.tensor([[1.0, 0, 0], [0.0, 1, 0], [1.0, 0, 0]])
    result = decision_report(rows, (logits, targets), (logits, targets), 1.0, 1.0)["adapted"]
    assert result["score_mae"] == pytest.approx(1.0)
    assert result["mean_confidence"] == pytest.approx((0.8 + 1 + 1 - 0.5**0.5) / 3)
    assert result["ece"] == pytest.approx((0.2 + 1 - 0.5**0.5) / 3)
    assert result["total_variation"] == pytest.approx((0.1 + 0.75) / 3)
    assert result["by_confidence"]["low"]["accuracy"] == 0
    assert result["by_confidence"]["mid"]["samples"] == 1
    assert result["by_confidence"]["high"]["accuracy"] == 1
    assert result["by_kind"]["score"]["samples"] == 1
    assert result["by_kind"]["noul"]["accuracy"] == 1


def test_registration_remains_opt_in(tmp_path):
    spec = get_algorithm("sage-jev")
    assert spec.experimental and not spec.requires_rollout and not spec.requires_reward
    assert "sage-jev" not in list_algorithms(include_experimental=False)
    assert spec.default_loss_fn is sage_loss
    with pytest.raises(ValueError):
        SageConfig(tmp_path, batch_size=3, mini_bs=4)
    batches = []

    def train(batch, loss, mini_bs):
        assert loss is sage_loss and mini_bs == 2
        batches.append(len(batch))
        return {}

    trainer = build_trainer(
        SageConfig(tmp_path, batch_size=3, mini_bs=2),
        instance=SimpleNamespace(train=train),
        dataset=[TrainSequence(tokens=[i]) for i in range(5)],
        reward_fn=None,
        loss_fn=sage_loss,
    )
    events = []
    assert trainer.fit(on_step=events.append) == 2
    assert [event["step"] for event in events] == [1, 2]
    assert batches == [3, 2]


def test_resume_skips_shuffled_batches_before_feature_extraction(tmp_path):
    seen = []
    events = []
    trainer = build_trainer(
        SageConfig(tmp_path, batch_size=2, mini_bs=2, epochs=2),
        instance=SimpleNamespace(train=lambda *a, **kw: {}),
        dataset=[TrainSequence(tokens=[i]) for i in range(5)],
        reward_fn=None,
        loss_fn=sage_loss,
    )

    def capture(rows):
        seen.append([row.tokens[0] for row in rows])
        return True

    assert trainer.fit(prepare_batch=capture) == 6
    expected = seen[4:]
    seen.clear()
    assert trainer.fit(prepare_batch=capture, start_step=4, on_step=events.append) == 6
    assert seen == expected and [e["step"] for e in events] == [5, 6]


def test_hosted_run_snapshots_skip_duplicate_last_step_and_disk(tmp_path, monkeypatch):
    from areno.experimental.sage import __main__ as runner

    rows = [TrainSequence(tokens=[1], features={"names": ["a", "b"]}) for _ in range(4)]
    data = {"train": rows, "dev": rows[:1], "test": rows[:2]}
    protocol = SimpleNamespace(config={"temperature": 1.0}, tokenizer=None)
    monkeypatch.setattr(runner, "SageProtocol", lambda *args: protocol)
    monkeypatch.setattr(runner, "read_data", lambda *args: data)
    monkeypatch.setattr(
        runner, "SageBackbone", lambda *args: SimpleNamespace(config=SimpleNamespace(num_hidden_layers=32))
    )
    monkeypatch.setattr(runner, "load_backbone", lambda *args: 0.0)
    features = SimpleNamespace(
        seconds=0.0, tokens=4, ensure=lambda batch, stop: not (stop and stop()), close=lambda: None
    )
    monkeypatch.setattr(runner, "FeatureStream", lambda *args, **kwargs: features)
    monkeypatch.setattr(runner, "limit_memory", lambda *args: 1)
    monkeypatch.setattr(runner.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(runner.torch, "manual_seed", lambda seed: None)
    for key in (
        "is_available",
        "is_bf16_supported",
        "get_device_name",
        "reset_peak_memory_stats",
        "synchronize",
        "empty_cache",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, key, lambda *args: 1)

    class Tail:
        def __init__(self, stream, decision, lora, seed):
            self.decision = decision

        def parameters(self):
            return ()

        def snapshot(self, base):
            return {"test": b"bytes"}

        def restore(self, payload):
            assert payload == {"test": b"bytes"}

    def predict(model, batch, size):
        return (torch.tensor([[1.0, 0.0]]).repeat(len(batch), 1),) * 2

    trainer = SimpleNamespace(
        init=lambda: None,
        train=lambda *args, **kwargs: {"step_train_time_s": 0.25},
        record_validation_stats=lambda *args, **kwargs: None,
        close=lambda: None,
        save_checkpoint=lambda path: pytest.fail("unexpected disk write"),
    )
    monkeypatch.setattr(runner, "Trainer", lambda **kwargs: trainer)
    monkeypatch.setattr(runner, "DecisionTail", Tail)
    monkeypatch.setattr(runner, "predictions", predict)
    versions = []
    args = ["--ckpt", "test", "--dataset", "test", "--output", str(tmp_path), "--batch-size", "1", "--mini-bs", "1"]
    summary, report, final = runner.run(
        args, on_checkpoint=lambda step, parts: versions.append((step, parts)), save_interval=2
    )
    assert versions == [(2, {"test": b"bytes"})] and final == {"test": b"bytes"}
    assert summary["steps"] == 4 and summary["reload_equal"] and summary["mean_step_seconds"] == 0.25
    assert report["adapted"]["samples"] == 2
    with pytest.raises(ValueError, match="requires a checkpoint"):
        runner.run(args, start_step=2)
    resumed = []
    summary, _, _ = runner.run(
        args,
        initial_checkpoint=final,
        start_step=2,
        on_event=lambda event: resumed.append(event["step"]) if "step" in event else None,
        on_checkpoint=lambda *_: None,
    )
    assert resumed == [3, 4] and summary["mean_step_seconds"] == 0.25
    completed = []
    for requested in (0, 3, 4):
        completed.clear()
        summary, report, final = runner.run(
            args,
            on_event=lambda event: completed.append(event["step"]) if "step" in event else None,
            should_stop=lambda: len(completed) >= requested,
            on_checkpoint=lambda *args: pytest.fail("interval disabled"),
        )
        assert summary["steps"] == requested and summary["stopped"] and report is None
        assert final == ({"test": b"bytes"} if requested else None)
    assert not (tmp_path / "final").exists() and not list(tmp_path.rglob("*.safetensors"))


def test_explicit_sdk_backend(monkeypatch):
    from areno import Trainer
    from areno.api.backend.base import BackendRuntimeComponents

    monkeypatch.setattr("areno.api.trainer.load_tokenizer", lambda path: None)
    monkeypatch.setattr("areno.api.trainer.load_processor", lambda path: None)
    monkeypatch.setenv("ARENO_USAGE_STATS", "0")
    events = []
    backend = SimpleNamespace(
        initialize=lambda ctx: events.append(ctx.world_size),
        runtime_components=BackendRuntimeComponents,
        train=lambda ctx, *args: {"index": ctx.global_step},
        close=lambda: events.append("closed"),
    )
    sdk = Trainer(1, "unused", backend_type=CUDA, backend_factory=lambda: backend)
    sdk.init()
    assert sdk.train([], sage_loss)["index"] == 0
    sdk.close()
    assert events == [1, "closed"]
    monkeypatch.setattr("areno.api.trainer.load_tokenizer", lambda path: pytest.fail("duplicate tokenizer"))
    monkeypatch.setattr("areno.api.trainer.load_processor", lambda path: pytest.fail("unexpected processor"))
    inputs = BackendRuntimeComponents(tokenizer=object())
    sdk = Trainer(1, "unused", backend_type=CUDA, backend_factory=lambda: backend, input_components=inputs)
    sdk.init()
    assert sdk.get_tokenizer() is inputs.tokenizer and sdk.get_processor() is None
    sdk.close()


def test_loss_masks_padding_and_handles_soft_labels():
    logits = torch.tensor([[2.0, 0.5, -torch.inf], [-1.0, 0.0, 3.0]], requires_grad=True)
    target = torch.tensor([[0.8, 0.2, 0.0], [0.0, 0.0, 1.0]])
    loss = sage_loss(target, logits)
    expected = -(target[0, :2] @ logits[0, :2].log_softmax(0) + logits[1].log_softmax(0)[2]) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad, (logits.detach().softmax(-1) - target) / 2)
    assert logits.grad[0, -1] == 0
    t = calibrate(logits.detach(), target)
    assert evaluate(logits, target, t)["nll"] <= evaluate(logits, target, 1.0)["nll"]


def test_text_rendering_boundaries_and_option_order():
    protocol = SageProtocol.__new__(SageProtocol)
    protocol.codes = ["A", "B", "C"]
    protocol.max_length = 1024
    from areno.experimental.sage.protocol import MARKER_ID

    def encode(text):
        return [MARKER_ID if c == "\0" else ord(c) for c in text.replace("<decision>", "\0")]

    protocol._ids = encode
    choice = {"type": "choice", "instructions": " Which? ", "criteria": {"red": "hot\n  color", "blue": None}}
    row = protocol.encode(" x ", choice, {"red": 0.9, "blue": 0.1}, rng=random.Random(1))
    prompt = "".join(chr(i) if i != MARKER_ID else "<decision>" for i in row.tokens)
    assert '## State\n" x "\n## Decision schema\nanswer:  Which? ' in prompt
    assert row.features["names"] == ["blue", "red"]
    assert row.features["target"] == [0.1, 0.9]
    assert "    A = blue: None\n    B = red: hot\n  color<|im_end|>\n" in prompt
    assert prompt.endswith('assistant\n<think>\n\n</think>\n\n{\n    "answer": "<decision>"\n}<|im_end|>\n')
    assert row.tokens[row.features["position"] + 1] == MARKER_ID
    multi = {"state": "x", "questions": {"c": choice, "ok": {"type": "noul"}}}
    first, second = protocol.render(multi, {"c": "blue", "ok": True})
    assert first.tokens == second.tokens and first.features["position"] < second.features["position"]
    assert second.features["field"] == 1
    assert first.tokens == protocol.render(multi, {"ok": False})[0].tokens
    with pytest.raises(ValueError, match="reserved"):
        protocol.encode("<decision>", choice)
    with pytest.raises(ValueError, match="reserved"):
        protocol.encode("<|im_start|>", choice)
    with pytest.raises(ValueError, match="distinct"):
        protocol.encode("", {"type": "score", "criteria": ["x", "x"]})
    assert protocol.encode("", {"type": "noul"}, True).features["target"] == [0, 1]
    score = {"type": "score", "criteria": ["low", "mid", "high"]}
    assert protocol.encode({"a": 2}, score, 1).features["target"] == [0, 1, 0]
    for question in (score, choice, {"type": "noul", "instructions": "Is this urgent?"}):
        inferred = {k: v for k, v in question.items() if k != "type"}
        assert protocol.encode("state", inferred).tokens == protocol.encode("state", question).tokens
    for bad in ("unknown", {"red": 1}, {"red": 2.0, "blue": -1}, {"red": float("nan"), "blue": 1}):
        with pytest.raises(ValueError):
            protocol.encode("", choice, bad)
    with pytest.raises(ValueError, match="only accepts text"):
        protocol.rows({"request": {"images": ["x"]}})
    protocol.max_length = 1
    with pytest.raises(ValueError, match="truncate"):
        protocol.encode("too long", choice, "blue")


def test_banking77_no_overlap_and_no_gold_dependent_candidates():
    from areno.api.jev.schema import record_to_questions

    train = [{"text": f"{name} {i}", "label_text": name} for name in ("aa", "bb") for i in range(4)]
    test = [{"text": " AA   0 ", "label_text": "aa"}, {"text": "held out", "label_text": "bb"}]
    data = split_rows(train, test, seed=1, transfers=False)
    assert len(data["train"]) == 5 and len(data["dev"]) == 2 and len(data["test"]) == 2
    assert "aa 0" not in [r["text"] for s in ("train", "dev") for r in data[s]]
    for row in records(data):
        assert list(row["request"]["questions"]["intent"]["criteria"]) == ["aa", "bb"]
        (parsed,) = record_to_questions(row)
        assert sorted(parsed["target"]) == [0, 1]


def test_blocks_respect_padding_and_reject_overflow():
    rows = [TrainSequence(tokens=[0] * n) for n in [2, 3, 4, 5]]
    assert [len(group) for group in blocks(rows, 9)] == [2, 1, 1]
    with pytest.raises(ValueError):
        list(blocks(rows, 4))


def test_memory_reserve_respects_existing_limit_and_free_space(monkeypatch):
    gib = 2**30
    device = torch.device("cuda", 0)
    limits = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (21 * gib, 24 * gib))
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda d: 1.0)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d: limits.append(f))
    assert limit_memory(device, 6) == 14 * gib
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda d: 0.5)
    assert limit_memory(device, 6) == 12 * gib
    for reserve in (-1, 20, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            limit_memory(device, reserve)
    assert limits == [14 / 24, 0.5]


def test_budget_probe_recovers_from_oom():
    rows = [TrainSequence(tokens=[0] * 256) for _ in range(16)]

    def probe(stream, prompts):
        if len(prompts) > 2:
            raise torch.cuda.OutOfMemoryError

    assert choose_budget(None, rows, 4096, encode=probe) == 512


def test_feature_cache_scores_shared_prompts_once_and_preserves_partial_labels(monkeypatch):
    from areno.experimental.sage import cache

    def field(tokens, positions, index):
        return TrainSequence(tokens=tokens, features={"positions": positions, "field": index})

    rows = [
        field([2, 4, 6, 8], [1, 3], 0),
        field([2, 4, 6, 8], [1, 3], 1),
        field([5, 7, 9], [0, 2], 1),
        field([3, 6], [1], 0),
    ]
    calls = []

    def features(ids, lengths, positions):
        calls.append(lengths.tolist())
        return ids.gather(1, positions).reshape(-1, 1)

    stream = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(num_hidden_layers=1),
        load=lambda progress: progress(1),
        embed=lambda x: x,
        features=features,
        layers=[],
        table=None,
    )
    monkeypatch.setattr(cache, "choose_budget", lambda stream, rows, maximum: maximum)
    events = []
    cache.prepare_features(stream, rows, batch_tokens=12, report=events.append)
    assert calls == [[2, 3, 4]]
    assert [r.features["hidden"].item() for r in rows] == [4, 8, 9, 6]
    assert events[-1]["done"] == len(rows)


def test_feature_stream_reuses_markers_and_checks_stop_between_forwards(monkeypatch):
    from areno.experimental.sage import cache

    rows = [
        TrainSequence(tokens=[n] * 5, features={"field": field, "positions": [1, 3]})
        for n, field in ((1, 0), (2, 0), (1, 1), (3, 0))
    ]
    calls = []

    def encode(stream, batch):
        calls.append(batch[0].tokens[0])
        return torch.tensor([[[calls[-1]], [calls[-1] + 5]]])

    monkeypatch.setattr(cache, "_encode", encode)
    cache_stream = cache.FeatureStream(None, rows, batch_tokens=5, report=lambda event: None)
    assert cache_stream.ensure([rows[2]]) and calls == [1]
    assert rows[0].features["hidden"].item() == 1 and rows[2].features["hidden"].item() == 6
    assert not cache_stream.ensure(rows, lambda: len(calls) == 2)
    assert "hidden" not in rows[-1].features
    assert cache_stream.ensure(rows) and calls == [1, 2, 3]
    assert not cache_stream.groups and not cache_stream.prompts


def test_long_prompt_does_not_inflate_short_batches(monkeypatch):
    from areno.experimental.sage import cache

    calls = []
    prompts = [TrainSequence(tokens=[1] * n, features={"positions": [1], "field": 0}) for n in (100, 110, 8193, 32768)]
    stream = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=1), layers=[], table=None, load=lambda progress: progress(1)
    )

    def encode(stream, rows):
        calls.append([len(r.tokens) for r in rows])
        return torch.zeros((len(rows), 1, 4))

    monkeypatch.setattr(cache, "_encode", encode)
    monkeypatch.setattr(cache, "choose_budget", lambda stream, rows, maximum: maximum)
    cache.prepare_features(stream, prompts, batch_tokens=32768, report=lambda event: None)
    assert calls == [[100, 110], [8193], [32768]]


def test_native_sage_matches_noncausal_reference_and_restores_gradients(tmp_path, monkeypatch):
    pytest.importorskip("triton")
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    from areno import LoraConfig
    from areno.models.qwen3_5.sage import TARGETS, DecisionTail, SageBackbone

    torch.manual_seed(86)
    cfg = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        layer_types=["full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_position_embeddings=64,
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
        dtype="float32",
        tie_word_embeddings=False,
    )
    ref = Qwen3_5TextModel(Qwen3_5TextConfig(**cfg, attn_implementation="sdpa")).eval()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": cfg}))
    state = {"model.language_model." + k: v.contiguous() for k, v in ref.state_dict().items()}
    state["lm_head.weight"] = torch.randn(64, 32)
    readout = state["lm_head.weight"][[9, 2, 23]]
    save_file(state, tmp_path / "model.safetensors")
    stream = SageBackbone(tmp_path, torch.device("cpu"), 64)
    stream.load()
    lora = LoraConfig(rank=4, alpha=8, target_modules=TARGETS)
    decision = {"codes": ["A", "B", "C"], "token_ids": [9, 2, 23], "temperature": 1.0}
    tail = DecisionTail(stream, decision.copy(), lora, 1)
    ids = torch.tensor([[3, 4, 5, 6, 7], [7, 9, 10, 0, 0]])
    lens = torch.tensor([5, 3])
    markers = torch.tensor([3, 1])
    rows = stream.features(stream.embed(ids), lens, markers)
    pairs = stream.features(stream.embed(ids), lens, torch.stack([markers, markers - 1], dim=1))
    torch.testing.assert_close(pairs[::2], rows)
    # Force the bounded-memory path across multiple tiles and the final short tail.
    from areno.models.qwen3_5 import sage

    with monkeypatch.context() as patch:
        patch.setattr(sage, "_LONG_THRESHOLD", 3)
        patch.setattr(sage, "_LONG_TILE", 2)
        embedded = stream.embed(ids)
        torch.testing.assert_close(stream.features(embedded, lens, markers), rows, atol=3e-5, rtol=1e-4)
        tiled_pairs = stream.features(embedded, lens, torch.stack([markers, markers - 1], dim=1))
        torch.testing.assert_close(tiled_pairs, pairs, atol=3e-5, rtol=1e-4)
        torch.testing.assert_close(embedded, stream.embed(ids))
    with torch.no_grad():
        expected = []
        for row, length in zip(ids, lens, strict=True):
            x = ref.embed_tokens(row[:length][None])
            positions = torch.arange(length).unsqueeze(0)
            rope = ref.rotary_emb(x, positions[None].expand(3, 1, -1))
            for i, layer in enumerate(ref.layers):
                keys = torch.ones((1, 1, 1, length), dtype=torch.bool) if i != 1 else None
                x = layer(x, position_embeddings=rope, attention_mask=keys, position_ids=positions, use_cache=False)
            expected.append(ref.norm(x)[0, -2] @ readout.T)
    output = tail(rows)
    torch.testing.assert_close(output, torch.stack(expected), rtol=1e-4, atol=3e-5)
    assert tail(rows, lens - 1)[1, 2].isneginf()
    ids[1, 3:] = torch.tensor([51, 50])
    torch.testing.assert_close(stream.features(stream.embed(ids), lens, markers), rows)
    loss = sage_loss(torch.tensor([[1.0, 0, 0], [0.0, 1, 0]]), output)
    loss.backward()
    assert tail.readout.grad.abs().sum() > 0
    assert all(p.lora_B.grad.abs().sum() > 0 for p in tail.adapters.slots.values())
    assert not any(p.requires_grad for p in stream.layers[0].parameters())
    torch.optim.AdamW(tail.parameters(), lr=0.001).step()
    updated = tail(rows).detach()
    assert not torch.equal(output, updated)
    parts = tail.snapshot("tiny")
    assert json.loads(parts["adapter_config.json"])["layers_to_transform"] == [2]
    stream.layers.clear()
    restored = DecisionTail(stream, decision.copy(), lora, 2)
    restored.restore(parts)
    torch.testing.assert_close(restored(rows), updated, rtol=0, atol=0)
    assert not (tmp_path / "adapter_model.safetensors").exists()
    with pytest.raises(ValueError, match="protocol"):
        restored.restore({**parts, "decision_config.json": b'{"temperature":1.0}'})
