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
from areno.experimental.strands import strands_loss
from areno.experimental.strands.cache import blocks, hidden_rows, limit_memory, prepare_features
from areno.experimental.strands.evaluation import decision_report
from areno.experimental.strands.protocol import StrandsProtocol
from areno.experimental.strands.trainer import StrandsBackend, StrandsConfig, calibrate, evaluate
from examples.jev.strands.banking77 import records, split_rows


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


def test_registration_remains_opt_in(tmp_path):
    spec = get_algorithm("strands-jev")
    assert spec.experimental and not spec.requires_rollout and not spec.requires_reward
    assert "strands-jev" not in list_algorithms(include_experimental=False)
    assert spec.default_loss_fn is strands_loss
    with pytest.raises(ValueError):
        StrandsConfig(tmp_path, batch_size=3, mini_bs=4)
    batches = []

    def train(batch, loss, mini_bs):
        assert loss is strands_loss and mini_bs == 2
        batches.append(len(batch))
        return {}

    trainer = build_trainer(
        StrandsConfig(tmp_path, batch_size=3, mini_bs=2),
        instance=SimpleNamespace(train=train),
        dataset=[TrainSequence(tokens=[i]) for i in range(5)],
        reward_fn=None,
        loss_fn=strands_loss,
    )
    assert trainer.fit() == 2
    assert batches == [3, 2]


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
    assert sdk.train([], strands_loss)["index"] == 0
    sdk.close()
    assert events == [1, "closed"]


def test_loss_masks_padding_and_handles_soft_labels():
    logits = torch.tensor([[2.0, 0.5, -torch.inf], [-1.0, 0.0, 3.0]], requires_grad=True)
    target = torch.tensor([[0.8, 0.2, 0.0], [0.0, 0.0, 1.0]])
    loss = strands_loss(target, logits)
    expected = -(target[0, :2] @ logits[0, :2].log_softmax(0) + logits[1].log_softmax(0)[2]) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad, (logits.detach().softmax(-1) - target) / 2)
    assert logits.grad[0, -1] == 0
    t = calibrate(logits.detach(), target)
    assert evaluate(logits, target, t)["nll"] <= evaluate(logits, target, 1.0)["nll"]


def test_text_rendering_boundaries_and_option_order():
    protocol = StrandsProtocol.__new__(StrandsProtocol)
    protocol.codes = ["A", "B", "C"]
    protocol.bos, protocol.open, protocol.close = 2, 105, 106
    protocol.max_length = 1024
    protocol._ids = lambda text: list(text.encode())
    choice = {"type": "choice", "instructions": " Which? ", "criteria": {"red": "hot\n  color", "blue": None}}
    row = protocol.encode(" x ", choice, {"red": 0.9, "blue": 0.1}, rng=random.Random(1))
    end = row.features["state_len"]
    assert bytes(row.tokens[2:end]).decode() == "user\n<state>\nx\n</state>\n"
    assert row.features["names"] == ["blue", "red"]
    assert row.features["target"] == [0.1, 0.9]
    assert "A. blue\nB. red — hot color\n" in bytes(row.tokens[end:]).decode()
    assert row.tokens[-9:] == [106, 10, 105, *b"model\n"]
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


def test_feature_cache_reuses_only_matching_prompts_and_prefixes(tmp_path, monkeypatch):
    from areno.experimental.strands import cache

    loaded = []
    original = cache.load_file

    def observe(path):
        loaded.append(path)
        return original(path)

    monkeypatch.setattr(cache, "load_file", observe)
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model").write_text("weights")
    calls = []

    def encode(batches, progress):
        calls.append(sum(ids.numel() for ids, _, _ in batches))
        return [ids.bfloat16().unsqueeze(-1) for ids, _, _ in batches]

    stream = SimpleNamespace(
        config=SimpleNamespace(hidden_size=1, dtype=torch.bfloat16),
        device="cpu",
        path=tmp_path,
        index=SimpleNamespace(weight_map={"key": "model"}),
        first=2,
        encode=encode,
    )
    rows = [TrainSequence(tokens=[1, 2, 3], features={"state_len": 2}) for _ in range(3)]

    def run():
        prepare_features(stream, rows, tmp_path / "cache", window_tokens=6, batch_tokens=6, report=lambda d: None)

    run()
    assert calls == [6, 3]
    assert not loaded
    assert hidden_rows(rows[:2])[0][:, 0].tolist() == [1, 2, 3]
    assert len(loaded) == 1
    run()
    assert calls == [6, 3]
    rows[-1].features["state_len"] = 1
    run()
    assert calls == [6, 3, 3]
    rows[0].tokens[-1] = 4
    run()
    assert hidden_rows(rows)[0][:, 0].tolist() == [1, 2, 4]
    stream.first = 1
    run()
    assert calls == [6, 3, 3, 6, 6, 3]
    monkeypatch.setattr(cache, "load_file", lambda path: {"hidden": torch.zeros(2, 3, 1)})
    with pytest.raises(ValueError, match="invalid cached"):
        hidden_rows(rows[:1])


def test_uneven_microbatches_equal_a_full_gradient(tmp_path):
    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = torch.nn.Parameter(torch.tensor([[0.2], [-0.2]]))

        def forward(self, hidden, lengths, boundaries, counts):
            return hidden[:, 0] @ self.readout.T

    rows = [
        TrainSequence(tokens=[1, 2], features={"state_len": 1, "hidden": torch.tensor([[x], [x]]), "target": y})
        for x, y in [(0.4, [1, 0]), (-0.9, [0, 1]), (0.8, [0.3, 0.7])]
    ]
    grads = []
    for size in (2, 3):
        ctx = SimpleNamespace(world_size=1, global_step=0)
        backend = StrandsBackend(Classifier(), StrandsConfig(tmp_path, batch_size=3, mini_bs=size), 3, "tiny")
        backend.initialize(ctx)
        result = backend.train(ctx, rows, strands_loss, size)
        assert result["lr"] == 1e-4 and result["samples"] == 3
        grads.append(backend.model.readout.grad)
        backend.close()
    torch.testing.assert_close(*grads, rtol=1e-5, atol=1e-6)


def test_prefix_attention_last_query_gradients_and_reload(tmp_path):
    pytest.importorskip("triton")
    from safetensors.torch import save_file
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextConfig, Gemma4TextModel

    from areno import LoraConfig
    from areno.models.gemma4.strands import DecisionTail, GemmaStream, decoder_step, prefix_mask
    from examples.jev.strands.predict import score

    torch.manual_seed(4)
    cfg = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=8,
        global_head_dim=16,
        max_position_embeddings=64,
        sliding_window=3,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        hidden_size_per_layer_input=0,
        dtype="float32",
        rope_parameters={
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
    )
    hf = Gemma4TextConfig.from_dict(cfg)
    hf._attn_implementation = "sdpa"
    ref = Gemma4TextModel(hf).eval()
    save_file({f"model.language_model.{k}": v for k, v in ref.state_dict().items()}, tmp_path / "model.safetensors")
    head = torch.randn(255, 32)
    save_file({"weight": head}, tmp_path / "readout.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": cfg}))
    decision = {"codes": list(range(255)), "temperature": 1.2, "final_logit_softcapping": 30.0}
    ids = torch.randint(1, 128, (3, 13))
    lengths, boundaries = torch.tensor([9, 12, 13]), torch.tensor([2, 5, 4])
    mask = prefix_mask(lengths, boundaries, 13)
    assert mask[0, 0, 0, 1] and not mask[0, 0, 0, 2]
    assert mask[0, 0, 2, 8] and not mask[0, 0, 2, 9]
    with torch.no_grad():
        reference = ref(ids, attention_mask={k: mask for k in cfg["layer_types"]}, use_cache=False)
        pooled = reference.last_hidden_state[torch.arange(3), lengths - 1]
        expected = 30 * ((pooled @ head.T) / 30).tanh()
    stream = GemmaStream(tmp_path, torch.device("cpu"), 64, 2)
    (hidden,) = stream.encode([(ids, lengths, boundaries)])
    lora = LoraConfig(rank=4)
    model = DecisionTail(stream, decision, lora, 1)
    args = (hidden, lengths, boundaries, torch.full((3,), 255))
    logits = model(*args)
    torch.testing.assert_close(logits, expected, atol=2e-5, rtol=1e-5)
    assert "language_model.layers.2.self_attn.k_proj" in model.adapters.slots
    assert "language_model.layers.2.self_attn.v_proj" not in model.adapters.slots
    assert not any("layers.0" in key for key in model.adapters.slots)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(*args)[:, 0].mean().backward()
        assert model.readout.grad.norm() > 0
        assert model.adapters.slots["language_model.layers.2.self_attn.k_proj"].lora_B.grad.norm() > 0
        optimizer.step()
    # Compare the last-query shortcut to a full last block after the LoRA update.
    layer, positions = model.layers[-1], stream.positions[:, :13]
    full = decoder_step(layer, hidden, mask, positions)
    last = decoder_step(layer, hidden, mask, positions, last=lengths - 1)
    torch.testing.assert_close(last[:, 0], full[torch.arange(3), lengths - 1])
    model.save(tmp_path / "adapter", "tiny")
    other = DecisionTail(stream, decision, lora, 2)
    other.restore(tmp_path / "adapter")
    torch.testing.assert_close(model(*args), other(*args), atol=0, rtol=0)
    rows = [
        TrainSequence(tokens=ids[i, :n].tolist(), features={"names": list(range(255)), "state_len": int(boundaries[i])})
        for i, n in enumerate(lengths)
    ]
    score(stream, rows, decision, tmp_path / "adapter")
    probabilities = torch.tensor([r.features["probabilities"] for r in rows])
    torch.testing.assert_close(probabilities, (model(*args) / 1.2).softmax(-1), rtol=1e-5, atol=1e-6)
    # A single last block has shared K/V and no standalone V adapter.
    short = GemmaStream(tmp_path, torch.device("cpu"), 64, 1)
    last_only = DecisionTail(short, decision, lora, 0)
    assert "v_proj" not in last_only.adapters.config.target_modules
    with pytest.raises(ValueError, match="suffix layers"):
        last_only.restore(tmp_path / "adapter")
    save_file({"weight": torch.zeros(1, 32)}, tmp_path / "adapter" / "readout.safetensors")
    with pytest.raises(ValueError, match="readout"):
        other.restore(tmp_path / "adapter")
