"""TP1 Gemma 4 text execution for the Strands Decider v2 masked readout.

Reuse the registered Gemma configuration, fused checkpoint layout, RoPE and
LoRA slots. Stream the frozen layers through a block of prompts once. Only
the trainable suffix and one block of hidden states have to fit together.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from areno.adapters import LoraConfig
from areno.adapters.lora import initialize_lora
from areno.adapters.peft import export_peft_adapter, load_peft_adapter
from areno.engine.checkpoints.common import _load_module_layers
from areno.engine.checkpoints.io import SafetensorsIndex
from areno.engine.layers.rotary import Gemma4RotaryEmbedding
from areno.engine.parallel.context import get_tp_context
from areno.models.gemma4.checkpoint import checkpoint_spec
from areno.models.gemma4.model import Gemma4DecoderLayer, _rope_partial_rotary_factor, _rope_theta
from areno.models.registry import config_from_hf


def prefix_mask(lengths: torch.Tensor, boundaries: torch.Tensor, width: int) -> torch.Tensor:
    """State queries see just the state. Question queries see all non-padding keys."""
    pos = torch.arange(width, device=lengths.device)
    limits = torch.where(pos < boundaries[:, None], boundaries[:, None], lengths[:, None])
    return pos[None, None, None, :] < limits[:, None, :, None]


def _norm(x, norm):
    # Gemma applies its scale before rounding the normalized result to BF16.
    return F.rms_norm(x.float(), (x.size(-1),), norm.weight, norm.eps).to(x.dtype)


def _linear(proj, x):
    result = F.linear(x, proj.weight)
    if proj.lora_slot is not None and proj.lora_slot.enabled:
        result = result + proj.lora_slot(x)
    return result


def _merged(proj, x):
    parts = list(F.linear(x, proj.weight).split(proj.local_out_features, dim=-1))
    for name, slot in proj.lora_slots.items():
        if slot.enabled:
            i = proj._lora_component_indices[name]
            parts[i] = parts[i] + slot(x)
    return parts


def decoder_step(layer, x, mask, positions, *, last=None):
    """Apply prefix_bidir to *both* layer types, with no causal or window cutoff."""
    attn = layer.self_attn
    q, k, v = _merged(attn.qkv_proj, _norm(x, layer.input_layernorm))
    dim = attn.head_dim
    q = _norm(q.unflatten(-1, (-1, dim)), attn.q_norm)
    k = _norm(k.unflatten(-1, (-1, dim)), attn.k_norm)
    v = _norm(v.unflatten(-1, (-1, dim)), attn.v_norm)
    q, k = attn.rope(q, k, positions)
    if last is not None:
        # Only the answer query contributes to the last block's loss. Retain
        # every key/value and its gradient, omit the other output/MLP rows.
        rows = torch.arange(x.size(0), device=x.device)
        q = q[rows, last][:, None]
        x = x[rows, last][:, None]
        mask = mask[rows, :, last, :].unsqueeze(2)
    repeat = q.size(2) // k.size(2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2).repeat_interleave(repeat, 1),
        v.transpose(1, 2).repeat_interleave(repeat, 1),
        attn_mask=mask,
        scale=attn.softmax_scale,
    )
    attended = _linear(attn.o_proj, out.transpose(1, 2).flatten(-2))
    x = x + _norm(attended, layer.post_attention_layernorm)
    gate, up = _merged(layer.mlp.gate_up_proj, _norm(x, layer.pre_feedforward_layernorm))
    ff = _linear(layer.mlp.down_proj, F.gelu(gate, approximate="tanh") * up)
    return (x + _norm(ff, layer.post_feedforward_layernorm)) * layer.layer_scalar


class GemmaStream:
    """Load native BF16 weights one decoder layer at a time from safetensors."""

    def __init__(self, path: Path, device: torch.device, max_length: int, train_layers: int):
        self.path, self.device = Path(path), device
        cfg = self.config = config_from_hf(self.path)
        if (
            cfg.model_type != "gemma4"
            or cfg.enable_moe_block
            or cfg.num_kv_shared_layers
            or cfg.hidden_size_per_layer_input
            or cfg.qkv_bias
            or get_tp_context().world_size != 1
        ):
            raise ValueError("Strands streaming needs a dense, bias-free TP1 Gemma 4 without PLE or KV sharing")
        if not 1 <= train_layers <= cfg.num_hidden_layers or not 1 <= max_length <= cfg.max_position_embeddings:
            raise ValueError("invalid train_layers or max_length")
        self.first = cfg.num_hidden_layers - train_layers
        cfg.max_position_embeddings = max_length
        self.index = SafetensorsIndex(path, progress=False)
        self.spec = replace(checkpoint_spec(cfg.checkpoint_prefix).layer, prefetch_layer=True)
        self.positions = torch.arange(max_length, device=device)[None]
        self.rope = {}

    @torch.no_grad()
    def layer(self, i: int) -> Gemma4DecoderLayer:
        cfg = self.config
        # Avoid initializing or allocating a full Gemma model, vision tower or LM head.
        with torch.device("meta"):
            layer = Gemma4DecoderLayer(cfg, i)
        for proj in (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj):
            proj.to(dtype=cfg.dtype)
        layer.layer_scalar = layer.layer_scalar.to(dtype=cfg.dtype)
        layer.to_empty(device=self.device)
        kind = layer.self_attn.layer_type
        if kind not in self.rope:
            self.rope[kind] = Gemma4RotaryEmbedding(
                layer.self_attn.head_dim,
                cfg.max_position_embeddings,
                _rope_theta(cfg, kind),
                _rope_partial_rotary_factor(cfg, kind),
            ).to(self.device)
        layer.self_attn.rope = self.rope[kind]
        prefix = self.spec.prefix.format(layer=i)
        expected = {f"{prefix}.{key}" for key in layer.state_dict()}
        expected.remove(f"{prefix}.self_attn.qkv_proj.weight")
        expected.remove(f"{prefix}.mlp.gate_up_proj.weight")
        expected.update(f"{prefix}.mlp.{name}_proj.weight" for name in ("gate", "up"))
        expected.update(f"{prefix}.self_attn.{name}_proj.weight" for name in ("q", "k"))
        if kind != "full_attention" or not cfg.attention_k_eq_v:
            expected.add(f"{prefix}.self_attn.v_proj.weight")
        diff = expected.symmetric_difference(self.index.keys_for_prefix(prefix + "."))
        if diff:
            raise ValueError(f"unexpected or missing Gemma weights at layer {i}: {sorted(diff)}")
        _load_module_layers([layer], self.index, self.spec, 0, 1, layer_offset=i)
        return layer.requires_grad_(False)

    @torch.no_grad()
    def encode(self, batches, progress=None) -> list[torch.Tensor]:
        """Batches are right-padded (tokens, lengths, state lengths) on the device."""
        table = self.index.get_tensor(f"{self.config.checkpoint_prefix}.embed_tokens.weight")
        # For small requests copy only the selected rows. The entire embedding
        # table alone would occupy most of a 4 GB inference device.
        if sum(ids.numel() for ids, _, _ in batches) > 8192:
            table = table.to(self.device)
        states = [
            F.embedding(ids.to(table.device), table).to(self.device).mul_(math.sqrt(self.config.hidden_size))
            for ids, _, _ in batches
        ]
        del table
        masks = [prefix_mask(lens, bounds, ids.size(1)) for ids, lens, bounds in batches]
        for i in range(self.first):
            layer = self.layer(i)
            for j, x in enumerate(states):
                states[j] = decoder_step(layer, x, masks[j], self.positions[:, : x.size(1)])
            del layer
            if progress is not None:
                progress(i + 1)
        return states


class DecisionTail(nn.Module):
    """Train native suffix LoRA slots and the separate 255-code readout."""

    def __init__(self, stream: GemmaStream, decision: dict, lora: LoraConfig, seed: int):
        super().__init__()
        self.config = stream.config
        self.decision = decision
        self.layers = nn.ModuleList(stream.layer(i) for i in range(stream.first, self.config.num_hidden_layers))
        # With just the final full-attention layer there is no standalone V.
        if self.config.attention_k_eq_v and all(x.self_attn.layer_type == "full_attention" for x in self.layers):
            lora = replace(lora, target_modules=tuple(name for name in lora.target_modules if name != "v_proj"))
        self.adapters = initialize_lora(self, lora, seed=seed)
        for slot in self.adapters.slots.values():
            slot.float()
            slot.native_projection = False
        norm = stream.index.get_tensor(f"{self.config.checkpoint_prefix}.norm.weight")
        self.register_buffer("norm", norm.float().to(stream.device))
        self.register_buffer("positions", stream.positions, persistent=False)
        weights = load_file(stream.path / "readout.safetensors")["weight"]
        if weights.shape != (len(decision["codes"]), self.config.hidden_size):
            raise ValueError("incompatible Strands readout shape")
        self.readout = nn.Parameter(weights.float().to(stream.device))

    def forward(self, hidden, lengths, boundaries, counts):
        with torch.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=hidden.dtype == torch.bfloat16):
            return self._logits(hidden, lengths, boundaries, counts)

    def _logits(self, hidden, lengths, boundaries, counts):
        width = hidden.size(1)
        mask = prefix_mask(lengths, boundaries, width)
        for i, layer in enumerate(self.layers):
            last = lengths - 1 if i == len(self.layers) - 1 else None
            hidden = decoder_step(layer, hidden, mask, self.positions[:, :width], last=last)
        pooled = F.rms_norm(hidden[:, 0].float(), self.norm.shape, self.norm, self.config.rms_norm_eps)
        logits = F.linear(pooled.to(hidden.dtype), self.readout.to(hidden.dtype)).float()
        cap = self.decision["final_logit_softcapping"]
        logits = cap * (logits / cap).tanh()
        invalid = torch.arange(logits.size(1), device=logits.device) >= counts[:, None]
        return logits.masked_fill(invalid, -torch.inf)

    def save(self, path: Path, base: str) -> None:
        export_peft_adapter(self.adapters, path, base_model_name_or_path=base)
        cfg = path / "adapter_config.json"
        data = json.loads(cfg.read_text(encoding="utf-8"))
        data["layers_to_transform"] = [layer.layer_idx for layer in self.layers]
        cfg.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        save_file({"weight": self.readout.detach().cpu()}, path / "readout.safetensors")
        (path / "decision_config.json").write_text(json.dumps(self.decision, indent=2) + "\n", encoding="utf-8")

    @torch.no_grad()
    def restore(self, path: Path) -> None:
        lora = LoraConfig(adapter_path=str(path))
        metadata = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        if metadata.get("layers_to_transform") != [layer.layer_idx for layer in self.layers]:
            raise ValueError("adapter does not match the selected suffix layers")
        if lora.scale != self.adapters.config.scale or lora.rank != self.adapters.config.rank:
            raise ValueError("incompatible adapter scale or rank")
        decision = json.loads((path / "decision_config.json").read_text(encoding="utf-8"))
        if {**decision, "temperature": self.decision["temperature"]} != self.decision:
            raise ValueError("Strands decision protocol mismatch")
        if not 0 < decision["temperature"] < math.inf:
            raise ValueError("invalid adapter temperature")
        weights = load_file(path / "readout.safetensors")["weight"]
        if weights.shape != self.readout.shape or not torch.isfinite(weights).all():
            raise ValueError("invalid adapter readout")
        load_peft_adapter(self.adapters, path)
        self.readout.copy_(weights)
        self.decision = decision
