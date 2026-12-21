"""Sage-Decision text inference on the registered dense Qwen3.5 layers.

Use the checkpoint's bidirectional attention on the full-attention layers only.
Every prompt has an independent causal delta scan. Only the answer rows of the language head are read. No KV cache,
vision activations or answer tokens are involved in text classification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load, save
from torch import nn

from areno.adapters import LoraConfig
from areno.adapters.lora import initialize_lora
from areno.adapters.peft import gather_peft_tensors, load_peft_tensors, peft_config
from areno.engine.checkpoints.io import SafetensorsIndex
from areno.engine.layers.rotary import PartialRotaryEmbedding
from areno.engine.parallel.context import get_tp_context
from areno.models.qwen3_5.checkpoint import _load_layer
from areno.models.qwen3_5.model import Qwen35DecoderLayer, Qwen35FullAttention
from areno.models.registry import config_from_hf

_LONG_TILE = 1024
_LONG_THRESHOLD = 4096

TARGETS = ("o_proj", "gate_proj", "up_proj", "down_proj")


def _linear(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, proj.weight)


def _norm(x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.size(-1),), norm.weight, norm.eps).to(x.dtype)


def _full(attn, x, mask, positions, last=None):
    """Noncausal SDPA over real keys. At the last layer only the answer query is needed."""
    qg, k, v = _linear(attn.qkv_proj, x).split(attn.qkv_proj.local_out_features, -1)
    dim = attn.head_dim
    q, gate = qg.view(*x.shape[:2], attn.local_heads, 2, dim).unbind(3)
    q = _norm(q, attn.q_norm)
    k = _norm(k.unflatten(-1, (-1, dim)), attn.k_norm)
    v = v.unflatten(-1, (-1, dim))
    q, k = attn.rope(q, k, positions)
    if last is not None:
        q, gate = q[last], gate[last]
    repeat = q.size(2) // k.size(2)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2).repeat_interleave(repeat, 1),
        v.transpose(1, 2).repeat_interleave(repeat, 1),
        attn_mask=mask,
        is_causal=False,
    )
    return (y.transpose(1, 2) * gate.sigmoid()).flatten(-2)


def _long_attention(attn, x, mask, positions, last, tile):
    """Keep all real keys visible. Slice only queries and avoid a full-length gate tensor."""
    qwidth, kwidth, vwidth = attn.qkv_proj.local_out_features
    weight = attn.qkv_proj.weight
    dim = attn.head_dim
    k, v = F.linear(x, weight[qwidth:]).split((kwidth, vwidth), -1)
    k = _norm(k.unflatten(-1, (-1, dim)), attn.k_norm)
    k, _ = attn.rope(k, k, positions)
    repeat = attn.local_heads // k.size(2)
    keys = k.transpose(1, 2).repeat_interleave(repeat, 1)
    values = v.unflatten(-1, (-1, dim)).transpose(1, 2).repeat_interleave(repeat, 1)

    def attend(inputs, pos):
        qg = F.linear(inputs, weight[:qwidth])
        q, gate = qg.view(*inputs.shape[:2], attn.local_heads, 2, dim).unbind(3)
        q = _norm(q, attn.q_norm)
        q, _ = attn.rope(q, q, pos)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), keys, values, attn_mask=mask, is_causal=False)
        return (y.transpose(1, 2) * gate.sigmoid()).flatten(-2)

    if last is not None:
        return attend(x[last], last[1])
    for start in range(0, x.size(1), tile):
        sl = slice(start, start + tile)
        x[:, sl] = _linear(attn.o_proj, attend(x[:, sl], positions[:, sl]))
    return x


def _delta(attn, x, carry=None):
    """Rows are right-padded, so padded positions can never affect earlier valid scan outputs."""
    qkv, z = _linear(attn.in_proj_qkvz, x).split((2 * attn.key_dim + attn.value_dim, attn.value_dim), -1)
    b, a = _linear(attn.in_proj_ba, x).chunk(2, -1)
    # Four taps of a causal, depthwise convolution. Use the same tensor layout
    # on CPU and on a CUDA worker without the optional compiled extensions.
    taps = attn.conv1d_weight[:, 0]
    if carry is None:
        padded = F.pad(qkv, (0, 0, taps.size(1) - 1, 0))
    else:
        history, states, indices = carry
        padded = torch.cat((history, qkv), dim=1)
        history.copy_(padded[:, -history.size(1) :])
    conv = padded[:, : x.size(1)] * taps[:, 0]
    for i in range(1, taps.size(1)):
        conv = torch.addcmul(conv, padded[:, i : i + x.size(1)], taps[:, i])
    q, k, v = F.silu(conv).split((attn.key_dim, attn.key_dim, attn.value_dim), -1)
    q = q.unflatten(-1, (-1, attn.head_k_dim))
    k = k.unflatten(-1, (-1, attn.head_k_dim))
    v = v.unflatten(-1, (-1, attn.head_v_dim))
    if x.is_cuda:
        from areno.accel.kernels.kda_fla.fused_sigmoid_gating_recurrent import fused_sigmoid_gating_delta_rule_update

        y = fused_sigmoid_gating_delta_rule_update(
            A_log=attn.A_log,
            a=a,
            dt_bias=attn.dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=None if carry is None else states,
            initial_state_indices=None if carry is None else indices,
            use_qk_l2norm_in_kernel=True,
            disable_state_update=carry is None,
            value_tile=8,
        )
    else:
        from areno.accel.native_delta import _differentiable_block

        outputs = []
        for i, row in enumerate(zip(q, k, v, a, b, strict=True)):
            state = (
                states[i]
                if carry is not None
                else x.new_zeros((attn.num_value_heads, attn.head_v_dim, attn.head_k_dim), dtype=torch.float32)
            )
            result, state = _differentiable_block(*row, attn.A_log, attn.dt_bias, state, None)
            outputs.append(result)
            if carry is not None:
                states[i].copy_(state)
        y = torch.stack(outputs)
    y = F.rms_norm(y.float(), (attn.head_v_dim,), eps=attn.eps).to(x.dtype) * attn.norm_weight
    gated = y.flatten(-2) * F.silu(z.float())
    return _linear(attn.out_proj, gated.to(x.dtype))


class SageBackbone:
    """Load each text layer once from the pinned snapshot, skipping the vision tower."""

    def __init__(self, path: Path, device: torch.device, max_length: int):
        self.path, self.device = Path(path), device
        cfg = self.config = config_from_hf(self.path)
        if (
            cfg.model_type not in {"qwen3_5_vl", "qwen3_5"}
            or not cfg.attn_output_gate
            or cfg.layer_types[-1] != "full_attention"
            or get_tp_context().world_size != 1
            or not 0 < max_length <= cfg.max_position_embeddings
        ):
            raise ValueError("expected a dense TP1 Qwen3.5 decision checkpoint with a final gated attention block")
        if device.type == "cuda" and cfg.dtype != torch.bfloat16:
            raise ValueError("Sage requires BF16 model weights")
        cfg.max_position_embeddings = max_length
        self.index = SafetensorsIndex(path, progress=False)
        self.positions = torch.arange(max_length, device=device)[None]
        self.rope = PartialRotaryEmbedding(
            cfg.head_dim, max_length, cfg.rope_theta, cfg.partial_rotary_factor, is_neox_style=True
        ).to(device)
        self.layers = []

    @torch.no_grad()
    def layer(self, i: int) -> Qwen35DecoderLayer:
        cfg = self.config
        with torch.device("meta"):
            layer = Qwen35DecoderLayer(cfg, i)
        layer.layer_idx = i
        layer.requires_grad_(False)
        # Keep norm parameters and log-decay in FP32.
        for name, param in layer.named_parameters():
            if param.ndim > 1 or name.endswith(("dt_bias", "norm_weight")):
                param.data = param.to(cfg.dtype)
        layer.to_empty(device=self.device)
        a = layer.attention
        prefix = f"model.language_model.layers.{i}"
        _load_layer(self.index, layer, prefix, 0, 1)
        norms = {"input_layernorm": layer.input_layernorm, "post_attention_layernorm": layer.post_attention_layernorm}
        if isinstance(a, Qwen35FullAttention):
            a.rope = self.rope
            norms.update({"self_attn.q_norm": a.q_norm, "self_attn.k_norm": a.k_norm})
        # Qwen adds one to the checkpoint's offsets in float, before the BF16 cast.
        for name, norm in norms.items():
            norm.weight.copy_(self.index.get_tensor(f"{prefix}.{name}.weight").float() + 1)
        self.index.drop([key for key in self.index.weight_map if key.startswith(prefix + ".")])
        return layer

    def load(self, progress=None) -> None:
        if self.layers:
            raise RuntimeError("backbone already loaded")
        # CPU-mapped embeddings keep another 1.89 GiB available for longer prompts.
        self.table = self.index.get_tensor("model.language_model.embed_tokens.weight")
        for i in range(self.config.num_hidden_layers):
            self.layers.append(self.layer(i))
            if progress:
                progress(i + 1)
            if self.device.type == "cuda" and (i + 1) % 8 == 0:
                torch.cuda.empty_cache()

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.cpu(), self.table).to(self.device)

    def _long_features(self, hidden, mask, pos, last):
        # Reuse two hidden-state buffers. Only attention needs global keys and values.
        hidden = hidden.clone()
        x = torch.empty_like(hidden)
        tile = _LONG_TILE
        for layer in self.layers:
            a = layer.attention
            for i in range(0, hidden.size(1), tile):
                sl = slice(i, i + tile)
                x[:, sl] = _norm(hidden[:, sl], layer.input_layernorm)
            if isinstance(a, Qwen35FullAttention):
                final = layer.layer_idx == self.config.num_hidden_layers - 1
                y = _long_attention(a, x, mask, pos, last if final else None, tile)
                if final:
                    return torch.cat((hidden[last], y), -1).flatten(0, 1)
            else:
                # The convolution window and FP32 recurrent state span tile boundaries.
                n = x.size(0)
                carry = (
                    x.new_zeros((n, a.conv1d_weight.size(-1) - 1, 2 * a.key_dim + a.value_dim)),
                    x.new_zeros((n, a.num_value_heads, a.head_v_dim, a.head_k_dim), dtype=torch.float32),
                    torch.arange(n, device=x.device),
                )
                for i in range(0, hidden.size(1), tile):
                    sl = slice(i, i + tile)
                    x[:, sl] = _delta(a, x[:, sl].contiguous(), carry)
            hidden.add_(x)
            for i in range(0, hidden.size(1), tile):
                block = hidden[:, i : i + tile]
                gate, up = _linear(layer.mlp.gate_up_proj, _norm(block, layer.post_attention_layernorm)).chunk(2, -1)
                block.add_(_linear(layer.mlp.down_proj, F.silu(gate) * up))
        raise RuntimeError("load the backbone before extracting features")

    @torch.no_grad()
    def features(self, hidden: torch.Tensor, lengths: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Return the residual and attention output immediately preceding each decision marker."""
        pos = self.positions[:, : hidden.size(1)]
        mask = pos[:, None, None, :] < lengths[:, None, None, None]
        last = (torch.arange(len(lengths), device=hidden.device)[:, None], positions.view(len(lengths), -1))
        if hidden.size(1) > _LONG_THRESHOLD:
            return self._long_features(hidden, mask, pos, last)
        for layer in self.layers:
            x = _norm(hidden, layer.input_layernorm)
            a = layer.attention
            if layer.layer_idx == self.config.num_hidden_layers - 1:
                values = _full(a, x, mask, pos, last)
                return torch.cat((hidden[last], values), -1).flatten(0, 1)
            if isinstance(a, Qwen35FullAttention):
                update = _linear(a.o_proj, _full(a, x, mask, pos))
            else:
                update = _delta(a, x)
            hidden = hidden + update
            gate, up = _linear(layer.mlp.gate_up_proj, _norm(hidden, layer.post_attention_layernorm)).chunk(2, -1)
            hidden = hidden + _linear(layer.mlp.down_proj, F.silu(gate) * up)
        raise RuntimeError("load the backbone before extracting features")


class DecisionTail(nn.Module):
    """Native LoRA on the final output and feed-forward projections, plus FP32 code readout."""

    def __init__(self, stream: SageBackbone, decision: dict, lora: LoraConfig, seed: int):
        super().__init__()
        if set(lora.target_modules) != set(TARGETS):
            raise ValueError("Sage suffix requires the attention output and all three MLP projections")
        self.config, self.decision = stream.config, decision
        self.last = self.config.num_hidden_layers - 1
        layer = stream.layers[-1] if stream.layers else stream.layer(self.last)
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([layer])
        self.adapters = initialize_lora(self, lora, seed=seed)
        for slot in self.adapters.slots.values():
            slot.float()
            slot.native_projection = False
        norm = stream.index.get_tensor("model.language_model.norm.weight")
        self.register_buffer("norm", norm.float().to(stream.device) + 1)
        # Select a small ordered submatrix on the host. Neither the complete
        # vocabulary projection nor a full-vocabulary logit tensor occupies VRAM.
        head = stream.index.get_tensor("lm_head.weight")
        ids = torch.tensor(decision["token_ids"], dtype=torch.long, device="cpu")
        weights = head.index_select(0, ids)
        if weights.shape != (len(decision["codes"]), self.config.hidden_size):
            raise ValueError("incompatible Sage readout shape")
        self.readout = nn.Parameter(weights.float().to(stream.device))

    def forward(self, features, counts=None):
        layer = self.language_model.layers[0]
        h, attended = features.split((self.config.hidden_size, layer.attention.num_heads * self.config.head_dim), -1)
        o = layer.attention.o_proj
        up_gate = layer.mlp.gate_up_proj
        down = layer.mlp.down_proj
        with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=h.dtype == torch.bfloat16):
            h = h + _linear(o, attended)
            if o.lora_slot.enabled:
                h = h + o.lora_slot(attended)
            x = _norm(h, layer.post_attention_layernorm)
            parts = list(_linear(up_gate, x).chunk(2, -1))
            for name, slot in up_gate.lora_slots.items():
                if slot.enabled:
                    i = up_gate._lora_component_indices[name]
                    parts[i] = parts[i] + slot(x)
            ff = F.silu(parts[0]) * parts[1]
            h = h + _linear(down, ff)
            if down.lora_slot.enabled:
                h = h + down.lora_slot(ff)
        pooled = F.rms_norm(h.float(), self.norm.shape, self.norm, self.config.rms_norm_eps).to(features.dtype)
        logits = F.linear(pooled.float(), self.readout)
        if counts is not None:
            invalid = torch.arange(logits.size(1), device=logits.device) >= counts[:, None]
            logits = logits.masked_fill(invalid, -torch.inf)
        return logits

    @torch.no_grad()
    def snapshot(self, base: str) -> dict[str, bytes]:
        tensors = gather_peft_tensors(self.adapters)
        if tensors is None or self.adapters.config.qlora or self.adapters.config.lora_fa:
            raise ValueError("expected single-device Sage LoRA")
        metadata = peft_config(self.adapters, base)
        metadata["layers_to_transform"] = [self.last]
        return {
            "adapter_config.json": (json.dumps(metadata, indent=2) + "\n").encode(),
            "adapter_model.safetensors": save(tensors),
            "decision_config.json": (json.dumps(self.decision, indent=2) + "\n").encode(),
            "readout.safetensors": save({"weight": self.readout.detach().cpu()}),
        }

    def save(self, path: Path, base: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name, payload in self.snapshot(base).items():
            (path / name).write_bytes(payload)

    @torch.no_grad()
    def restore(self, path: Path | dict[str, bytes]) -> None:
        def read(name):
            return path[name] if isinstance(path, dict) else (path / name).read_bytes()

        metadata = json.loads(read("adapter_config.json"))
        if (
            metadata.get("layers_to_transform") != [self.last]
            or metadata["r"] != self.adapters.config.rank
            or metadata["lora_alpha"] != self.adapters.config.alpha
            or set(metadata["target_modules"]) != set(TARGETS)
        ):
            raise ValueError("incompatible Sage adapter")
        decision = json.loads(read("decision_config.json"))
        if {**decision, "temperature": self.decision["temperature"]} != self.decision:
            raise ValueError("Sage decision protocol mismatch")
        if not 0 < decision["temperature"] < math.inf:
            raise ValueError("invalid adapter temperature")
        weights = load(read("readout.safetensors"))["weight"]
        tensors = load(read("adapter_model.safetensors"))
        if weights.shape != self.readout.shape or any(
            not torch.isfinite(t).all() for t in [weights, *tensors.values()]
        ):
            raise ValueError("invalid Sage adapter weights")
        load_peft_tensors(self.adapters, tensors)
        self.readout.copy_(weights)
        self.decision = decision
