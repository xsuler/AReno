"""Offline answer-only Sage-Decision training, discovered by AReno's registry."""

from areno.api.algorithms import AlgorithmSpec, register_algorithm

MODEL = "internlm/Sage-Decision-1.5-9B"
REVISION = "0ff9435aca4c1bb4048224085e67606748a417b2"
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "LICENSE",
    "LICENSE-QWEN",
    *(f"model-language-{shard:04d}-save_rank0.safetensors" for shard in range(1, 6)),
]


def sage_loss(targets, logits):
    """Masked categorical CE for hard and distribution-valued JEV labels."""
    import torch

    logp = logits.float().log_softmax(-1)
    safe = logp.masked_fill(torch.isneginf(logits), 0.0)
    return -(targets * safe).sum(-1).mean()


def _trainer():
    from areno.experimental.sage.trainer import SageTrainer

    return SageTrainer


register_algorithm(
    AlgorithmSpec(
        name="sage-jev",
        trainer_cls=_trainer,
        default_loss_fn=sage_loss,
        requires_rollout=False,
        requires_reward=False,
        experimental=True,
    )
)
