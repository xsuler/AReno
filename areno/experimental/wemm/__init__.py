"""Offline answer-only WeMM-JEV training, discovered by AReno's registry."""

from areno.api.algorithms import AlgorithmSpec, register_algorithm

MODEL = "isLinXu/WeMM-JEV"
REVISION = "844868eeea7083ff920bcce5c694b6b2530a3a42"
FILES = [
    "config.json",
    "decision_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "readout.safetensors",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    *(f"model-{shard:05d}-of-00011.safetensors" for shard in range(1, 12)),
]


def wemm_loss(targets, logits):
    """Masked categorical CE for hard and distribution-valued JEV labels."""
    import torch

    logp = logits.float().log_softmax(-1)
    safe = logp.masked_fill(torch.isneginf(logits), 0.0)
    return -(targets * safe).sum(-1).mean()


def _trainer():
    from areno.experimental.wemm.trainer import WeMMTrainer

    return WeMMTrainer


register_algorithm(
    AlgorithmSpec(
        name="wemm-jev",
        trainer_cls=_trainer,
        default_loss_fn=wemm_loss,
        requires_rollout=False,
        requires_reward=False,
        experimental=True,
    )
)
