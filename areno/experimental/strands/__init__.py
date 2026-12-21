"""Offline answer-only Strands v2 training, discovered by AReno's registry."""

from areno.api.algorithms import AlgorithmSpec, register_algorithm

MODEL = "StrandsAgents/strands-decider-31B-gemma4-v2-2611"
REVISION = "d0868586432c3710629600eb243aea6cdd5c3561"


def strands_loss(targets, logits):
    """Masked categorical CE for hard and distribution-valued JEV labels."""
    import torch

    logp = logits.float().log_softmax(-1)
    safe = logp.masked_fill(torch.isneginf(logits), 0.0)
    return -(targets * safe).sum(-1).mean()


def _trainer():
    from areno.experimental.strands.trainer import StrandsTrainer

    return StrandsTrainer


register_algorithm(
    AlgorithmSpec(
        name="strands-jev",
        trainer_cls=_trainer,
        default_loss_fn=strands_loss,
        requires_rollout=False,
        requires_reward=False,
        experimental=True,
    )
)
