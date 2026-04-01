from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def masked_distogram_loss(logits: Tensor, targets: Tensor, pair_mask: Tensor) -> Tensor:
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    flat_mask = pair_mask.reshape(-1)
    if not flat_mask.any():
        return logits.new_zeros(())
    return F.cross_entropy(flat_logits[flat_mask], flat_targets[flat_mask])


def affinity_mse_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return F.mse_loss(prediction, target)


def affinity_huber_loss(prediction: Tensor, target: Tensor, delta: float = 1.0) -> Tensor:
    return F.huber_loss(prediction, target, delta=delta)


def affinity_relative_loss(prediction: Tensor, target: Tensor, delta: float = 1.0) -> Tensor:
    if prediction.numel() < 2:
        return prediction.new_zeros(())
    pred_diff = prediction.unsqueeze(0) - prediction.unsqueeze(1)
    target_diff = target.unsqueeze(0) - target.unsqueeze(1)
    mask = ~torch.eye(prediction.size(0), dtype=torch.bool, device=prediction.device)
    return F.huber_loss(pred_diff[mask], target_diff[mask], delta=delta)


def affinity_huber_relative_loss(
    prediction: Tensor,
    target: Tensor,
    delta: float = 1.0,
    relative_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    huber = affinity_huber_loss(prediction, target, delta=delta)
    relative = affinity_relative_loss(prediction, target, delta=delta)
    total = huber + relative_weight * relative
    return total, {
        "huber": huber.detach(),
        "relative": relative.detach(),
        "total": total.detach(),
    }
