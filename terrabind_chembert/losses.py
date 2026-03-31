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
