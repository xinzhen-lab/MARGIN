import torch
import torch.nn.functional as F
from torch import Tensor


def dice_loss(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    probs = torch.sigmoid(logits)
    numerator = 2.0 * (probs * target).sum(dim=(1, 2, 3))
    denominator = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (numerator + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def dice_bce_loss(
    logits: Tensor, target: Tensor, dice_weight: float = 1.0, bce_weight: float = 1.0
) -> Tensor:
    return dice_weight * dice_loss(
        logits, target
    ) + bce_weight * F.binary_cross_entropy_with_logits(logits, target)
