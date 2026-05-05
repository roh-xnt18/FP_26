"""Dice Loss for semantic segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice Loss — differentiable approximation of Dice coefficient.
    Supports multi-class (one-vs-rest) and binary modes.
    """

    def __init__(self, smooth: float = 1e-6, ignore_index: int = 255,
                 per_class: bool = True):
        super().__init__()
        self.smooth       = smooth
        self.ignore_index = ignore_index
        self.per_class    = per_class

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  B × C × H × W  (raw, unnormalized)
            targets: B × H × W      (integer class labels)
        Returns:
            Scalar dice loss.
        """
        num_classes = logits.size(1)
        probs       = F.softmax(logits, dim=1)           # B × C × H × W

        # One-hot encode targets, ignoring ignore_index
        valid_mask  = (targets != self.ignore_index)     # B × H × W
        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        targets_oh = F.one_hot(safe_targets, num_classes)  # B × H × W × C
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()# B × C × H × W

        # Mask ignore pixels
        mask = valid_mask.unsqueeze(1).float()
        probs    = probs    * mask
        targets_oh = targets_oh * mask

        # Per-class Dice
        dims    = (0, 2, 3)   # sum over batch and spatial dims
        inter   = (probs * targets_oh).sum(dim=dims)
        union   = probs.sum(dim=dims) + targets_oh.sum(dim=dims)
        dice_per_class = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice_per_class.mean()
