"""Focal Loss for class-imbalanced semantic segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    Down-weights easy examples, focuses training on hard ones.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25,
                 ignore_index: int = 255,
                 class_weights: Optional[torch.Tensor] = None,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma        = gamma
        self.alpha        = alpha
        self.ignore_index = ignore_index
        self.reduction    = reduction
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  B × C × H × W
            targets: B × H × W   (integer labels)
        Returns:
            Scalar focal loss.
        """
        # Standard CE with ignore
        ce_loss = F.cross_entropy(
            logits, targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
            reduction="none",
        )                                    # B × H × W

        # p_t = exp(-ce_loss)
        pt      = torch.exp(-ce_loss)
        focal   = self.alpha * (1.0 - pt) ** self.gamma * ce_loss

        # Mask ignored positions before reducing
        valid = (targets != self.ignore_index)
        focal = focal[valid]

        if self.reduction == "mean":
            return focal.mean() if focal.numel() > 0 else focal.sum()
        elif self.reduction == "sum":
            return focal.sum()
        return focal
