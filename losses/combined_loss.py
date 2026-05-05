"""
Combined loss: weighted sum of CrossEntropy + Dice + Focal + IoU.
Auto-computes class weights from dataset if not provided.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from omegaconf import DictConfig

from .dice_loss  import DiceLoss
from .focal_loss import FocalLoss
from .iou_loss   import IoULoss


class CombinedSegmentationLoss(nn.Module):
    """
    L = w_ce * CE + w_dice * Dice + w_focal * Focal + w_iou * IoU

    Default weights: 0.3, 0.3, 0.2, 0.2
    """

    def __init__(
        self,
        num_classes:   int   = 6,
        ignore_index:  int   = 255,
        ce_weight:     float = 0.3,
        dice_weight:   float = 0.3,
        focal_weight:  float = 0.2,
        iou_weight:    float = 0.2,
        focal_gamma:   float = 2.0,
        focal_alpha:   float = 0.25,
        smooth:        float = 1e-6,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ce_weight    = ce_weight
        self.dice_weight  = dice_weight
        self.focal_weight = focal_weight
        self.iou_weight   = iou_weight
        self.ignore_index = ignore_index

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

        self.ce_loss    = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index,
        )
        self.dice_loss  = DiceLoss(smooth=smooth, ignore_index=ignore_index)
        self.focal_loss = FocalLoss(
            gamma=focal_gamma,
            alpha=focal_alpha,
            ignore_index=ignore_index,
            class_weights=class_weights,
        )
        self.iou_loss   = IoULoss(smooth=smooth, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> dict:
        """
        Args:
            logits:  B × C × H × W
            targets: B × H × W
        Returns:
            dict with keys: total, ce, dice, focal, iou
        """
        ce    = self.ce_loss(logits, targets)
        dice  = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        iou   = self.iou_loss(logits, targets)

        total = (
            self.ce_weight    * ce
            + self.dice_weight  * dice
            + self.focal_weight * focal
            + self.iou_weight   * iou
        )
        return {
            "total": total,
            "ce":    ce.detach(),
            "dice":  dice.detach(),
            "focal": focal.detach(),
            "iou":   iou.detach(),
        }

    def update_class_weights(self, weights: torch.Tensor) -> None:
        """Hot-swap class weights (e.g. after class-weight computation)."""
        self.class_weights = weights
        self.ce_loss.weight = weights
        self.focal_loss.class_weights = weights


def build_loss(cfg: DictConfig,
               class_weights: Optional[torch.Tensor] = None) -> "CombinedSegmentationLoss":
    """Factory: build CombinedSegmentationLoss from OmegaConf config."""
    loss_cfg = cfg.loss
    return CombinedSegmentationLoss(
        num_classes=cfg.data.num_classes,
        ignore_index=cfg.data.get("ignore_index", 255),
        ce_weight=loss_cfg.get("ce_weight", 0.3),
        dice_weight=loss_cfg.get("dice_weight", 0.3),
        focal_weight=loss_cfg.get("focal_weight", 0.2),
        iou_weight=loss_cfg.get("iou_weight", 0.2),
        focal_gamma=loss_cfg.get("focal_gamma", 2.0),
        focal_alpha=loss_cfg.get("focal_alpha", 0.25),
        smooth=loss_cfg.get("smooth", 1e-6),
        class_weights=class_weights,
    )
