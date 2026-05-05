"""
Segmentation metrics: mIoU, Dice, Pixel Accuracy, per-class IoU.
Uses torchmetrics for efficient GPU computation.
"""
import torch
from torchmetrics import MetricCollection
from torchmetrics.segmentation import MeanIoU
from torchmetrics.classification import (
    MulticlassF1Score,
    MulticlassAccuracy,
    MulticlassJaccardIndex,
)
from typing import Optional, Dict
import numpy as np


class SegmentationMetrics:
    """
    Wraps torchmetrics for mIoU, Dice (F1), Pixel Accuracy.
    Supports per-class breakdown and ignore_index.
    """

    def __init__(self, num_classes: int, ignore_index: int = 255,
                 device: Optional[torch.device] = None):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.device       = device or torch.device("cpu")

        # Per-class IoU
        self.per_class_iou = MulticlassJaccardIndex(
            num_classes=num_classes,
            ignore_index=ignore_index,
            average="none",
        ).to(self.device)

        # Mean IoU
        self.miou = MulticlassJaccardIndex(
            num_classes=num_classes,
            ignore_index=ignore_index,
            average="macro",
        ).to(self.device)

        # Dice (F1)
        self.dice = MulticlassF1Score(
            num_classes=num_classes,
            ignore_index=ignore_index,
            average="macro",
        ).to(self.device)

        # Pixel accuracy
        self.pixel_acc = MulticlassAccuracy(
            num_classes=num_classes,
            ignore_index=ignore_index,
            average="micro",
        ).to(self.device)

        # Per-class Dice
        self.per_class_dice = MulticlassF1Score(
            num_classes=num_classes,
            ignore_index=ignore_index,
            average="none",
        ).to(self.device)

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Args:
            logits:  B × C × H × W  (raw logits)
            targets: B × H × W      (integer labels)
        """
        preds = logits.argmax(dim=1)   # B × H × W
        self.miou.update(preds, targets)
        self.dice.update(preds, targets)
        self.pixel_acc.update(preds, targets)
        self.per_class_iou.update(preds, targets)
        self.per_class_dice.update(preds, targets)

    def compute(self, class_names: Optional[list] = None) -> Dict[str, float]:
        """Return aggregated metrics dictionary."""
        miou      = self.miou.compute().item()
        dice      = self.dice.compute().item()
        pix_acc   = self.pixel_acc.compute().item()
        cls_iou   = self.per_class_iou.compute().cpu().numpy()
        cls_dice  = self.per_class_dice.compute().cpu().numpy()

        metrics = {
            "val_miou":       miou,
            "val_dice":       dice,
            "val_pixel_acc":  pix_acc,
        }

        names = class_names or [f"class_{i}" for i in range(self.num_classes)]
        for i, name in enumerate(names):
            metrics[f"iou_{name}"]  = float(cls_iou[i])
            metrics[f"dice_{name}"] = float(cls_dice[i])

        return metrics

    def reset(self) -> None:
        self.miou.reset()
        self.dice.reset()
        self.pixel_acc.reset()
        self.per_class_iou.reset()
        self.per_class_dice.reset()


def compute_confusion_matrix(preds: np.ndarray, targets: np.ndarray,
                              num_classes: int,
                              ignore_index: int = 255) -> np.ndarray:
    """Compute C×C confusion matrix, ignoring `ignore_index`."""
    mask = targets != ignore_index
    p    = preds[mask]
    t    = targets[mask]
    cm   = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred_c, true_c in zip(p.ravel(), t.ravel()):
        if pred_c < num_classes and true_c < num_classes:
            cm[true_c, pred_c] += 1
    return cm
