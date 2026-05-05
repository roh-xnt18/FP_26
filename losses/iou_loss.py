"""IoU (Jaccard) Loss for semantic segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class IoULoss(nn.Module):
    """
    Soft IoU Loss = 1 - (intersection + smooth) / (union + smooth)
    Directly optimises the IoU metric.
    """

    def __init__(self, smooth: float = 1e-6, ignore_index: int = 255):
        super().__init__()
        self.smooth       = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  B × C × H × W
            targets: B × H × W
        Returns:
            Scalar IoU loss.
        """
        num_classes = logits.size(1)
        probs       = F.softmax(logits, dim=1)

        valid_mask  = (targets != self.ignore_index)
        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        targets_oh = F.one_hot(safe_targets, num_classes)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        mask = valid_mask.unsqueeze(1).float()
        probs      = probs * mask
        targets_oh = targets_oh * mask

        dims  = (0, 2, 3)
        inter = (probs * targets_oh).sum(dim=dims)
        union = probs.sum(dim=dims) + targets_oh.sum(dim=dims) - inter
        iou   = (inter + self.smooth) / (union + self.smooth)
        return 1.0 - iou.mean()
