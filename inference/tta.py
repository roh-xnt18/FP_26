"""
Test-Time Augmentation (TTA): D4 group (8 flips/rotations).
Averages softmax probabilities across all augmented predictions.
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Callable, Optional


def _apply_tta_transform(image: torch.Tensor, idx: int) -> torch.Tensor:
    """Apply one of 8 D4 transforms to a batch tensor B×C×H×W."""
    if idx == 0: return image
    if idx == 1: return torch.flip(image, dims=[3])          # H-flip
    if idx == 2: return torch.flip(image, dims=[2])          # V-flip
    if idx == 3: return torch.flip(image, dims=[2, 3])       # HV-flip
    if idx == 4: return torch.rot90(image, 1, [2, 3])        # 90°
    if idx == 5: return torch.flip(torch.rot90(image,1,[2,3]),dims=[3])
    if idx == 6: return torch.rot90(image, 2, [2, 3])        # 180°
    if idx == 7: return torch.rot90(image, 3, [2, 3])        # 270°
    return image


def _invert_tta_transform(logits: torch.Tensor, idx: int) -> torch.Tensor:
    """Inverse transform on logits to bring back to original orientation."""
    if idx == 0: return logits
    if idx == 1: return torch.flip(logits, dims=[3])
    if idx == 2: return torch.flip(logits, dims=[2])
    if idx == 3: return torch.flip(logits, dims=[2, 3])
    if idx == 4: return torch.rot90(logits, 3, [2, 3])       # inverse of 90°
    if idx == 5: return torch.flip(torch.rot90(logits,3,[2,3]),dims=[3])
    if idx == 6: return torch.rot90(logits, 2, [2, 3])
    if idx == 7: return torch.rot90(logits, 1, [2, 3])
    return logits


@torch.no_grad()
def tta_predict(
    model: torch.nn.Module,
    images: torch.Tensor,
    num_augments: int = 8,
    use_amp: bool = True,
) -> torch.Tensor:
    """
    Run TTA inference on a batch.

    Args:
        model:        segmentation model in eval mode
        images:       B × 3 × H × W
        num_augments: 1–8 (8 = full D4 group)
        use_amp:      enable mixed precision

    Returns:
        avg_probs: B × C × H × W  (averaged softmax probabilities)
    """
    all_probs = []
    for i in range(num_augments):
        aug_images = _apply_tta_transform(images, i)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(aug_images)
        logits = _invert_tta_transform(logits, i)
        probs  = F.softmax(logits, dim=1)
        all_probs.append(probs)

    return torch.stack(all_probs, dim=0).mean(dim=0)
