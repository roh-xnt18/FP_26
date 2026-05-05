"""
Visualization utilities:
 - Side-by-side image/GT/prediction overlays
 - Per-class confidence heatmaps
 - Confusion matrix plot
 - Error analysis maps (FP / FN)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Optional, List
import torch
import torch.nn.functional as F


# Class-level visualization palette — verified against trained model output
# class 0 mask pixels (purple in masks) = Land in real imagery → display as teal
# class 1 mask pixels (orange in masks) = Water in real imagery → display as orange
CLASS_COLORS = np.array([
    [80,  227, 194],   # 0 Land        — teal     #50E3C2
    [245, 166, 35],    # 1 Water       — orange   #F5A623
    [65,  117, 5],     # 2 Building    — dk green #417505
    [222, 89,  127],   # 3 Vegetation  — pink/mag #DE597F
    [208, 2,   27],    # 4 Paved Road  — red      #D0021B
    [155, 155, 155],   # 5 Unlabeled   — gray     #9B9B9B
    [0,   0,   0],     # 255 ignore    — black
], dtype=np.uint8)

CLASS_NAMES = ["Land", "Water", "Building", "Vegetation", "Paved Road", "Unlabeled"]


def _label_to_rgb(label: np.ndarray, palette: np.ndarray = CLASS_COLORS) -> np.ndarray:
    """Convert integer label map H×W to RGB H×W×3."""
    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    for i, color in enumerate(palette[:-1]):   # skip ignore color
        rgb[label == i] = color
    return rgb


def save_prediction_grid(
    image:     np.ndarray,
    gt_mask:   np.ndarray,
    pred_mask: np.ndarray,
    save_path: str,
    class_names: List[str] = CLASS_NAMES,
    title:     str = "",
) -> None:
    """Save a 3-panel figure: image | ground truth | prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(image)
    axes[0].set_title("Image", fontsize=13)
    axes[0].axis("off")

    axes[1].imshow(_label_to_rgb(gt_mask))
    axes[1].set_title("Ground Truth", fontsize=13)
    axes[1].axis("off")

    axes[2].imshow(_label_to_rgb(pred_mask))
    axes[2].set_title("Prediction", fontsize=13)
    axes[2].axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=CLASS_COLORS[i] / 255.0, label=name)
        for i, name in enumerate(class_names)
    ]
    fig.legend(handles=patches, loc="lower center", ncol=len(class_names),
               fontsize=9, framealpha=0.8)

    if title:
        fig.suptitle(title, fontsize=14, y=1.01)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_confidence_heatmap(
    prob_map:  np.ndarray,
    save_path: str,
    class_names: List[str] = CLASS_NAMES,
) -> None:
    """Plot per-class confidence (softmax probability) heatmaps."""
    num_cls = prob_map.shape[0]
    cols    = min(num_cls, 3)
    rows    = (num_cls + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = np.array(axes).ravel()

    for i in range(num_cls):
        ax = axes[i]
        im = ax.imshow(prob_map[i], cmap="viridis", vmin=0, vmax=1)
        ax.set_title(class_names[i] if i < len(class_names) else f"class_{i}",
                     fontsize=11)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for j in range(num_cls, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    cm:          np.ndarray,
    save_path:   str,
    class_names: List[str] = CLASS_NAMES,
    normalize:   bool = True,
) -> None:
    """Plot and save a normalised confusion matrix."""
    import seaborn as sns
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm, annot=True, fmt=".2f" if normalize else "d",
        xticklabels=class_names, yticklabels=class_names,
        cmap="Blues", ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix (normalised)" if normalize else "Confusion Matrix",
                 fontsize=13)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_error_map(
    gt_mask:   np.ndarray,
    pred_mask: np.ndarray,
    save_path: str,
) -> None:
    """Visualise FP (red) / FN (blue) / correct (green) / ignore (gray)."""
    correct = (gt_mask == pred_mask) & (gt_mask != 255)
    fp      = (pred_mask != gt_mask) & (gt_mask != 255) & (pred_mask != 255)
    fn      = (pred_mask != gt_mask) & (gt_mask != 255) & (pred_mask == gt_mask)
    ignore  = (gt_mask == 255)

    rgb = np.zeros((*gt_mask.shape, 3), dtype=np.uint8)
    rgb[correct] = [0,   200, 0]    # green
    rgb[fp]      = [220, 50,  50]   # red
    rgb[fn]      = [50,  50,  220]  # blue
    rgb[ignore]  = [180, 180, 180]  # gray

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb)
    ax.set_title("Error Map: ✓Correct  ✗FP  ✗FN", fontsize=12)
    ax.axis("off")
    patches = [
        mpatches.Patch(color=[0, 200/255, 0],   label="Correct"),
        mpatches.Patch(color=[220/255, 50/255, 50/255], label="False Positive"),
        mpatches.Patch(color=[50/255, 50/255, 220/255], label="False Negative"),
        mpatches.Patch(color=[0.7, 0.7, 0.7],   label="Ignored"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_class_distribution_chart(
    label_counts: dict,
    class_names:  List[str],
    save_path:    str,
) -> None:
    """Bar chart of pixel counts per class."""
    names  = class_names
    values = [label_counts.get(i, 0) for i in range(len(names))]
    colors = [tuple(c / 255.0) for c in CLASS_COLORS[:len(names)]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Pixel Count", fontsize=12)
    ax.set_title("Class Distribution", fontsize=13)
    ax.bar_label(bars, labels=[f"{v/1e6:.1f}M" for v in values], fontsize=9)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
