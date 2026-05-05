"""
SatelliteDataset: loads image+mask pairs, converts RGB masks to integer label maps.
ColorMapper: fast O(1) LUT-based RGB→class-id conversion.
"""
import json
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Optional, List, Tuple, Dict
import torch
from torch.utils.data import Dataset


# ──────────────────────────────────────────────────────────────
# Color Mapper
# ──────────────────────────────────────────────────────────────
class ColorMapper:
    """Maps RGB pixel values to class indices via a 256^3 LUT."""

    # Roboflow/Supervisely observed palette for this dataset
    # NOTE: class_id 0 mask pixels (132,41,246) = Land in real imagery
    #       class_id 1 mask pixels (226,169,41) = Water in real imagery
    #       (confirmed by visual inspection — names in original annotation were swapped)
    DEFAULT_COLOR_MAP: Dict[Tuple[int, int, int], int] = {
        (132, 41, 246): 0,   # Land
        (226, 169, 41): 1,   # Water
        (60,  16, 152): 2,   # Building
        (254, 221, 58):  3,  # Vegetation
        (110, 193, 228): 4,  # Paved Road
        (155, 155, 155): 5,  # Unlabeled
        (0,   0,   0):   255, # Background (ignore)
    }

    CLASS_NAMES = ["Land", "Water", "Building", "Vegetation", "Paved Road", "Unlabeled"]

    # Visualization palette (RGB) per class — confirmed by user
    VIS_PALETTE = [
        (80,  227, 194),  # 0 Land        → teal     #50E3C2
        (245, 166, 35),   # 1 Water       → orange   #F5A623
        (65,  117, 5),    # 2 Building    → dk green #417505
        (222, 89,  127),  # 3 Vegetation  → pink/mag #DE597F
        (208, 2,   27),   # 4 Paved Road  → red      #D0021B
        (155, 155, 155),  # 5 Unlabeled   → gray     #9B9B9B
        (0,   0,   0),    # ignore
    ]

    def __init__(self, color_map_path: Optional[str] = None):
        if color_map_path and Path(color_map_path).exists():
            with open(color_map_path, "r") as f:
                raw = json.load(f)
            self.color_map = {}
            for k, v in raw.items():
                rgb = tuple(int(x.strip()) for x in k.strip("[]").split(","))
                self.color_map[rgb] = v["class_id"]
        else:
            self.color_map = self.DEFAULT_COLOR_MAP

        self._build_lut()

    def _build_lut(self) -> None:
        """Build a (256,256,256) lookup table for O(1) color conversion."""
        self.lut = np.full((256, 256, 256), 255, dtype=np.uint8)
        for (r, g, b), class_id in self.color_map.items():
            self.lut[r, g, b] = class_id

    def rgb_to_label(self, mask_rgb: np.ndarray) -> np.ndarray:
        """Convert H×W×3 RGB array to H×W integer label map."""
        r = mask_rgb[:, :, 0].astype(np.int32)
        g = mask_rgb[:, :, 1].astype(np.int32)
        b = mask_rgb[:, :, 2].astype(np.int32)
        return self.lut[r, g, b].copy()


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────
class SatelliteDataset(Dataset):
    """
    Loads satellite image + segmentation mask pairs from
    the tiled dataset structure:
      <root>/Tile <N>/images/*.jpg
      <root>/Tile <N>/masks/*.png
    """

    def __init__(
        self,
        dataset_path: str,
        tile_indices: List[int],
        transform=None,
        color_map_path: Optional[str] = None,
        return_path: bool = False,
    ):
        self.dataset_path = Path(dataset_path)
        self.tile_indices = tile_indices
        self.transform = transform
        self.color_mapper = ColorMapper(color_map_path)
        self.return_path = return_path
        self.samples: List[Tuple[Path, Path]] = self._collect_samples()

    def _collect_samples(self) -> List[Tuple[Path, Path]]:
        samples = []
        for idx in self.tile_indices:
            tile_dir = self.dataset_path / f"Tile {idx}"
            img_dir  = tile_dir / "images"
            mask_dir = tile_dir / "masks"
            if not img_dir.exists() or not mask_dir.exists():
                continue
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.tif"):
                for img_path in sorted(img_dir.glob(ext)):
                    mask_path = mask_dir / (img_path.stem + ".png")
                    if mask_path.exists():
                        samples.append((img_path, mask_path))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, mask_path = self.samples[idx]

        image    = np.array(Image.open(img_path).convert("RGB"),    dtype=np.uint8)
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"),   dtype=np.uint8)
        label    = self.color_mapper.rgb_to_label(mask_rgb)         # H×W uint8

        if self.transform is not None:
            augmented = self.transform(image=image, mask=label)
            image = augmented["image"]          # tensor C×H×W  float32
            label = augmented["mask"].long()    # tensor H×W    int64

        result = {"image": image, "label": label}
        if self.return_path:
            result["path"] = str(img_path)
        return result

    def get_label_counts(self, num_classes: int = 6) -> Dict[int, int]:
        """Count pixels per class across entire split (for class-weight calc)."""
        counts = {i: 0 for i in range(num_classes)}
        for _, mask_path in self.samples:
            mask_rgb = np.array(Image.open(mask_path).convert("RGB"), dtype=np.uint8)
            label = self.color_mapper.rgb_to_label(mask_rgb)
            for c in range(num_classes):
                counts[c] += int((label == c).sum())
        return counts
