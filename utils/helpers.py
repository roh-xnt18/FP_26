"""Utility helpers: seeding, device setup, reproducibility."""
import os
import random
import numpy as np
import torch
from pathlib import Path
from omegaconf import OmegaConf, DictConfig
from typing import Union


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(f"[Device] {props.name} | {props.total_memory / 1024**3:.1f} GB VRAM")
    else:
        device = torch.device("cpu")
        print("[Device] CPU (no CUDA found)")
    return device


def load_config(config_path: str, overrides: list = None) -> DictConfig:
    """Load YAML config with optional CLI overrides."""
    cfg = OmegaConf.load(config_path)
    base_path = Path(config_path).parent / "base_config.yaml"
    if base_path.exists() and config_path != str(base_path):
        base_cfg = OmegaConf.load(base_path)
        cfg = OmegaConf.merge(base_cfg, cfg)
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)
    return cfg


def ensure_dirs(*dirs) -> None:
    """Create directories if they don't exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_class_weights(label_counts: dict, num_classes: int,
                           ignore_index: int = 255) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced datasets."""
    counts = np.array([label_counts.get(i, 1) for i in range(num_classes)], dtype=np.float64)
    weights = 1.0 / (counts + 1e-8)
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def colorize_mask(mask: np.ndarray, palette: list) -> np.ndarray:
    """Convert integer label mask to RGB using a color palette."""
    import numpy as np
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in enumerate(palette):
        rgb[mask == cls_id] = color
    return rgb
