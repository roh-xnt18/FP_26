"""Checkpoint save/load/resume utilities."""
import torch
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages saving top-K checkpoints and best model."""

    def __init__(self, output_dir: str, top_k: int = 3,
                 monitor: str = "val_miou", mode: str = "max"):
        self.output_dir = Path(output_dir) / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.top_k = top_k
        self.monitor = monitor
        self.mode = mode
        self.best_score = float("-inf") if mode == "max" else float("inf")
        self.checkpoints: list = []  # [(score, path)]

    def save(self, state: Dict[str, Any], score: float,
             epoch: int, is_best: bool = False) -> Path:
        """Save checkpoint; prune if over top_k."""
        ckpt_name = f"epoch_{epoch:04d}_miou_{score:.4f}.pth"
        ckpt_path = self.output_dir / ckpt_name
        torch.save(state, ckpt_path)

        self.checkpoints.append((score, ckpt_path))
        self.checkpoints.sort(key=lambda x: x[0],
                               reverse=(self.mode == "max"))

        # Prune old checkpoints beyond top_k
        while len(self.checkpoints) > self.top_k:
            _, old_path = self.checkpoints.pop()
            if old_path.exists():
                import time
                for attempt in range(5):
                    try:
                        old_path.unlink()
                        logger.info(f"Removed old checkpoint: {old_path.name}")
                        break
                    except PermissionError:
                        time.sleep(1.0)  # wait for Windows to release the file handle
                else:
                    logger.warning(f"Could not delete {old_path.name} (in use), skipping.")

        # Save best
        if is_best:
            best_path = self.output_dir / "best_model.pth"
            shutil.copyfile(ckpt_path, best_path)
            logger.info(f"New best model saved (score={score:.4f})")

        return ckpt_path

    def is_best(self, score: float) -> bool:
        if self.mode == "max":
            improved = score > self.best_score
        else:
            improved = score < self.best_score
        if improved:
            self.best_score = score
        return improved

    @staticmethod
    def load(path: str, model: torch.nn.Module,
             optimizer=None, scheduler=None,
             device: str = "cuda") -> Dict[str, Any]:
        """Load checkpoint and restore model/optimizer state."""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        logger.info(f"Resumed from checkpoint: {path} (epoch {ckpt.get('epoch', '?')})")
        return ckpt


def build_checkpoint_state(model, optimizer, scheduler, epoch: int,
                             metrics: dict, cfg) -> Dict[str, Any]:
    """Build the checkpoint dictionary."""
    from omegaconf import OmegaConf
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
