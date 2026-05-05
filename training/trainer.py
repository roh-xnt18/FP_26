"""
Full training engine with:
 - Mixed precision (torch.amp)
 - Gradient accumulation
 - Gradient clipping
 - Per-epoch val metrics (mIoU, Dice)
 - Best checkpoint tracking
 - WandB optional logging
"""
import time
import torch
import torch.nn as nn
from torch.amp import GradScaler
from omegaconf import DictConfig
from typing import Optional
import numpy as np

from utils import (
    get_logger, get_progress_bar, print_metrics_table,
    CheckpointManager, build_checkpoint_state,
)
from losses import build_loss
from evaluation.metrics import SegmentationMetrics
from training.callbacks import EarlyStopping
from training.schedulers import build_scheduler


class Trainer:
    """
    Main training loop for semantic segmentation.

    Usage:
        trainer = Trainer(cfg, model, datamodule)
        trainer.fit()
    """

    def __init__(self, cfg: DictConfig, model: nn.Module, datamodule):
        self.cfg       = cfg
        self.model     = model
        self.dm        = datamodule
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger    = get_logger("trainer", cfg.project.output_dir + "/logs")

        # Move model to device
        self.model.to(self.device)

        # Optimizer
        self.optimizer = self._build_optimizer()

        # Loss
        class_weights = (
            datamodule.class_weights.to(self.device)
            if datamodule.class_weights is not None else None
        )
        self.criterion = build_loss(cfg, class_weights).to(self.device)

        # Scheduler (built after optimizer)
        train_steps = len(datamodule.train_dataloader())
        self.scheduler = build_scheduler(cfg, self.optimizer,
                                          num_training_steps=train_steps)

        # AMP scaler
        self.scaler = GradScaler("cuda", enabled=cfg.training.mixed_precision)

        # Checkpoint manager
        self.ckpt_manager = CheckpointManager(
            output_dir=cfg.project.output_dir,
            top_k=cfg.training.checkpoint_top_k,
        )

        # Early stopping
        self.early_stop = EarlyStopping(
            patience=cfg.training.early_stopping_patience,
            mode="max",
        )

        # Metrics
        self.metrics = SegmentationMetrics(
            num_classes=cfg.data.num_classes,
            ignore_index=cfg.data.get("ignore_index", 255),
            device=self.device,
        )

        # WandB (optional)
        self.use_wandb = cfg.logging.use_wandb
        if self.use_wandb:
            self._init_wandb()

        self.grad_accum = cfg.training.gradient_accumulation_steps
        self.grad_clip  = cfg.training.gradient_clip
        self.epochs     = cfg.training.epochs
        self.start_epoch = 0

        # Resume from checkpoint
        if cfg.training.resume_from:
            self._resume(cfg.training.resume_from)

    # ──────────────────────────────────────────────────────────
    def fit(self) -> dict:
        """Run training + validation for all epochs."""
        self.logger.info(f"Starting training on {self.device}")
        self.logger.info(
            f"Train batches: {len(self.dm.train_dataloader())} | "
            f"Val batches: {len(self.dm.val_dataloader())}"
        )

        best_metrics = {}
        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.time()

            train_metrics = self._train_epoch(epoch)
            val_metrics   = self._val_epoch(epoch)

            elapsed = time.time() - t0
            epoch_metrics = {**train_metrics, **val_metrics,
                             "epoch": epoch, "time_s": round(elapsed, 1)}

            self._log_epoch(epoch_metrics, epoch)

            # Checkpoint + early stopping
            val_miou = val_metrics.get("val_miou", 0.0)
            is_best  = self.ckpt_manager.is_best(val_miou)

            state = build_checkpoint_state(
                self.model, self.optimizer, self.scheduler, epoch, val_metrics, self.cfg
            )
            self.ckpt_manager.save(state, val_miou, epoch, is_best=is_best)

            if is_best:
                best_metrics = val_metrics.copy()

            if self.early_stop(val_miou):
                self.logger.info(f"Early stopping at epoch {epoch}")
                break

        self.logger.info("Training complete.")
        print_metrics_table(best_metrics, title="Best Validation Metrics")
        return best_metrics

    # ──────────────────────────────────────────────────────────
    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        loader = self.dm.train_dataloader()
        total_loss = 0.0
        n_steps    = 0

        self.optimizer.zero_grad()

        with get_progress_bar() as pbar:
            task = pbar.add_task(f"[cyan]Train Epoch {epoch}", total=len(loader))

            for step, batch in enumerate(loader):
                images = batch["image"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=self.cfg.training.mixed_precision):
                    logits = self.model(images)
                    loss_dict = self.criterion(logits, labels)
                    loss = loss_dict["total"] / self.grad_accum

                self.scaler.scale(loss).backward()

                if (step + 1) % self.grad_accum == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                    if self.scheduler is not None:
                        self.scheduler.step()

                total_loss += loss_dict["total"].item()
                n_steps    += 1
                pbar.advance(task)

        return {"train_loss": total_loss / max(n_steps, 1)}

    # ──────────────────────────────────────────────────────────
    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> dict:
        self.model.eval()
        self.metrics.reset()
        total_loss = 0.0
        n_steps    = 0

        loader = self.dm.val_dataloader()
        with get_progress_bar() as pbar:
            task = pbar.add_task("[green]Validating", total=len(loader))
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=self.cfg.training.mixed_precision):
                    logits = self.model(images)
                    loss_dict = self.criterion(logits, labels)

                total_loss += loss_dict["total"].item()
                n_steps    += 1
                self.metrics.update(logits, labels)
                pbar.advance(task)

        computed = self.metrics.compute()
        computed["val_loss"] = total_loss / max(n_steps, 1)
        return computed

    # ──────────────────────────────────────────────────────────
    def _build_optimizer(self):
        cfg    = self.cfg.optimizer
        lr     = self.cfg.training.learning_rate
        wd     = self.cfg.training.weight_decay
        name   = cfg.get("name", "adamw").lower()

        if name == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd,
                betas=tuple(cfg.get("betas", [0.9, 0.999])),
                eps=cfg.get("eps", 1e-8),
            )
        elif name == "sgd":
            return torch.optim.SGD(
                self.model.parameters(), lr=lr, weight_decay=wd,
                momentum=0.9, nesterov=True,
            )
        elif name == "adam":
            return torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=wd,
            )
        raise ValueError(f"Unknown optimizer: {name}")

    def _log_epoch(self, metrics: dict, epoch: int) -> None:
        log_str = f"Epoch {epoch:03d} | " + " | ".join(
            f"{k}={v:.4f}" for k, v in metrics.items()
            if isinstance(v, float)
        )
        self.logger.info(log_str)
        if self.use_wandb:
            import wandb
            wandb.log(metrics, step=epoch)

    def _init_wandb(self) -> None:
        import wandb
        from omegaconf import OmegaConf
        wandb.init(
            project=self.cfg.logging.wandb_project,
            name=self.cfg.project.experiment_id,
            config=OmegaConf.to_container(self.cfg, resolve=True),
        )

    def _resume(self, path: str) -> None:
        from utils.checkpoint import CheckpointManager
        ckpt = CheckpointManager.load(
            path, self.model, self.optimizer, self.scheduler, str(self.device)
        )
        self.start_epoch = ckpt.get("epoch", 0) + 1
