"""Learning rate schedulers with warm-up support."""
import torch
import math
from omegaconf import DictConfig


class WarmupWrapper:
    """Linear warm-up wrapper around any PyTorch scheduler."""

    def __init__(self, optimizer, warmup_steps: int, after_scheduler):
        self.optimizer       = optimizer
        self.warmup_steps    = warmup_steps
        self.after_scheduler = after_scheduler
        self._step           = 0
        self.base_lrs        = [pg["lr"] for pg in optimizer.param_groups]
        # Start from near-zero
        for pg in optimizer.param_groups:
            pg["lr"] = 1e-8

    def step(self):
        self._step += 1
        if self._step <= self.warmup_steps:
            progress = self._step / max(self.warmup_steps, 1)
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg["lr"] = base_lr * progress
        else:
            self.after_scheduler.step()

    def state_dict(self):
        return {
            "_step": self._step,
            "after": self.after_scheduler.state_dict(),
        }

    def load_state_dict(self, state):
        self._step = state["_step"]
        self.after_scheduler.load_state_dict(state["after"])


def build_scheduler(cfg: DictConfig, optimizer,
                    num_training_steps: int = 1000):
    """Build LR scheduler from config."""
    sched_cfg = cfg.scheduler
    name      = sched_cfg.get("name", "cosine_warm_restarts").lower()
    warmup_ep = sched_cfg.get("warmup_epochs", 5)
    warmup_steps = warmup_ep * num_training_steps

    if name == "cosine_warm_restarts":
        T_0   = sched_cfg.get("T_0", 20) * num_training_steps
        T_mult = sched_cfg.get("T_mult", 2)
        eta_min = sched_cfg.get("eta_min", 1e-7)
        base = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_mult, eta_min=eta_min,
        )

    elif name == "one_cycle":
        max_lr   = sched_cfg.get("max_lr", cfg.training.learning_rate * 10)
        pct_start = sched_cfg.get("pct_start", 0.3)
        total_steps = cfg.training.epochs * num_training_steps
        base = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=pct_start,
        )
        return base  # OneCycleLR includes warm-up internally

    elif name == "cosine":
        total_steps = cfg.training.epochs * num_training_steps
        eta_min = sched_cfg.get("eta_min", 1e-7)
        base = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=eta_min,
        )

    elif name == "poly":
        power = sched_cfg.get("power", 0.9)
        total_steps = cfg.training.epochs * num_training_steps
        base = torch.optim.lr_scheduler.PolynomialLR(
            optimizer, total_iters=total_steps, power=power,
        )

    elif name == "step":
        step_size = sched_cfg.get("step_size", 30) * num_training_steps
        gamma     = sched_cfg.get("gamma", 0.1)
        base = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma,
        )

    else:
        raise ValueError(f"Unknown scheduler: {name}")

    if warmup_steps > 0:
        return WarmupWrapper(optimizer, warmup_steps, base)
    return base
