"""Training callbacks: EarlyStopping, LearningRateMonitor."""


class EarlyStopping:
    """Stop training when metric stops improving."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4,
                 mode: str = "max"):
        self.patience   = patience
        self.min_delta  = min_delta
        self.mode       = mode
        self.counter    = 0
        self.best_score = None

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter    = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

    def reset(self):
        self.counter    = 0
        self.best_score = None


class LearningRateMonitor:
    """Log current learning rates from optimizer."""

    def get_lrs(self, optimizer) -> dict:
        lrs = {}
        for i, pg in enumerate(optimizer.param_groups):
            lrs[f"lr_group_{i}"] = pg["lr"]
        return lrs
