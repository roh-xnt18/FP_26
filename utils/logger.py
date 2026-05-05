"""Rich console logger + file logger."""
import logging
import sys
import io
from pathlib import Path
from datetime import datetime
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, TimeRemainingColumn, MofNCompleteColumn
)
from rich.table import Table
from rich import print as rprint

# Force UTF-8 on Windows to avoid cp1252 charmap errors
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

console = Console(force_terminal=True, highlight=False)


def get_logger(name: str, log_dir: str = "outputs/logs",
               level: int = logging.INFO) -> logging.Logger:
    """Create a logger with Rich console + file output."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"{name}_{timestamp}.log"

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    # Rich console handler
    rich_handler = RichHandler(console=console, show_time=True,
                                show_path=False, markup=True)
    rich_handler.setLevel(level)
    logger.addHandler(rich_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def get_progress_bar() -> Progress:
    """Return a rich progress bar for training loops."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=console,
        refresh_per_second=5,
    )


def print_metrics_table(metrics: dict, title: str = "Metrics") -> None:
    """Print a formatted metrics table to console."""
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="dim", width=24)
    table.add_column("Value", justify="right")
    for k, v in metrics.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:.4f}")
        else:
            table.add_row(k, str(v))
    console.print(table)


def print_config(cfg) -> None:
    """Pretty-print the OmegaConf config."""
    from omegaconf import OmegaConf
    console.rule("[bold green]Configuration")
    console.print(OmegaConf.to_yaml(cfg))
    console.rule()
