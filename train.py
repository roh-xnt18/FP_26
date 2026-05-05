"""
train.py — Main training entrypoint.

Usage:
    python train.py                                          # uses configs/segformer_b2.yaml
    python train.py --config configs/deeplabv3plus.yaml
    python train.py --config configs/unet_pp.yaml
    python train.py --config configs/segformer_b2.yaml training.epochs=50 training.batch_size=2
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from utils import set_seed, get_device, load_config, ensure_dirs, count_parameters, print_config
from utils.logger import get_logger
from data.datamodule import SatelliteDataModule
from models.model_factory import create_model
from training.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Satellite Segmentation — Training")
    parser.add_argument("--config", type=str,
                        default="configs/segformer_b2.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run 1 epoch to validate the pipeline")
    parser.add_argument("overrides", nargs="*",
                        help="Config overrides: key=value pairs")
    return parser.parse_args()


def main():
    args   = parse_args()
    cfg    = load_config(args.config, args.overrides)

    if args.dry_run:
        cfg.training.epochs = 1
        cfg.training.batch_size = 2

    # Directories
    ensure_dirs(
        cfg.project.output_dir,
        cfg.project.output_dir + "/logs",
        cfg.project.output_dir + "/checkpoints",
        cfg.project.output_dir + "/predictions",
        cfg.project.output_dir + "/visualizations",
    )

    logger = get_logger("train", cfg.project.output_dir + "/logs")
    logger.info(f"Experiment: {cfg.project.experiment_id}")
    logger.info(f"Config: {args.config}")
    print_config(cfg)

    # Reproducibility
    set_seed(cfg.project.seed)
    device = get_device()

    # Data
    logger.info("Setting up data...")
    dm = SatelliteDataModule(cfg)
    dm.setup()
    logger.info(
        f"Train: {len(dm.train_dataset)} | "
        f"Val: {len(dm.val_dataset)} | "
        f"Test: {len(dm.test_dataset)}"
    )
    logger.info(f"Class weights: {dm.class_weights.tolist()}")

    # Model
    logger.info(f"Building model: {cfg.model.name}")
    model = create_model(cfg)
    n_params = count_parameters(model)
    logger.info(f"Trainable parameters: {n_params:,}")

    # Train
    trainer = Trainer(cfg, model, dm)
    best_metrics = trainer.fit()

    logger.info("Done! Best metrics:")
    for k, v in best_metrics.items():
        if isinstance(v, float):
            logger.info(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
