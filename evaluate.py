"""
evaluate.py — Run evaluation on test split and save visualizations.

Usage:
    python evaluate.py --config configs/segformer_b2.yaml --checkpoint outputs/checkpoints/best_model.pth
    python evaluate.py --config configs/segformer_b2.yaml --checkpoint outputs/checkpoints/best_model.pth --tta
"""
import argparse
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils import set_seed, get_device, load_config, ensure_dirs, print_metrics_table
from utils.logger import get_logger
from utils.checkpoint import CheckpointManager
from data.datamodule import SatelliteDataModule
from data.dataset import ColorMapper
from models.model_factory import create_model
from evaluation.metrics import SegmentationMetrics, compute_confusion_matrix
from evaluation.visualizer import (
    save_prediction_grid, save_confidence_heatmap,
    save_confusion_matrix, save_error_map,
)
from inference.tta import tta_predict


def parse_args():
    parser = argparse.ArgumentParser(description="Satellite Segmentation — Evaluation")
    parser.add_argument("--config",     type=str, default="configs/segformer_b2.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--split",      type=str, default="test",
                        choices=["val", "test"])
    parser.add_argument("--tta",        action="store_true", help="Enable TTA")
    parser.add_argument("--save_vis",   action="store_true", default=True)
    parser.add_argument("overrides",    nargs="*")
    return parser.parse_args()


def main():
    args   = parse_args()
    cfg    = load_config(args.config, args.overrides)
    ensure_dirs(cfg.project.output_dir + "/eval_results")
    logger = get_logger("evaluate", cfg.project.output_dir + "/logs")
    set_seed(cfg.project.seed)
    device = get_device()

    # Data
    dm = SatelliteDataModule(cfg)
    dm.setup()
    loader = dm.test_dataloader() if args.split == "test" else dm.val_dataloader()

    # Model
    model = create_model(cfg)
    CheckpointManager.load(args.checkpoint, model, device=str(device))
    model.to(device)
    model.eval()
    logger.info(f"Loaded checkpoint: {args.checkpoint}")

    # Metrics
    metrics   = SegmentationMetrics(cfg.data.num_classes,
                                     cfg.data.get("ignore_index", 255), device)
    cm_accum  = np.zeros((cfg.data.num_classes, cfg.data.num_classes), dtype=np.int64)
    vis_dir   = Path(cfg.project.output_dir) / "eval_results"
    class_names = list(cfg.data.class_names)

    logger.info(f"Evaluating on {args.split} split ({len(loader)} batches)...")

    with torch.no_grad():
        for i, batch in enumerate(loader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            paths  = batch.get("path", [f"sample_{i}"])

            if args.tta:
                probs  = tta_predict(model, images, num_augments=8)
                logits = torch.log(probs.clamp(min=1e-8))
            else:
                with torch.amp.autocast("cuda", enabled=cfg.training.mixed_precision):
                    logits = model(images)

            metrics.update(logits, labels)

            # Accumulate confusion matrix
            preds_np  = logits.argmax(1).cpu().numpy()
            labels_np = labels.cpu().numpy()
            for p, t in zip(preds_np, labels_np):
                cm_accum += compute_confusion_matrix(
                    p, t, cfg.data.num_classes, cfg.data.get("ignore_index", 255)
                )

            # Visualise first 10 samples
            if args.save_vis and i < 10:
                import torch.nn.functional as F
                prob_map = F.softmax(logits[0], dim=0).cpu().numpy()
                img_np   = images[0].cpu().permute(1,2,0).numpy()
                # Denormalize
                mean = np.array([0.485, 0.456, 0.406])
                std  = np.array([0.229, 0.224, 0.225])
                img_np = ((img_np * std + mean) * 255).clip(0, 255).astype(np.uint8)
                gt_np  = labels_np[0]
                pd_np  = preds_np[0]
                stem   = Path(paths[0]).stem if paths else f"sample_{i}"

                save_prediction_grid(img_np, gt_np, pd_np,
                                      str(vis_dir / f"{stem}_pred.png"),
                                      class_names=class_names)
                save_confidence_heatmap(prob_map,
                                         str(vis_dir / f"{stem}_conf.png"),
                                         class_names=class_names)
                save_error_map(gt_np, pd_np,
                                str(vis_dir / f"{stem}_error.png"))

    # Final metrics
    results = metrics.compute(class_names)
    results["tta"] = args.tta

    logger.info("=== Evaluation Results ===")
    print_metrics_table(results, title=f"Test Metrics ({'TTA' if args.tta else 'No TTA'})")

    # Confusion matrix
    save_confusion_matrix(cm_accum,
                           str(vis_dir / "confusion_matrix.png"),
                           class_names=class_names)
    logger.info(f"Results saved to: {vis_dir}")


if __name__ == "__main__":
    main()
