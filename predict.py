"""
predict.py — Run inference on a single image or folder.

Usage:
    python predict.py --image path/to/image.jpg --checkpoint outputs/checkpoints/best_model.pth
    python predict.py --image path/to/folder/  --checkpoint outputs/checkpoints/best_model.pth --tta
    python predict.py --image image.jpg --checkpoint best.pth --export_onnx
"""
import argparse
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils import get_device, load_config, ensure_dirs
from utils.logger import get_logger
from utils.checkpoint import CheckpointManager
from models.model_factory import create_model
from data.transforms import get_inference_transforms
from data.dataset import ColorMapper
from inference.sliding_window import SlidingWindowInference
from inference.tta import tta_predict
from inference.export import export_onnx
from evaluation.visualizer import (
    save_prediction_grid, save_confidence_heatmap, CLASS_COLORS, CLASS_NAMES
)


def parse_args():
    parser = argparse.ArgumentParser(description="Satellite Segmentation — Predict")
    parser.add_argument("--image",      type=str, required=True,
                        help="Path to image or folder of images")
    parser.add_argument("--config",     type=str, default="configs/segformer_b2.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir",    type=str, default="outputs/predictions")
    parser.add_argument("--tta",        action="store_true")
    parser.add_argument("--sliding_window", action="store_true",
                        help="Use sliding window (for very large images)")
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--overlap",    type=float, default=0.5)
    parser.add_argument("--export_onnx", action="store_true",
                        help="Export model to ONNX before inference")
    parser.add_argument("overrides",    nargs="*")
    return parser.parse_args()


def predict_single(image_path: Path, model, device, cfg, args,
                   transform, sw_engine, out_dir: Path):
    """Run prediction on one image and save outputs."""
    from PIL import Image as PILImage
    import torch.nn.functional as F

    image_np = np.array(PILImage.open(image_path).convert("RGB"), dtype=np.uint8)
    H, W, _  = image_np.shape

    model.eval()
    with torch.no_grad():
        if args.sliding_window or min(H, W) > 768:
            pred_mask = sw_engine.predict(image_np)
            prob_map  = sw_engine.predict_proba(image_np)
        else:
            aug    = transform(image=image_np)
            tensor = aug["image"].unsqueeze(0).to(device)

            if args.tta:
                probs    = tta_predict(model, tensor, num_augments=8)
                prob_map = probs[0].cpu().numpy()
            else:
                with torch.amp.autocast("cuda", enabled=True):
                    logits   = model(tensor)
                probs    = F.softmax(logits, dim=1)
                prob_map = probs[0].cpu().numpy()

            pred_mask = prob_map.argmax(axis=0)

            # Resize to original image size if needed
            if pred_mask.shape != (H, W):
                pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float()
                pred_tensor = F.interpolate(pred_tensor, size=(H, W), mode="nearest")
                pred_mask   = pred_tensor[0, 0].numpy().astype(np.int64)

    stem = image_path.stem
    save_prediction_grid(
        image_np, pred_mask, pred_mask,
        str(out_dir / f"{stem}_result.png"),
        title=f"Prediction: {image_path.name}",
    )
    save_confidence_heatmap(
        prob_map, str(out_dir / f"{stem}_confidence.png")
    )
    # Save raw label as npy
    np.save(str(out_dir / f"{stem}_label.npy"), pred_mask)
    return pred_mask


def main():
    args   = parse_args()
    cfg    = load_config(args.config, args.overrides)
    ensure_dirs(args.out_dir)
    logger = get_logger("predict", args.out_dir)
    device = get_device()

    # Model
    model = create_model(cfg)
    CheckpointManager.load(args.checkpoint, model, device=str(device))
    model.to(device)
    model.eval()
    logger.info(f"Model loaded: {args.checkpoint}")

    # ONNX export
    if args.export_onnx:
        onnx_path = Path(args.out_dir) / "model.onnx"
        export_onnx(model, str(onnx_path), image_size=args.patch_size)

    # Transforms + sliding window engine
    transform = get_inference_transforms()
    sw_engine = SlidingWindowInference(
        model=model,
        num_classes=cfg.data.num_classes,
        patch_size=args.patch_size,
        overlap=args.overlap,
        transform=transform,
        device=device,
    )

    # Collect image paths
    input_path = Path(args.image)
    if input_path.is_dir():
        image_paths = list(input_path.glob("*.jpg")) + \
                      list(input_path.glob("*.jpeg")) + \
                      list(input_path.glob("*.png")) + \
                      list(input_path.glob("*.tif"))
    else:
        image_paths = [input_path]

    out_dir = Path(args.out_dir)
    logger.info(f"Running inference on {len(image_paths)} image(s)...")

    for img_path in image_paths:
        pred = predict_single(img_path, model, device, cfg, args,
                               transform, sw_engine, out_dir)
        logger.info(f"  {img_path.name} → classes: {np.unique(pred).tolist()}")

    logger.info(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
