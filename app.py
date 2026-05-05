"""
app.py — Flask web server for Satellite Segmentation AI

Usage:
    python app.py --checkpoint outputs/checkpoints/best_model.pth
    python app.py --checkpoint best.pth --config configs/segformer_b2.yaml --port 5000

Opens a browser-based UI at http://localhost:5000
"""
import argparse
import sys
import os
import uuid
import json
import time
import base64
import traceback
from pathlib import Path
from io import BytesIO

# ── Flask ──────────────────────────────────────────────────────────────────────
from flask import Flask, request, jsonify, send_from_directory, send_file, abort
from flask_cors import CORS

# ── ML Imports ─────────────────────────────────────────────────────────────────
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils import get_device, load_config, ensure_dirs
from utils.logger import get_logger
from utils.checkpoint import CheckpointManager
from models.model_factory import create_model
from data.transforms import get_inference_transforms
from inference.sliding_window import SlidingWindowInference
from inference.tta import tta_predict
from evaluation.visualizer import (
    save_prediction_grid, save_confidence_heatmap,
    CLASS_COLORS, CLASS_NAMES
)

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

UPLOAD_DIR = Path("outputs/uploads")
RESULTS_DIR = Path("outputs/web_results")
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

ensure_dirs(str(UPLOAD_DIR), str(RESULTS_DIR))

# ── Global state ───────────────────────────────────────────────────────────────
STATE = {
    "model": None,
    "device": None,
    "cfg": None,
    "transform": None,
    "sw_engine": None,
    "checkpoint": None,
    "config_path": None,
    "loaded": False,
    "model_name": "—",
    "num_classes": 6,
    "error": None,
}


def load_model(checkpoint_path: str, config_path: str) -> None:
    """Load model into global STATE."""
    try:
        cfg = load_config(config_path)
        device = get_device()
        model = create_model(cfg)
        CheckpointManager.load(checkpoint_path, model, device=str(device))
        model.to(device)
        model.eval()

        transform = get_inference_transforms()
        sw_engine = SlidingWindowInference(
            model=model,
            num_classes=cfg.data.num_classes,
            patch_size=cfg.data.patch_size,
            overlap=cfg.data.overlap / cfg.data.patch_size,
            transform=transform,
            device=device,
        )

        STATE.update({
            "model": model,
            "device": device,
            "cfg": cfg,
            "transform": transform,
            "sw_engine": sw_engine,
            "checkpoint": str(Path(checkpoint_path).name),
            "config_path": config_path,
            "loaded": True,
            "model_name": cfg.model.name,
            "num_classes": cfg.data.num_classes,
            "error": None,
        })
        print(f"[✓] Model loaded: {checkpoint_path}")
    except Exception as e:
        STATE["loaded"] = False
        STATE["error"] = str(e)
        print(f"[✗] Failed to load model: {e}")
        traceback.print_exc()


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("frontend", "index.html")


@app.route("/api/status")
def api_status():
    return jsonify({
        "loaded": STATE["loaded"],
        "model_name": STATE["model_name"],
        "checkpoint": STATE["checkpoint"],
        "config_path": STATE["config_path"],
        "num_classes": STATE["num_classes"],
        "class_names": CLASS_NAMES,
        "class_colors": CLASS_COLORS[:STATE["num_classes"]].tolist(),
        "device": str(STATE["device"]) if STATE["device"] else "—",
        "error": STATE["error"],
    })


@app.route("/api/config")
def api_config():
    if not STATE["cfg"]:
        return jsonify({"error": "Model not loaded"}), 400
    cfg = STATE["cfg"]
    return jsonify({
        "patch_size": int(cfg.data.patch_size),
        "overlap": float(cfg.inference.sliding_window_overlap),
        "tta_enabled": bool(cfg.inference.tta_enabled),
        "model_name": cfg.model.name,
        "num_classes": int(cfg.data.num_classes),
        "class_names": list(cfg.data.class_names),
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Accept image upload + inference options, return prediction result URLs."""
    if not STATE["loaded"]:
        return jsonify({"error": "Model not loaded. Start server with --checkpoint flag."}), 503

    # ── Validate file ──────────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTS:
        return jsonify({"error": f"Unsupported file type: {suffix}. Use JPG, PNG, or TIF."}), 400

    # ── Parse inference options ────────────────────────────────────────────────
    use_tta = request.form.get("tta", "false").lower() == "true"
    use_sw  = request.form.get("sliding_window", "false").lower() == "true"
    patch_sz = int(request.form.get("patch_size", 512))
    overlap  = float(request.form.get("overlap", 0.5))

    # ── Save upload ────────────────────────────────────────────────────────────
    job_id = uuid.uuid4().hex[:8]
    save_path = UPLOAD_DIR / f"{job_id}{suffix}"
    file.save(str(save_path))

    # ── Run inference ──────────────────────────────────────────────────────────
    try:
        from PIL import Image as PILImage
        import torch.nn.functional as F

        image_np = np.array(PILImage.open(save_path).convert("RGB"), dtype=np.uint8)
        H, W, _  = image_np.shape

        model    = STATE["model"]
        device   = STATE["device"]
        transform = STATE["transform"]
        sw_engine = STATE["sw_engine"]

        t0 = time.time()
        model.eval()
        with torch.no_grad():
            if use_sw or min(H, W) > 768:
                pred_mask = sw_engine.predict(image_np)
                prob_map  = sw_engine.predict_proba(image_np)
            else:
                aug    = transform(image=image_np)
                tensor = aug["image"].unsqueeze(0).to(device)

                if use_tta:
                    probs    = tta_predict(model, tensor, num_augments=8)
                    prob_map = probs[0].cpu().numpy()
                else:
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                        logits = model(tensor)
                    probs    = F.softmax(logits, dim=1)
                    prob_map = probs[0].cpu().numpy()

                pred_mask = prob_map.argmax(axis=0)

                if pred_mask.shape != (H, W):
                    t = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float()
                    t = F.interpolate(t, size=(H, W), mode="nearest")
                    pred_mask = t[0, 0].numpy().astype(np.int64)

        elapsed = time.time() - t0

        # ── Save result images ─────────────────────────────────────────────────
        out_dir = RESULTS_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        grid_path = str(out_dir / "grid.png")
        heat_path = str(out_dir / "heatmap.png")
        npy_path  = str(out_dir / "label.npy")

        save_prediction_grid(
            image_np, pred_mask, pred_mask,
            grid_path,
            title=f"Prediction — {file.filename}",
        )
        save_confidence_heatmap(prob_map, heat_path)
        np.save(npy_path, pred_mask)

        # ── Compute class stats ────────────────────────────────────────────────
        num_cls = STATE["num_classes"]
        total_px = pred_mask.size
        class_stats = []
        for i in range(num_cls):
            count = int((pred_mask == i).sum())
            class_stats.append({
                "id": i,
                "name": CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}",
                "color": CLASS_COLORS[i].tolist(),
                "pixels": count,
                "percent": round(count / total_px * 100, 2),
            })
        # Sort by pixel count desc
        class_stats.sort(key=lambda x: x["pixels"], reverse=True)

        return jsonify({
            "job_id": job_id,
            "filename": file.filename,
            "image_size": [W, H],
            "inference_time_s": round(elapsed, 2),
            "used_tta": use_tta,
            "used_sliding_window": use_sw or min(H, W) > 768,
            "grid_url": f"/api/results/{job_id}/grid.png",
            "heatmap_url": f"/api/results/{job_id}/heatmap.png",
            "class_stats": class_stats,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Inference failed: {str(e)}"}), 500


@app.route("/api/results/<job_id>/<filename>")
def api_results(job_id, filename):
    result_dir = RESULTS_DIR / job_id
    if not result_dir.exists():
        abort(404)
    return send_from_directory(str(result_dir), filename)


@app.route("/api/load_checkpoint", methods=["POST"])
def api_load_checkpoint():
    """Dynamically load a checkpoint at runtime."""
    data = request.get_json()
    checkpoint = data.get("checkpoint", "").strip()
    config     = data.get("config", "configs/segformer_b2.yaml").strip()

    if not checkpoint:
        return jsonify({"error": "No checkpoint path provided"}), 400
    if not Path(checkpoint).exists():
        return jsonify({"error": f"Checkpoint not found: {checkpoint}"}), 404

    load_model(checkpoint, config)
    return jsonify({
        "loaded": STATE["loaded"],
        "error": STATE["error"],
        "model_name": STATE["model_name"],
        "device": str(STATE["device"]) if STATE["device"] else "—",
    })


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Satellite Segmentation — Web UI")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--config", type=str, default="configs/segformer_b2.yaml",
                        help="Path to model config YAML")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.checkpoint:
        print(f"[→] Loading model from: {args.checkpoint}")
        load_model(args.checkpoint, args.config)
    else:
        print("[!] No --checkpoint provided. You can load one via the UI.")

    print(f"\n{'='*55}")
    print(f"  🛸 SatSeg AI — Web UI")
    print(f"  → http://{args.host}:{args.port}")
    print(f"{'='*55}\n")

    app.run(host=args.host, port=args.port, debug=args.debug)
