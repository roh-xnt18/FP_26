# Satellite Image Segmentation AI System

> **Production-grade semantic segmentation for satellite & aerial imagery**
> PyTorch 2.10 · CUDA 12.8 · RTX 4060 · SegFormer-B2 + DeepLabV3+ + U-Net++

---

## Project Structure

```
PROJECT FINAL/
├── configs/              # YAML configs (base, segformer, deeplabv3+, unet++)
│   └── color_map.json    # RGB mask color → class ID mapping
├── data/                 # Dataset, transforms, datamodule
├── models/               # 3 architectures + attention/boundary/fusion modules
├── losses/               # Dice + Focal + IoU + Combined CE loss
├── training/             # Trainer, EarlyStopping, LR schedulers
├── inference/            # Sliding-window, TTA, ONNX export
├── evaluation/           # mIoU, Dice, confusion matrix, visualizer
├── utils/                # Logger, checkpoint manager, helpers
├── train.py              # Training entrypoint
├── evaluate.py           # Evaluation entrypoint
└── predict.py            # Inference entrypoint
```

---

## Quick Start

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Train (SegFormer-B2 — recommended)
```bash
python train.py --config configs/segformer_b2.yaml
```

### 3. Train other architectures
```bash
python train.py --config configs/deeplabv3plus.yaml
python train.py --config configs/unet_pp.yaml
```

### 4. Override config params from CLI
```bash
python train.py --config configs/segformer_b2.yaml training.epochs=50 training.batch_size=2
```

### 5. Dry-run (validate pipeline, 1 epoch)
```bash
python train.py --dry_run
```

### 6. Evaluate
```bash
python evaluate.py --config configs/segformer_b2.yaml \
    --checkpoint outputs/checkpoints/best_model.pth

# With Test-Time Augmentation (TTA)
python evaluate.py --checkpoint outputs/checkpoints/best_model.pth --tta
```

### 7. Predict on new images
```bash
# Single image
python predict.py --image path/to/image.jpg \
    --checkpoint outputs/checkpoints/best_model.pth

# Entire folder + sliding window for large images
python predict.py --image path/to/folder/ \
    --checkpoint outputs/checkpoints/best_model.pth \
    --sliding_window --tta

# Export to ONNX
python predict.py --image img.jpg --checkpoint best.pth --export_onnx
```

---

## Dataset

| Property | Value |
|---|---|
| Tiles | 8 (Tile 1–8) |
| Image–Mask Pairs | 72 total |
| Train Split | Tiles 1–6 (54 images) |
| Val Split | Tile 7 (9 images) |
| Test Split | Tile 8 (9 images) |

### Semantic Classes

| ID | Class | Mask Color |
|---|---|---|
| 0 | Water | (132, 41, 246) |
| 1 | Land (unpaved) | (226, 169, 41) |
| 2 | Road | (60, 16, 152) |
| 3 | Building | (254, 221, 58) |
| 4 | Vegetation | (110, 193, 228) |
| 5 | Unlabeled | (155, 155, 155) |

> Edit `configs/color_map.json` to update this mapping.

---

## Models

| Model | Encoder | Params | Notes |
|---|---|---|---|
| **SegFormer-B2** *(primary)* | MiT-B2 | ~25M | Transformer encoder, best accuracy |
| **DeepLabV3+** | EfficientNet-B4 | ~20M | ASPP + CBAM + boundary refinement |
| **U-Net++** | ResNet34 | ~24M | Dense skip connections, SCSe attention |

---

## Loss Function

```
L = 0.3 × CrossEntropy + 0.3 × Dice + 0.2 × Focal + 0.2 × IoU
```
- Class-weighted for imbalanced data (~52% dominant class)
- `ignore_index=255` for unlabeled/background pixels

---

## Training Features

| Feature | Status |
|---|---|
| Mixed Precision (AMP) | ✅ |
| Gradient Accumulation | ✅ (×4 steps) |
| Gradient Clipping | ✅ |
| EarlyStopping | ✅ (patience=20) |
| Top-K Checkpointing | ✅ (K=3) |
| CosineAnnealingWarmRestarts | ✅ |
| Warmup LR | ✅ (5 epochs) |
| Weighted Random Sampler | ✅ |
| WandB Logging | Optional |

---

## Inference Features

| Feature | Command Flag |
|---|---|
| Sliding Window (Gaussian blending) | `--sliding_window` |
| 8-fold TTA (D4 group) | `--tta` |
| ONNX Export | `--export_onnx` |

---

## Outputs

```
outputs/
├── checkpoints/
│   ├── best_model.pth
│   └── epoch_XXXX_miou_0.XXXX.pth
├── logs/
│   └── train_TIMESTAMP.log
├── predictions/
│   ├── <stem>_result.png       # 3-panel: image | GT | prediction
│   ├── <stem>_confidence.png   # per-class softmax heatmaps
│   └── <stem>_label.npy        # raw integer label map
└── eval_results/
    ├── confusion_matrix.png
    ├── <stem>_pred.png
    ├── <stem>_conf.png
    └── <stem>_error.png
```

---

## Target Metrics (after full training)

| Metric | Target |
|---|---|
| mIoU | ≥ 0.70 |
| Mean Dice | ≥ 0.80 |
| Pixel Accuracy | ≥ 0.90 |

---

## Advanced Features

- **Pseudo-labeling**: run `predict.py` on unlabeled tiles → add high-confidence predictions back to training data
- **Ensemble**: run all 3 models with `--tta`, average probability maps
- **Semi-supervised**: use Tile 7+8 as unlabeled pool, generate pseudo-labels, retrain
