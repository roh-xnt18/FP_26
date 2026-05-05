"""
ONNX export for production deployment.
"""
import torch
from pathlib import Path


def export_onnx(
    model:       torch.nn.Module,
    output_path: str,
    image_size:  int = 512,
    opset:       int = 17,
    dynamic:     bool = True,
) -> str:
    """
    Export model to ONNX.

    Args:
        model:       trained model (eval mode)
        output_path: where to save the .onnx file
        image_size:  spatial dimension of input
        opset:       ONNX opset version
        dynamic:     enable dynamic batch size + spatial dims
    Returns:
        path to saved .onnx file
    """
    model.eval()
    device = next(model.parameters()).device
    dummy  = torch.randn(1, 3, image_size, image_size, device=device)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {
            "input":  {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        }

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            output_path,
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
        )

    size_mb = Path(output_path).stat().st_size / 1024 / 1024
    print(f"ONNX model saved: {output_path} ({size_mb:.1f} MB)")
    return output_path


def verify_onnx(model_path: str, image_size: int = 512) -> bool:
    """Verify the exported ONNX model with onnxruntime."""
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        dummy = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
        out   = sess.run(None, {"input": dummy})
        print(f"ONNX verification passed. Output shape: {out[0].shape}")
        return True
    except ImportError:
        print("onnxruntime not installed — skipping verification.")
        return False
    except Exception as e:
        print(f"ONNX verification failed: {e}")
        return False
