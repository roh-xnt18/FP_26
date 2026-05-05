"""
Patch-based sliding window inference for arbitrarily large satellite images.
Uses Gaussian weight blending to eliminate tile boundary artifacts.
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


def _gaussian_kernel(size: int, sigma: float = 0.5) -> np.ndarray:
    """Create a 2-D Gaussian weight map for one patch."""
    ax  = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    return kernel.astype(np.float32)


class SlidingWindowInference:
    """
    Run inference on a large image by processing overlapping patches,
    then blending predictions with Gaussian weights.
    """

    def __init__(
        self,
        model:        torch.nn.Module,
        num_classes:  int,
        patch_size:   int = 512,
        overlap:      float = 0.5,
        transform=None,
        device:       Optional[torch.device] = None,
        use_amp:      bool = True,
    ):
        self.model       = model
        self.num_classes = num_classes
        self.patch_size  = patch_size
        self.step        = int(patch_size * (1 - overlap))
        self.transform   = transform
        self.device      = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_amp     = use_amp
        self.kernel      = _gaussian_kernel(patch_size)    # H × W float32

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Args:
            image: H × W × 3  uint8  numpy array
        Returns:
            pred_mask: H × W  int64  numpy array (class indices)
        """
        H, W, _ = image.shape
        ph, pw   = self.patch_size, self.patch_size

        prob_map = np.zeros((self.num_classes, H, W), dtype=np.float32)
        weight_map = np.zeros((H, W), dtype=np.float32)

        ys = list(range(0, H - ph, self.step)) + [H - ph]
        xs = list(range(0, W - pw, self.step)) + [W - pw]
        ys = [max(0, min(y, H - ph)) for y in ys]
        xs = [max(0, min(x, W - pw)) for x in xs]

        for y in ys:
            for x in xs:
                patch = image[y:y+ph, x:x+pw]

                if self.transform:
                    aug   = self.transform(image=patch)
                    tensor = aug["image"].unsqueeze(0).to(self.device)
                else:
                    tensor = torch.from_numpy(
                        patch.transpose(2, 0, 1).astype(np.float32) / 255.0
                    ).unsqueeze(0).to(self.device)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(tensor)           # 1 × C × ph × pw

                if logits.shape[2:] != (ph, pw):
                    logits = F.interpolate(logits, size=(ph, pw),
                                           mode="bilinear", align_corners=False)

                probs = F.softmax(logits, dim=1)[0].cpu().numpy()  # C × ph × pw
                prob_map[:, y:y+ph, x:x+pw] += probs * self.kernel
                weight_map[y:y+ph, x:x+pw]  += self.kernel

        # Normalise by accumulated weights
        weight_map = np.maximum(weight_map, 1e-8)
        prob_map  /= weight_map[np.newaxis]

        return np.argmax(prob_map, axis=0).astype(np.int64)

    @torch.no_grad()
    def predict_proba(self, image: np.ndarray) -> np.ndarray:
        """Return soft probability map (C × H × W) instead of argmax."""
        H, W, _ = image.shape
        ph, pw   = self.patch_size, self.patch_size
        prob_map   = np.zeros((self.num_classes, H, W), dtype=np.float32)
        weight_map = np.zeros((H, W),                   dtype=np.float32)

        ys = [max(0, min(y, H-ph)) for y in list(range(0, H-ph, self.step))+[H-ph]]
        xs = [max(0, min(x, W-pw)) for x in list(range(0, W-pw, self.step))+[W-pw]]

        for y in ys:
            for x in xs:
                patch = image[y:y+ph, x:x+pw]
                if self.transform:
                    tensor = self.transform(image=patch)["image"].unsqueeze(0).to(self.device)
                else:
                    tensor = torch.from_numpy(
                        patch.transpose(2,0,1).astype(np.float32)/255.0
                    ).unsqueeze(0).to(self.device)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(tensor)

                if logits.shape[2:] != (ph, pw):
                    logits = F.interpolate(logits, size=(ph,pw), mode="bilinear", align_corners=False)

                probs = F.softmax(logits, dim=1)[0].cpu().numpy()
                prob_map[:, y:y+ph, x:x+pw] += probs * self.kernel
                weight_map[y:y+ph, x:x+pw]  += self.kernel

        prob_map /= np.maximum(weight_map, 1e-8)
        return prob_map
