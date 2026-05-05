"""
Boundary refinement module: sharpens class edges using learned edge features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryRefinementModule(nn.Module):
    """
    Learns to refine segmentation boundaries.
    Takes main logits + edge features, outputs refined logits.
    """

    def __init__(self, num_classes: int, in_channels: int = 256):
        super().__init__()
        self.num_classes = num_classes

        # Laplacian edge detector (fixed, non-trainable)
        lap_kernel = torch.tensor(
            [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("laplacian", lap_kernel)

        # Learnable edge branch
        self.edge_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid(),
        )

        # Refinement head
        self.refine = nn.Sequential(
            nn.Conv2d(num_classes + 1, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )

    def _get_edges(self, x: torch.Tensor) -> torch.Tensor:
        """Detect edges using grayscale Laplacian."""
        gray = x.mean(dim=1, keepdim=True)                     # B×1×H×W
        edges = F.conv2d(gray, self.laplacian, padding=1)      # B×1×H×W
        edges = torch.clamp(edges.abs(), 0, 1)
        return edges

    def forward(self, logits: torch.Tensor,
                features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:   B × num_classes × H × W
            features: B × in_channels × H × W
        Returns:
            refined:  B × num_classes × H × W
        """
        # Edge mask from features
        edge_mask = self.edge_conv(features)                    # B×1×H×W
        if edge_mask.shape[2:] != logits.shape[2:]:
            edge_mask = F.interpolate(edge_mask, size=logits.shape[2:],
                                      mode="bilinear", align_corners=False)

        combined = torch.cat([logits, edge_mask], dim=1)       # B×(C+1)×H×W
        refined  = self.refine(combined)                        # B×C×H×W
        return logits + refined                                 # residual
