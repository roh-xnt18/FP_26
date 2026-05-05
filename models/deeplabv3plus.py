"""
DeepLabV3+ with EfficientNet-B4 encoder via segmentation_models_pytorch.
Includes CBAM attention + boundary refinement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from .modules.attention import CBAM
from .modules.boundary import BoundaryRefinementModule


class DeepLabV3PlusSatellite(nn.Module):
    """
    DeepLabV3+ with:
        - EfficientNet-B4 encoder (ImageNet pretrained)
        - ASPP decoder
        - CBAM attention on decoder features
        - Boundary refinement head
    """

    def __init__(
        self,
        num_classes:      int   = 6,
        encoder:          str   = "efficientnet-b4",
        encoder_weights:  str   = "imagenet",
        decoder_channels: int   = 256,
        in_channels:      int   = 3,
        dropout:          float = 0.1,
        use_boundary:     bool  = True,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.use_boundary = use_boundary

        self.backbone = smp.DeepLabV3Plus(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
        )

        # CBAM on decoder output features (before final classifier)
        self.cbam = CBAM(channels=decoder_channels)

        # Replace the final segmentation head to add CBAM in pipeline
        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
            self.cbam,
            nn.Dropout2d(dropout),
            nn.Conv2d(decoder_channels, num_classes, 1),
        )

        if use_boundary:
            self.boundary = BoundaryRefinementModule(
                num_classes=num_classes,
                in_channels=decoder_channels,
            )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: B × 3 × H × W
        Returns:
            logits: B × num_classes × H × W
        """
        features = self.backbone.encoder(images)
        decoder_out = self.backbone.decoder(*features)          # B × 256 × H/4 × W/4

        logits = self.seg_head(decoder_out)
        logits = F.interpolate(logits, size=images.shape[2:],
                               mode="bilinear", align_corners=False)

        if self.use_boundary and self.training:
            decoder_up = F.interpolate(decoder_out, size=images.shape[2:],
                                       mode="bilinear", align_corners=False)
            logits = self.boundary(logits, decoder_up)

        return logits
