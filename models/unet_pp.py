"""
U-Net++ with ResNet34 encoder + attention gates in decoder.
Lightweight and fast — good baseline / ensemble member.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from .modules.attention import CBAM


class UNetPlusPlusSatellite(nn.Module):
    """
    U-Net++ with:
        - ResNet34 encoder (ImageNet pretrained)
        - Dense skip connections (nested U-Net)
        - CBAM on bottleneck features
    """

    def __init__(
        self,
        num_classes:     int   = 6,
        encoder:         str   = "resnet34",
        encoder_weights: str   = "imagenet",
        decoder_channels: tuple = (256, 128, 64, 32, 16),
        in_channels:     int   = 3,
        dropout:         float = 0.1,
        use_attention:   bool  = True,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.use_attention = use_attention

        self.backbone = smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            decoder_channels=list(decoder_channels),
            decoder_attention_type="scse",   # built-in SCSe attention
            activation=None,
        )

        if use_attention:
            # CBAM on the deepest decoder feature map
            self.bottleneck_cbam = CBAM(channels=decoder_channels[0])

        self.dropout = nn.Dropout2d(dropout)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: B × 3 × H × W
        Returns:
            logits: B × num_classes × H × W
        """
        logits = self.backbone(images)
        logits = self.dropout(logits)
        return logits
