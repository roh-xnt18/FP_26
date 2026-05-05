"""
SegFormer-B2 wrapper using HuggingFace Transformers.
Primary model for this project — transformer encoder + MLP decoder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerConfig,
)
from typing import Optional


class SegFormerSatellite(nn.Module):
    """
    SegFormer (MiT-B2) fine-tuned for satellite image segmentation.

    Architecture:
        Encoder : Mix Transformer (MiT-B2) — hierarchical ViT
        Decoder : All-MLP decoder head (256 hidden dims)
        Output  : logits at H×W (bilinear upsampled from H/4×W/4)
    """

    ENCODER_MAP = {
        "mit_b0": "nvidia/mit-b0",
        "mit_b1": "nvidia/mit-b1",
        "mit_b2": "nvidia/mit-b2",
        "mit_b3": "nvidia/mit-b3",
        "mit_b4": "nvidia/mit-b4",
        "mit_b5": "nvidia/mit-b5",
    }

    def __init__(
        self,
        num_classes:        int   = 6,
        encoder:            str   = "nvidia/mit-b2",
        decoder_hidden_size:int   = 256,
        pretrained:         bool  = True,
        dropout:            float = 0.1,
        ignore_index:       int   = 255,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.ignore_index = ignore_index

        # Resolve encoder string
        encoder_id = self.ENCODER_MAP.get(encoder, encoder)

        id2label = {i: f"class_{i}" for i in range(num_classes)}
        label2id = {v: k for k, v in id2label.items()}

        if pretrained:
            self.backbone = SegformerForSemanticSegmentation.from_pretrained(
                encoder_id,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
        else:
            config = SegformerConfig.from_pretrained(encoder_id)
            config.num_labels = num_classes
            config.id2label   = id2label
            config.label2id   = label2id
            self.backbone = SegformerForSemanticSegmentation(config)

        self.dropout = nn.Dropout2d(dropout)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: B × 3 × H × W  float32  (ImageNet-normalized)
        Returns:
            logits: B × num_classes × H × W  float32
        """
        outputs = self.backbone(pixel_values=images)
        # outputs.logits is B × C × H/4 × W/4
        logits = outputs.logits
        logits = self.dropout(logits)
        # Upsample to input resolution
        logits = F.interpolate(
            logits,
            size=images.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        return logits

    def get_attention_maps(self, images: torch.Tensor) -> list:
        """Extract attention maps from transformer encoder for visualization."""
        with torch.no_grad():
            outputs = self.backbone(
                pixel_values=images,
                output_attentions=True,
            )
        return outputs.attentions if hasattr(outputs, "attentions") else []
