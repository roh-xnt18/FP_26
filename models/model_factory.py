"""
Model factory — create any supported model from config.
"""
import torch.nn as nn
from omegaconf import DictConfig
from .segformer import SegFormerSatellite
from .deeplabv3plus import DeepLabV3PlusSatellite
from .unet_pp import UNetPlusPlusSatellite


SUPPORTED_MODELS = {
    "segformer":     SegFormerSatellite,
    "deeplabv3plus": DeepLabV3PlusSatellite,
    "unet_pp":       UNetPlusPlusSatellite,
}


def create_model(cfg: DictConfig) -> nn.Module:
    """
    Instantiate a segmentation model from an OmegaConf config.

    Config keys used:
        model.name        : "segformer" | "deeplabv3plus" | "unet_pp"
        model.num_classes : int
        model.pretrained  : bool
        model.encoder     : str  (model-specific)
        model.dropout     : float

    Returns:
        nn.Module — model ready for training/inference
    """
    model_cfg  = cfg.model
    model_name = model_cfg.name.lower()

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Supported: {list(SUPPORTED_MODELS.keys())}"
        )

    num_classes = model_cfg.get("num_classes", cfg.data.num_classes)
    pretrained  = model_cfg.get("pretrained", True)
    dropout     = model_cfg.get("dropout", 0.1)

    if model_name == "segformer":
        model = SegFormerSatellite(
            num_classes=num_classes,
            encoder=model_cfg.get("encoder", "nvidia/mit-b2"),
            decoder_hidden_size=model_cfg.get("decoder_hidden_size", 256),
            pretrained=pretrained,
            dropout=dropout,
        )

    elif model_name == "deeplabv3plus":
        model = DeepLabV3PlusSatellite(
            num_classes=num_classes,
            encoder=model_cfg.get("encoder", "efficientnet-b4"),
            encoder_weights="imagenet" if pretrained else None,
            decoder_channels=model_cfg.get("decoder_channels", 256),
            dropout=dropout,
        )

    elif model_name == "unet_pp":
        decoder_ch = tuple(model_cfg.get("decoder_channels", [256, 128, 64, 32, 16]))
        model = UNetPlusPlusSatellite(
            num_classes=num_classes,
            encoder=model_cfg.get("encoder", "resnet34"),
            encoder_weights="imagenet" if pretrained else None,
            decoder_channels=decoder_ch,
            dropout=dropout,
            use_attention=model_cfg.get("use_attention", True),
        )

    return model


def list_models() -> list:
    return list(SUPPORTED_MODELS.keys())
