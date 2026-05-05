"""
Albumentations-based augmentation pipelines for train / val / test.
Updated for Albumentations v1.4+ API.
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ImageNet statistics (used for pretrained encoder normalization)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = 512,
                          mean: tuple = IMAGENET_MEAN,
                          std:  tuple = IMAGENET_STD) -> A.Compose:
    """Heavy augmentation pipeline for training."""
    return A.Compose([
        # Spatial
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0),
        A.RandomCrop(height=image_size, width=image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=(-15, 15), p=0.4),
        A.ElasticTransform(alpha=120, sigma=6, p=0.3),
        # Pixel / colour
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.4),
        A.GaussNoise(p=0.3),
        A.Blur(blur_limit=3, p=0.2),
        A.CLAHE(clip_limit=4.0, p=0.3),
        # Dropout
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(16, 32),
                         hole_width_range=(16, 32), p=0.2),
        # Normalize + tensor
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 512,
                        mean: tuple = IMAGENET_MEAN,
                        std:  tuple = IMAGENET_STD) -> A.Compose:
    """Light pipeline for validation and test."""
    return A.Compose([
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0),
        A.CenterCrop(height=image_size, width=image_size),
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_inference_transforms(mean: tuple = IMAGENET_MEAN,
                              std:  tuple = IMAGENET_STD) -> A.Compose:
    """Normalize + tensor only for sliding-window inference."""
    return A.Compose([
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ])


def get_tta_transforms(image_size: int = 512,
                        mean: tuple = IMAGENET_MEAN,
                        std:  tuple = IMAGENET_STD) -> list:
    """Return 8 TTA transforms (D4 group)."""
    base = [
        A.Normalize(mean=mean, std=std, max_pixel_value=255.0),
        ToTensorV2(),
    ]
    augments = [
        [],
        [A.HorizontalFlip(p=1.0)],
        [A.VerticalFlip(p=1.0)],
        [A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)],
        [A.Rotate(limit=(90, 90), p=1.0)],
        [A.Rotate(limit=(90, 90), p=1.0), A.HorizontalFlip(p=1.0)],
        [A.Rotate(limit=(180, 180), p=1.0)],
        [A.Rotate(limit=(270, 270), p=1.0)],
    ]
    return [A.Compose(aug + base) for aug in augments]
