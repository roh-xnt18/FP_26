"""
DataModule: builds train/val/test DataLoaders from the tiled dataset.
Handles class-weight computation and weighted random sampling.
"""
import torch
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler
from typing import Optional, Tuple
from omegaconf import DictConfig

from .dataset import SatelliteDataset
from .transforms import get_train_transforms, get_val_transforms


class SatelliteDataModule:
    """
    Manages data splits, DataLoaders, and class weights.

    Tile split (default):
        Train : Tiles 1-6   (54 images, 75 %)
        Val   : Tile 7      ( 9 images, 12.5 %)
        Test  : Tile 8      ( 9 images, 12.5 %)
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.data_cfg = cfg.data
        self.aug_cfg  = cfg.augmentation

        # Resolve paths
        self.dataset_path    = self.data_cfg.dataset_path
        self.color_map_path  = self.data_cfg.color_map_path
        self.image_size      = self.data_cfg.image_size
        self.num_workers     = self.data_cfg.num_workers
        self.pin_memory      = self.data_cfg.pin_memory

        self._train_ds: Optional[SatelliteDataset] = None
        self._val_ds:   Optional[SatelliteDataset] = None
        self._test_ds:  Optional[SatelliteDataset] = None
        self.class_weights: Optional[torch.Tensor] = None

    def setup(self) -> None:
        """Instantiate all three dataset splits."""
        train_tf = get_train_transforms(self.image_size)
        val_tf   = get_val_transforms(self.image_size)

        self._train_ds = SatelliteDataset(
            dataset_path=self.dataset_path,
            tile_indices=list(self.data_cfg.train_tiles),
            transform=train_tf,
            color_map_path=self.color_map_path,
        )
        self._val_ds = SatelliteDataset(
            dataset_path=self.dataset_path,
            tile_indices=list(self.data_cfg.val_tiles),
            transform=val_tf,
            color_map_path=self.color_map_path,
            return_path=True,
        )
        self._test_ds = SatelliteDataset(
            dataset_path=self.dataset_path,
            tile_indices=list(self.data_cfg.test_tiles),
            transform=val_tf,
            color_map_path=self.color_map_path,
            return_path=True,
        )
        # Compute class weights from training set for imbalanced loss
        self.class_weights = self._compute_class_weights()

    def _compute_class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights from the training split."""
        num_cls = self.data_cfg.num_classes
        counts  = self._train_ds.get_label_counts(num_cls)
        c = np.array([counts.get(i, 1) for i in range(num_cls)], dtype=np.float64)
        w = 1.0 / (c + 1e-8)
        w = w / w.sum() * num_cls
        return torch.tensor(w, dtype=torch.float32)

    def _make_sampler(self) -> WeightedRandomSampler:
        """Per-sample weights based on dominant class in each image."""
        sample_weights = []
        class_w = self.class_weights.numpy()
        for _, mask_path in self._train_ds.samples:
            import numpy as np
            from PIL import Image
            mask = np.array(Image.open(mask_path).convert("RGB"), dtype=np.uint8)
            label = self._train_ds.color_mapper.rgb_to_label(mask)
            valid = label[label < len(class_w)]
            if len(valid) == 0:
                sample_weights.append(1.0)
            else:
                sample_weights.append(float(class_w[valid].mean()))
        return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    def train_dataloader(self) -> DataLoader:
        sampler = self._make_sampler()
        return DataLoader(
            self._train_ds,
            batch_size=self.cfg.training.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self._val_ds,
            batch_size=self.cfg.inference.batch_size,
            shuffle=False,
            num_workers=0,          # avoid Windows multiprocessing deadlock
            pin_memory=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self._test_ds,
            batch_size=self.cfg.inference.batch_size,
            shuffle=False,
            num_workers=0,          # avoid Windows multiprocessing deadlock
            pin_memory=False,
        )

    @property
    def train_dataset(self) -> SatelliteDataset:
        return self._train_ds

    @property
    def val_dataset(self) -> SatelliteDataset:
        return self._val_ds

    @property
    def test_dataset(self) -> SatelliteDataset:
        return self._test_ds
