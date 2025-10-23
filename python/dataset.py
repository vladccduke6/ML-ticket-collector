"""Dataset utilities for training and evaluation pipelines.

This module prepares TensorFlow datasets from the raw ticket imagery and
structured labels stored in ``data/labels.csv``. It is responsible for
joining image paths, optional mask channels, applying albumentations-based
augmentations, and emitting normalized 4-channel tensors that stay in sync
with the Flutter-side preprocessing implementation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder

from . import config as cfg
from .constants import DEFAULT_IMAGE_SPEC, LABEL_COLUMNS

LOGGER = logging.getLogger(__name__)


@dataclass
class DatasetSplits:
    """TensorFlow dataset splits along with their supporting metadata."""

    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset
    encoders: Dict[str, LabelEncoder]
    dataframes: Dict[str, pd.DataFrame]

    def cardinalities(self) -> Dict[str, int]:
        return {name: len(df) for name, df in self.dataframes.items()}


class TicketDatasetBuilder:
    """Builds tf.data pipelines for the ticket extraction task."""

    def __init__(
        self,
        data_dir: Path,
        augmentation_config: Optional[cfg.AugmentationConfig] = None,
        image_spec=DEFAULT_IMAGE_SPEC,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.augmentation_config = augmentation_config or cfg.AugmentationConfig()
        self.image_spec = image_spec
        self.seed = seed
        self._augmenter: Optional[A.ReplayCompose] = self._build_augmenter()
        self._augment_log_cap = 25  # limit verbose per-sample logging

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build(
        self,
        batch_size: int = 16,
        encoders: Optional[Dict[str, LabelEncoder]] = None,
    ) -> DatasetSplits:
        labels_df = self._load_labels()
        if encoders is None:
            encoders = self._fit_label_encoders(labels_df)
        encoded_df = self._encode_dataframe(labels_df, encoders)
        splits = self._split_dataframe(encoded_df)

        train_ds = self._make_dataset(splits["train"], batch_size, shuffle=True, augment=True)
        val_ds = self._make_dataset(splits["val"], batch_size, shuffle=False, augment=False)
        test_ds = self._make_dataset(splits["test"], batch_size, shuffle=False, augment=False)

        LOGGER.info(
            "Dataset prepared with %s examples (train=%s, val=%s, test=%s)",
            len(encoded_df),
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )

        return DatasetSplits(
            train=train_ds,
            val=val_ds,
            test=test_ds,
            encoders=encoders,
            dataframes=splits,
        )

    def export_label_metadata(self, encoders: Dict[str, LabelEncoder]) -> Dict[str, List[str]]:
        """Expose an ordered class list for each label field."""

        metadata: Dict[str, List[str]] = {}
        for column, encoder in encoders.items():
            classes = encoder.classes_.tolist()
            metadata[column] = [str(cls) for cls in classes]
        return metadata

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _load_labels(self) -> pd.DataFrame:
        labels_path = self.data_dir / "labels.csv"
        if not labels_path.exists():
            raise FileNotFoundError(f"Could not find labels.csv under {self.data_dir}")

        df = pd.read_csv(labels_path)
        missing_cols = [col for col in LABEL_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"labels.csv missing required columns: {missing_cols}")

        df["filename"] = df["filename"].astype(str)
        df["image_path"] = df["filename"].apply(self._resolve_image_path)
        df["mask_path"] = df["image_path"].apply(self._infer_mask_path)
        return df

    def _resolve_image_path(self, filename: str) -> str:
        images_root = self.data_dir / "images"
        candidate = images_root / filename
        if candidate.exists():
            return str(candidate)

        matches = list(images_root.rglob(filename))
        if matches:
            return str(matches[0])

        raise FileNotFoundError(f"Image file not found under {images_root}: {filename}")

    def _infer_mask_path(self, image_path: str) -> str:
        path = Path(image_path)
        mask_path = path.with_name(f"{path.stem}_mask{path.suffix}")
        return str(mask_path) if mask_path.exists() else ""

    def _fit_label_encoders(self, df: pd.DataFrame) -> Dict[str, LabelEncoder]:
        encoders: Dict[str, LabelEncoder] = {}
        for column in LABEL_COLUMNS:
            encoder = LabelEncoder()
            encoder.fit(df[column].astype(str))
            encoders[column] = encoder
            LOGGER.info("%s classes for %s", len(encoder.classes_), column)
        return encoders

    def _encode_dataframe(self, df: pd.DataFrame, encoders: Dict[str, LabelEncoder]) -> pd.DataFrame:
        encoded = df.copy()
        for column, encoder in encoders.items():
            encoded[f"{column}_encoded"] = encoder.transform(encoded[column].astype(str))
        return encoded

    def _split_dataframe(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(len(df))

        train_cut = int(len(df) * 0.8)
        val_cut = train_cut + int(len(df) * 0.1)

        train_idx = indices[:train_cut]
        val_idx = indices[train_cut:val_cut]
        test_idx = indices[val_cut:]

        return {
            "train": df.iloc[train_idx].reset_index(drop=True),
            "val": df.iloc[val_idx].reset_index(drop=True),
            "test": df.iloc[test_idx].reset_index(drop=True),
        }

    def _make_dataset(
        self,
        df: pd.DataFrame,
        batch_size: int,
        shuffle: bool,
        augment: bool,
    ) -> tf.data.Dataset:
        sample_dict = {
            "image_path": df["image_path"].tolist(),
            "mask_path": df["mask_path"].tolist(),
        }
        for column in LABEL_COLUMNS:
            sample_dict[column] = df[f"{column}_encoded"].to_numpy(dtype=np.int32)

        ds = tf.data.Dataset.from_tensor_slices(sample_dict)
        if shuffle:
            ds = ds.shuffle(buffer_size=len(df), seed=self.seed, reshuffle_each_iteration=True)

        ds = ds.map(
            lambda sample: self._map_sample(sample, augment=augment),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        ds = ds.batch(batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def _map_sample(self, sample: Dict[str, tf.Tensor], augment: bool) -> Tuple[tf.Tensor, Dict[str, tf.Tensor]]:
        image = tf.py_function(
            func=self._load_and_process_image,
            inp=[sample["image_path"], sample["mask_path"], tf.constant(augment)],
            Tout=tf.float32,
        )
        image.set_shape((*self.image_spec.size, self.image_spec.channels))

        labels = {field: tf.cast(sample[field], tf.int32) for field in LABEL_COLUMNS}
        return image, labels

    def _load_and_process_image(
        self,
        image_path_tensor: tf.Tensor,
        mask_path_tensor: tf.Tensor,
        augment_tensor: tf.Tensor,
    ) -> np.ndarray:
        image_path = image_path_tensor.numpy().decode("utf-8")
        mask_path = mask_path_tensor.numpy().decode("utf-8")
        augment = bool(augment_tensor.numpy())

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = self._load_mask(mask_path, image.shape[:2])

        image = cv2.resize(image, self.image_spec.size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, self.image_spec.size, interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        mask = (mask.astype(np.float32) / 255.0)

        combined = np.concatenate([image, mask[..., None]], axis=-1)

        if augment and self._augmenter is not None:
            combined = self._apply_augmentations(combined)

        normalized = self._normalize(combined)
        return normalized.astype(np.float32)

    def _load_mask(self, mask_path: str, image_hw: Tuple[int, int]) -> np.ndarray:
        if mask_path and Path(mask_path).exists():
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                LOGGER.warning("Mask at %s could not be read; falling back to ones", mask_path)
                mask = np.ones(image_hw, dtype=np.uint8) * 255
        else:
            mask = np.ones(image_hw, dtype=np.uint8) * 255
        return mask

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        mean = np.array(self.image_spec.mean, dtype=np.float32)
        std = np.array(self.image_spec.std, dtype=np.float32)
        return (image - mean) / std

    def _build_augmenter(self) -> Optional[A.ReplayCompose]:
        if not self.augmentation_config.enable_augmentations:
            return None

        LOGGER.info("Augmentations enabled: rotation=±%s°, blur<=%s, skew<=%s",
                    self.augmentation_config.rotation_degrees,
                    self.augmentation_config.blur_limit,
                    self.augmentation_config.skew_limit)

        return A.ReplayCompose(
            [
                A.ShiftScaleRotate(
                    shift_limit=0.02,
                    scale_limit=0.05,
                    rotate_limit=self.augmentation_config.rotation_degrees,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.9,
                ),
                A.MotionBlur(blur_limit=int(self.augmentation_config.blur_limit), p=0.3),
                A.Affine(shear=self.augmentation_config.skew_limit, mode=cv2.BORDER_REFLECT_101, p=0.5),
            ],
            p=1.0,
        )

    def _apply_augmentations(self, image: np.ndarray) -> np.ndarray:
        assert self._augmenter is not None
        augmented = self._augmenter(image=image)
        replay = augmented.get("replay")
        if replay and self._augment_log_cap > 0:
            self._log_augmentations(replay)
        return augmented["image"].astype(np.float32)

    def _log_augmentations(self, replay: Dict[str, object]) -> None:
        self._augment_log_cap -= 1
        try:
            compact = json.dumps(replay.get("transforms", []))
        except TypeError:
            compact = str(replay.get("transforms"))
        LOGGER.debug("Augmentation applied: %s", compact)


def prepare_datasets(
    data_dir: Path,
    config: cfg.TrainingConfig,
) -> DatasetSplits:
    builder = TicketDatasetBuilder(
        data_dir=Path(data_dir),
        augmentation_config=config.augmentation,
        image_spec=DEFAULT_IMAGE_SPEC,
        seed=config.seed,
    )
    return builder.build(batch_size=config.batch_size)
*** End Patch