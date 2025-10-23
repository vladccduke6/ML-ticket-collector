"""Runtime configuration helpers for training and preprocessing."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AugmentationConfig:
    enable_augmentations: bool = False
    rotation_degrees: float = 10.0
    blur_limit: float = 3.0
    skew_limit: float = 0.2  # affine skew


@dataclass
class TrainingConfig:
    data_dir: str
    output_dir: str
    epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 1e-3
    seed: int = 42
    validation_split: float = 0.1
    test_split: float = 0.1
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    enable_tensorboard: bool = True
    num_workers: int = 4
    mixed_precision: bool = False
    resume_from: Optional[str] = None
