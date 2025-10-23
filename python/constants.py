"""Global constants shared across the training and inference pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class ImageSpec:
    size: Tuple[int, int] = (320, 320)
    channels: int = 4
    mean: Tuple[float, float, float, float] = (0.485, 0.456, 0.406, 0.0)
    std: Tuple[float, float, float, float] = (0.229, 0.224, 0.225, 1.0)


DEFAULT_IMAGE_SPEC = ImageSpec()

ARTIFACTS_DIR = Path("artifacts")
CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
LOG_DIR = ARTIFACTS_DIR / "logs"
CONFIG_DIR = ARTIFACTS_DIR / "config"
METRICS_FILE = ARTIFACTS_DIR / "metrics.json"
MODEL_H5 = ARTIFACTS_DIR / "ticket_extractor.h5"
MODEL_BEST = CHECKPOINT_DIR / "best.h5"
MODEL_TFLITE_INT8 = ARTIFACTS_DIR / "ticket_extractor.tflite"
MODEL_TFLITE_FP16 = ARTIFACTS_DIR / "ticket_extractor_fp16.tflite"
MODEL_METADATA_JSON = CONFIG_DIR / "model_meta.json"

RANDOM_SEED = 42

LABEL_COLUMNS = (
    "dep_date",
    "dep_time",
    "arr_date",
    "arr_time",
    "seat",
    "pnr",
)
