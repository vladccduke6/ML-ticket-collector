"""Export utilities to generate TensorFlow Lite variants of the ticket extractor."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import tensorflow as tf

from . import config as cfg
from .constants import DEFAULT_IMAGE_SPEC, LABEL_COLUMNS, RANDOM_SEED
from .dataset import TicketDatasetBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the trained Keras model to TensorFlow Lite")
    parser.add_argument("--model", type=Path, default=Path("artifacts/ticket_extractor.h5"), help="Path to the trained Keras model")
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/config/model_meta.json"), help="Model metadata JSON path")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data directory for representative dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Directory to place TFLite exports")
    parser.add_argument("--calibration-samples", type=int, default=128, help="Number of samples to use for calibration")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Seed for deterministic sampling")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")


def load_metadata(metadata_path: Path) -> dict:
    with metadata_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def build_representative_dataset(
    data_dir: Path,
    batch_size: int,
    calibration_samples: int,
    seed: int,
) -> Iterable[Tuple[np.ndarray]]:
    builder = TicketDatasetBuilder(
        data_dir=data_dir,
        augmentation_config=cfg.AugmentationConfig(enable_augmentations=False),
        image_spec=DEFAULT_IMAGE_SPEC,
        seed=seed,
    )
    splits = builder.build(batch_size=batch_size)

    total = 0
    for batch_images, _ in splits.train.take((calibration_samples + batch_size - 1) // batch_size):
        for image in batch_images.numpy():
            yield (np.expand_dims(image, axis=0),)
            total += 1
            if total >= calibration_samples:
                return


def convert_int8(model: tf.keras.Model, representative_data_fn) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_fn
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    return converter.convert()


def convert_fp16(model: tf.keras.Model) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_types = [tf.float16]
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    return converter.convert()


def export() -> None:
    args = parse_args()
    configure_logging()

    model = tf.keras.models.load_model(args.model)
    metadata = load_metadata(args.metadata)

    calibration_batch = min(args.calibration_samples, 32)
    representative_samples = list(
        build_representative_dataset(
            data_dir=args.data_dir,
            batch_size=calibration_batch,
            calibration_samples=args.calibration_samples,
            seed=args.seed,
        )
    )

    if not representative_samples:
        raise RuntimeError("Representative dataset is empty; ensure data/labels.csv exists")

    def representative_data() -> Iterable[Tuple[np.ndarray]]:
        for sample in representative_samples:
            yield sample

    int8_bytes = convert_int8(model, representative_data)
    fp16_bytes = convert_fp16(model)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    int8_path = args.output_dir / "ticket_extractor.tflite"
    fp16_path = args.output_dir / "ticket_extractor_fp16.tflite"

    int8_path.write_bytes(int8_bytes)
    fp16_path.write_bytes(fp16_bytes)

    logging.info("Exported int8 model to %s", int8_path)
    logging.info("Exported fp16 model to %s", fp16_path)

    export_report = {
        "int8": {
            "path": str(int8_path),
            "calibration_samples": args.calibration_samples,
        },
        "fp16": {
            "path": str(fp16_path),
        },
        "metadata": metadata,
    }
    report_path = args.output_dir / "tflite_export.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(export_report, fp, indent=2)
    logging.info("Wrote export report to %s", report_path)


if __name__ == "__main__":
    export()
*** End Patch