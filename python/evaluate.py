"""Evaluation utilities for the trained ticket extractor."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

from . import config as cfg
from .constants import DEFAULT_IMAGE_SPEC, LABEL_COLUMNS, RANDOM_SEED
from .dataset import TicketDatasetBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained ticket extractor model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root directory with images/ and labels.csv")
    parser.add_argument("--model", type=Path, default=Path("artifacts/ticket_extractor.h5"), help="Path to the trained Keras model")
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/config/model_meta.json"), help="Model metadata JSON path")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Dataset split seed to replicate training")
    parser.add_argument("--output", type=Path, default=Path("artifacts/metrics.json"), help="File to store evaluation metrics")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")


def load_metadata(metadata_path: Path) -> Dict[str, List[str]]:
    with metadata_path.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    return metadata["labels"]


def build_encoders(label_metadata: Dict[str, List[str]]) -> Dict[str, LabelEncoder]:
    encoders: Dict[str, LabelEncoder] = {}
    for field, classes in label_metadata.items():
        encoder = LabelEncoder()
        encoder.fit(classes)
        encoders[field] = encoder
    return encoders


def evaluate() -> None:
    args = parse_args()
    configure_logging()

    label_metadata = load_metadata(args.metadata)
    encoders = build_encoders(label_metadata)

    builder = TicketDatasetBuilder(
        data_dir=args.data_dir,
        augmentation_config=cfg.AugmentationConfig(enable_augmentations=False),
        image_spec=DEFAULT_IMAGE_SPEC,
        seed=args.seed,
    )
    splits = builder.build(batch_size=args.batch_size, encoders=encoders)

    model = tf.keras.models.load_model(args.model)

    y_true: Dict[str, List[int]] = {field: [] for field in LABEL_COLUMNS}
    y_pred: Dict[str, List[int]] = {field: [] for field in LABEL_COLUMNS}

    for batch_images, batch_labels in splits.test:
        predictions = model.predict(batch_images, verbose=0)

        # Keras returns either dict or list; normalize to dict keyed by LABEL_COLUMNS.
        if isinstance(predictions, list):
            predictions = dict(zip(model.output_names, predictions))

        for field in LABEL_COLUMNS:
            batch_true = batch_labels[field].numpy().astype(int)
            batch_pred = np.argmax(predictions[field], axis=-1).astype(int)
            y_true[field].extend(batch_true.tolist())
            y_pred[field].extend(batch_pred.tolist())

    metrics = {}
    for field in LABEL_COLUMNS:
        y_true_field = np.array(y_true[field])
        y_pred_field = np.array(y_pred[field])

        acc = accuracy_score(y_true_field, y_pred_field)
        f1 = f1_score(y_true_field, y_pred_field, average="macro", zero_division=0)
        cm = confusion_matrix(y_true_field, y_pred_field).tolist()
        report = classification_report(
            y_true_field,
            y_pred_field,
            target_names=encoders[field].classes_.tolist(),
            zero_division=0,
            output_dict=True,
        )
        metrics[field] = {
            "accuracy": float(acc),
            "f1_macro": float(f1),
            "confusion_matrix": cm,
            "classification_report": report,
        }

        logging.info("%s accuracy %.3f | F1 %.3f", field, acc, f1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    logging.info("Evaluation metrics written to %s", args.output)


if __name__ == "__main__":
    evaluate()
*** End Patch