"""Training entrypoint for the ticket extractor model."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf

from . import config as cfg
from .constants import DEFAULT_IMAGE_SPEC, RANDOM_SEED
from .dataset import TicketDatasetBuilder
from .models import ticket_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ticket extractor model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root directory containing images/ and labels.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Directory to store checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--enable-augmentations", action="store_true", help="Enable geometric/image augmentations")
    parser.add_argument("--mixed-precision", action="store_true", help="Enable mixed precision policy")
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint to resume from")
    parser.add_argument("--num-workers", type=int, default=4, help="tf.data autotune workers tokens (kept for parity with config)")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_directories(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def build_training_config(args: argparse.Namespace) -> cfg.TrainingConfig:
    aug_cfg = cfg.AugmentationConfig(enable_augmentations=args.enable_augmentations)
    train_cfg = cfg.TrainingConfig(
        data_dir=str(args.data_dir),
        output_dir=str(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        augmentation=aug_cfg,
        mixed_precision=args.mixed_precision,
        num_workers=args.num_workers,
        resume_from=str(args.resume_from) if args.resume_from else None,
    )
    return train_cfg


def enable_mixed_precision(flag: bool) -> None:
    if flag:
        from tensorflow.keras import mixed_precision  # lazy import

        policy = mixed_precision.Policy("mixed_float16")
        mixed_precision.set_global_policy(policy)
        logging.info("Mixed precision policy set to %s", policy)


def prepare_datasets(config: cfg.TrainingConfig) -> TicketDatasetBuilder:
    builder = TicketDatasetBuilder(
        data_dir=Path(config.data_dir),
        augmentation_config=config.augmentation,
        image_spec=DEFAULT_IMAGE_SPEC,
        seed=config.seed,
    )
    return builder


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    losses = {name: tf.keras.losses.SparseCategoricalCrossentropy() for name in model.output_names}
    metrics = {name: [tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")] for name in model.output_names}
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=losses, metrics=metrics)


def train() -> None:
    args = parse_args()
    configure_logging()

    artifact_root = Path(args.output_dir)
    checkpoint_dir = artifact_root / "checkpoints"
    log_dir = artifact_root / "logs"
    config_dir = artifact_root / "config"
    model_best = checkpoint_dir / "best.h5"
    model_h5 = artifact_root / "ticket_extractor.h5"
    metadata_path = config_dir / "model_meta.json"

    ensure_directories(artifact_root, checkpoint_dir, log_dir, config_dir)

    logging.info("Configuration: %s", vars(args))

    set_global_seed(args.seed)
    enable_mixed_precision(args.mixed_precision)

    train_config = build_training_config(args)

    dataset_builder = prepare_datasets(train_config)
    splits = dataset_builder.build(batch_size=train_config.batch_size)

    num_classes = {name: len(encoder.classes_) for name, encoder in splits.encoders.items()}
    model = ticket_model(num_classes=num_classes)
    compile_model(model, train_config.learning_rate)

    model.summary(print_fn=logging.info)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_best),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir)),
    ]

    if train_config.resume_from:
        logging.info("Resuming weights from %s", train_config.resume_from)
        model.load_weights(train_config.resume_from)

    history = model.fit(
        splits.train,
        validation_data=splits.val,
        epochs=train_config.epochs,
        callbacks=callbacks,
    )

    logging.info("Training complete. Best validation loss: %.4f", min(history.history["val_loss"]))

    if model_best.exists():
        logging.info("Loading best model weights from %s", model_best)
        best_model = tf.keras.models.load_model(model_best)
    else:
        logging.warning("Best checkpoint not found. Using current model weights.")
        best_model = model

    best_model.save(model_h5)
    logging.info("Exported trained model to %s", model_h5)

    label_metadata = dataset_builder.export_label_metadata(splits.encoders)
    metadata = {
        "image_spec": {
            "size": list(DEFAULT_IMAGE_SPEC.size),
            "channels": DEFAULT_IMAGE_SPEC.channels,
            "mean": list(DEFAULT_IMAGE_SPEC.mean),
            "std": list(DEFAULT_IMAGE_SPEC.std),
        },
        "labels": label_metadata,
        "label_order": list(label_metadata.keys()),
        "training": {
            "epochs": train_config.epochs,
            "learning_rate": train_config.learning_rate,
            "batch_size": train_config.batch_size,
            "seed": train_config.seed,
            "augmentations": asdict(train_config.augmentation),
        },
    }
    with metadata_path.open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)
    logging.info("Wrote metadata to %s", metadata_path)


if __name__ == "__main__":
    # Ensure TensorFlow does not eagerly allocate the entire GPU memory by default.
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    train()
*** End Patch