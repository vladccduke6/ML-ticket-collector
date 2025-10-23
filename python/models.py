"""Model architectures for the ticket information extractor."""

from __future__ import annotations

from typing import Dict

import tensorflow as tf

from .constants import DEFAULT_IMAGE_SPEC, LABEL_COLUMNS


def _separable_block(x: tf.Tensor, filters: int, name: str, strides: int = 1) -> tf.Tensor:
    x = tf.keras.layers.SeparableConv2D(filters, 3, strides=strides, padding="same", use_bias=False, name=f"{name}_sepconv")(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    x = tf.keras.layers.Activation("swish", name=f"{name}_swish")(x)
    return x


def ticket_model(
    num_classes: Dict[str, int],
    image_spec=DEFAULT_IMAGE_SPEC,
) -> tf.keras.Model:
    """Construct a lightweight separable CNN with multi-head outputs.

    Args:
        num_classes: Mapping from label column name to number of classes.
        image_spec: Shared preprocessing specification.
    """

    inputs = tf.keras.Input(shape=(*image_spec.size, image_spec.channels), name="image")

    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x)
    x = tf.keras.layers.Activation("swish", name="stem_swish")(x)

    filters = [48, 64, 96, 128]
    for idx, f in enumerate(filters):
        x = _separable_block(x, f, name=f"block{idx+1}_a")
        x = _separable_block(x, f, name=f"block{idx+1}_b")
        if idx < len(filters) - 1:
            x = tf.keras.layers.MaxPool2D(pool_size=2, strides=2, padding="same", name=f"block{idx+1}_pool")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.2, name="head_dropout")(x)

    outputs = {}
    for field in LABEL_COLUMNS:
        classes = num_classes.get(field)
        if classes is None:
            raise KeyError(f"Missing class count for field '{field}'")
        outputs[field] = tf.keras.layers.Dense(classes, activation="softmax", name=field)(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ticket_extractor")
    return model
*** End Patch