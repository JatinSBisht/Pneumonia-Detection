"""
data_loader.py

Builds tf.data pipelines from the standard Kaggle "Chest X-Ray Images
(Pneumonia)" directory layout:

    data/
        train/
            NORMAL/
            PNEUMONIA/
        val/
            NORMAL/
            PNEUMONIA/
        test/
            NORMAL/
            PNEUMONIA/

Download the dataset from:
    https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
and place it under a `data/` folder at the project root (or pass a custom
path via --data_dir on train.py).

Augmentation is applied only to the training set (random flips, small
rotations, zoom, and brightness jitter) to reduce overfitting without
distorting anatomy in ways that would create unrealistic X-rays.
"""

import tensorflow as tf
from tensorflow.keras import layers

from model import IMG_SIZE

BATCH_SIZE = 32
SEED = 42


def _make_augmentation():
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomBrightness(0.1),
        ],
        name="augmentation",
    )


def get_datasets(data_dir: str, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """Returns (train_ds, val_ds, test_ds, class_names)."""

    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/train",
        labels="inferred",
        label_mode="binary",
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=SEED,
    )
    class_names = train_ds.class_names  # e.g. ['NORMAL', 'PNEUMONIA']

    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/val",
        labels="inferred",
        label_mode="binary",
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/test",
        labels="inferred",
        label_mode="binary",
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    normalization = layers.Rescaling(1.0 / 255)
    augmentation = _make_augmentation()

    def prep_train(x, y):
        x = normalization(x)
        x = augmentation(x, training=True)
        return x, y

    def prep_eval(x, y):
        x = normalization(x)
        return x, y

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(prep_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_ds.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names


def compute_class_weights(data_dir: str, class_names):
    """Computes class weights to counter imbalance (PNEUMONIA usually
    outnumbers NORMAL ~3:1 in this dataset)."""
    import os

    counts = {}
    for idx, name in enumerate(class_names):
        folder = f"{data_dir}/train/{name}"
        counts[idx] = len([f for f in os.listdir(folder) if not f.startswith(".")])

    total = sum(counts.values())
    n_classes = len(counts)
    class_weights = {
        idx: total / (n_classes * count) for idx, count in counts.items()
    }
    return class_weights
