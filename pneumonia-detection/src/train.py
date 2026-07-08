"""
train.py

Trains the from-scratch CNN on the chest X-ray pneumonia dataset.

Usage:
    python train.py --data_dir ../data --epochs 30 --output ../models/pneumonia_cnn.keras

Handles:
- Class imbalance via computed class weights
- Early stopping on validation loss
- LR reduction on plateau
- Best-checkpoint saving
- Training curve plots saved to outputs/
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from data_loader import get_datasets, compute_class_weights
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train pneumonia detection CNN")
    parser.add_argument("--data_dir", type=str, default="../data",
                        help="Path to dataset root containing train/val/test folders")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default="../models/pneumonia_cnn.keras")
    parser.add_argument("--plots_dir", type=str, default="../outputs")
    return parser.parse_args()


def plot_history(history, plots_dir):
    os.makedirs(plots_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "training_curves.png"), dpi=150)
    print(f"Saved training curves to {plots_dir}/training_curves.png")


def main():
    args = parse_args()

    train_ds, val_ds, test_ds, class_names = get_datasets(
        args.data_dir, batch_size=args.batch_size
    )
    print(f"Classes: {class_names}")

    class_weights = compute_class_weights(args.data_dir, class_names)
    print(f"Class weights (to offset imbalance): {class_weights}")

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    model.summary()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            args.output, monitor="val_loss", save_best_only=True
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    plot_history(history, args.plots_dir)

    print("\nEvaluating on test set:")
    results = model.evaluate(test_ds, return_dict=True)
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")

    print(f"\nBest model saved to {args.output}")


if __name__ == "__main__":
    main()
