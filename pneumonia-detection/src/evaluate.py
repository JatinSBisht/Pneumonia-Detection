"""
evaluate.py

Runs a trained model against the test set and produces:
- Classification report (precision, recall, F1 per class)
- Confusion matrix plot
- ROC curve + AUC

Recall on the PNEUMONIA class matters most in this task, since a false
negative (telling a sick patient they're healthy) is far more costly
than a false positive that a doctor would double-check anyway.

Usage:
    python evaluate.py --data_dir ../data --model ../models/pneumonia_cnn.keras
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from data_loader import get_datasets


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate pneumonia detection CNN")
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--model", type=str, default="../models/pneumonia_cnn.keras")
    parser.add_argument("--plots_dir", type=str, default="../outputs")
    return parser.parse_args()


def main():
    args = parse_args()

    _, _, test_ds, class_names = get_datasets(args.data_dir)
    model = tf.keras.models.load_model(args.model)

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0).ravel()
    y_prob = model.predict(test_ds).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    auc = roc_auc_score(y_true, y_prob)
    print(f"ROC-AUC: {auc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{args.plots_dir}/confusion_matrix.png", dpi=150)
    print(f"Saved confusion matrix to {args.plots_dir}/confusion_matrix.png")

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{args.plots_dir}/roc_curve.png", dpi=150)
    print(f"Saved ROC curve to {args.plots_dir}/roc_curve.png")


if __name__ == "__main__":
    main()
