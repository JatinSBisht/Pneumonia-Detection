"""
predict.py

Runs inference on a single chest X-ray image.

Usage:
    python predict.py --model ../models/pneumonia_cnn.keras --image path/to/xray.jpg
"""

import argparse

import numpy as np
import tensorflow as tf

from model import IMG_SIZE


def parse_args():
    parser = argparse.ArgumentParser(description="Predict pneumonia from a chest X-ray")
    parser.add_argument("--model", type=str, default="../models/pneumonia_cnn.keras")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def load_image(path, img_size=IMG_SIZE):
    img = tf.keras.utils.load_img(
        path, color_mode="grayscale", target_size=img_size
    )
    arr = tf.keras.utils.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def main():
    args = parse_args()
    model = tf.keras.models.load_model(args.model)

    x = load_image(args.image)
    prob = float(model.predict(x, verbose=0)[0][0])
    label = "PNEUMONIA" if prob >= args.threshold else "NORMAL"

    print(f"Image: {args.image}")
    print(f"Predicted: {label}  (pneumonia probability: {prob:.4f})")
    print("\nNote: this is a research/educational model, not a diagnostic tool. "
          "Any real clinical decision must involve a qualified radiologist/physician.")


if __name__ == "__main__":
    main()
