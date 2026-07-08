"""
model.py

Defines a CNN architecture built from scratch (no pretrained backbone)
for binary classification of chest X-rays: NORMAL vs PNEUMONIA.

Design notes:
- Input images are resized to 150x150 and converted to grayscale (1 channel),
  since chest X-rays carry no color information and this keeps the model
  lightweight enough to train from scratch on a modest dataset.
- Each conv block uses: Conv2D -> BatchNorm -> ReLU -> MaxPool, with
  increasing filter counts to build up a feature hierarchy.
- Dropout is used both after conv blocks and before the final dense layers
  to fight overfitting, since the Kaggle pneumonia dataset is fairly small
  (~5,800 images) and imbalanced.
- The output layer is a single sigmoid unit (binary classification), trained
  with binary cross-entropy and class weights to compensate for the
  imbalance between NORMAL and PNEUMONIA samples.
"""

from tensorflow import keras
from tensorflow.keras import layers


IMG_SIZE = (150, 150)
CHANNELS = 1  # grayscale


def build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], CHANNELS)) -> keras.Model:
    inputs = keras.Input(shape=input_shape)

    x = inputs

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # Classifier head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="pneumonia_cnn_scratch")
    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()
