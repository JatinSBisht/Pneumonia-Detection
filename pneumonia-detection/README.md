# Pneumonia Detection from Chest X-Rays (CNN from scratch)

A convolutional neural network, built and trained from scratch (no
pretrained backbone), that classifies chest X-ray images as **NORMAL** or
**PNEUMONIA**.

## Project structure

```
pneumonia-detection/
├── requirements.txt
├── src/
│   ├── model.py        # CNN architecture (4 conv blocks + dense head)
│   ├── data_loader.py   # tf.data pipelines + class-weight computation
│   ├── train.py         # training loop with early stopping, checkpointing
│   ├── evaluate.py      # test-set metrics, confusion matrix, ROC curve
│   └── predict.py       # single-image inference
├── models/              # trained model checkpoints land here
└── outputs/             # training curves, confusion matrix, ROC curve
```

## Dataset

This is built for the standard **Chest X-Ray Images (Pneumonia)** dataset
from Kaggle:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Download it and arrange it as:

```
data/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

(This is exactly the folder layout the Kaggle download already comes in.)

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
cd src
python train.py --data_dir ../data --epochs 30 --output ../models/pneumonia_cnn.keras
```

This will:
- Load images at 150x150, grayscale
- Apply augmentation (flip, small rotation, zoom, brightness jitter) to the
  training set only
- Compute class weights automatically, since the dataset has roughly 3x
  more PNEUMONIA images than NORMAL ones
- Use early stopping + LR reduction on plateau
- Save the best checkpoint (by validation loss) to `models/`
- Save loss/accuracy curves to `outputs/training_curves.png`

## Evaluate

```bash
python evaluate.py --data_dir ../data --model ../models/pneumonia_cnn.keras
```

Prints a full classification report (precision/recall/F1 per class) and
saves a confusion matrix and ROC curve to `outputs/`. Recall on the
PNEUMONIA class is the metric to watch most closely — missing a real case
(false negative) is much worse than a false alarm here.

## Predict on a single image

```bash
python predict.py --model ../models/pneumonia_cnn.keras --image path/to/xray.jpg
```

## Architecture notes

- 4 convolutional blocks (32 → 64 → 128 → 256 filters), each with
  BatchNorm and MaxPooling, followed by GlobalAveragePooling and a dense
  classifier head.
- Dropout (0.2–0.4) throughout to counter overfitting on a dataset of only
  ~5,800 images.
- Single sigmoid output trained with binary cross-entropy and class
  weights, since the two classes are imbalanced.
- ~423K parameters total — deliberately kept small since it's trained from
  scratch rather than fine-tuned from a large pretrained model.

## Disclaimer

This model is for **educational/research purposes only**. It is not a
validated diagnostic tool and must never be used to make real clinical
decisions. Any actual diagnosis requires a qualified radiologist or
physician.
