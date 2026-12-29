"""Data loading and image preprocessing utilities for MNIST classification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.datasets import mnist


def load_mnist_data() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Load the MNIST dataset and normalize pixel values to [0.0, 1.0].

    Returns:
        ((x_train, y_train), (x_test, y_test)) where images have shape
        (N, 28, 28) and dtype float32 in [0.0, 1.0].
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    return (x_train, y_train), (x_test, y_test)


def get_class_distribution(y_train: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """Build a Pandas summary DataFrame of digit class counts."""
    train_counts = pd.Series(y_train).value_counts().sort_index()
    test_counts = pd.Series(y_test).value_counts().sort_index()
    df = pd.DataFrame(
        {
            "Digit": list(range(10)),
            "Train_Count": [int(train_counts.get(i, 0)) for i in range(10)],
            "Test_Count": [int(test_counts.get(i, 0)) for i in range(10)],
        }
    )
    df["Total_Count"] = df["Train_Count"] + df["Test_Count"]
    df["Train_Pct"] = (df["Train_Count"] / len(y_train) * 100).round(2)
    df["Test_Pct"] = (df["Test_Count"] / len(y_test) * 100).round(2)
    return df


def preprocess_external_image(
    image_input: str | Path | np.ndarray,
    add_channel_dim: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess an external handwritten digit image to match MNIST format.

    Steps:
    1. Read image (if path is provided) and convert BGR -> Grayscale correctly.
    2. Auto-invert if the background appears light (dark digit on white paper).
    3. Crop to the bounding box of the digit, resize while preserving aspect
       ratio to fit within 20x20, and center inside a 28x28 black canvas
       (matching the official MNIST centering convention).
    4. Normalize pixel values to [0.0, 1.0].

    Returns:
        (model_input, display_image_28x28)
        - model_input has shape (1, 28, 28) or (1, 28, 28, 1) if add_channel_dim.
        - display_image_28x28 has shape (28, 28) in [0.0, 1.0].
    """
    if isinstance(image_input, (str, Path)):
        img_path = str(image_input)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image from path: {img_path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        arr = np.asarray(image_input)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
            else:
                gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        elif arr.ndim == 2:
            gray = arr.astype(np.uint8)
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")

    # Detect light background using border pixels; invert to white digit on black background
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.mean(border_pixels)) > 127.0:
        gray = cv2.bitwise_not(gray)

    # Light denoise / remove faint border artifacts
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_TOZERO)
    coords = cv2.findNonZero(thresh)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit_crop = thresh[y : y + h, x : x + w]
        # Scale longest side to 20 pixels while preserving aspect ratio
        if h > w:
            new_h = 20
            new_w = max(1, int(round(w * (20.0 / h))))
        else:
            new_w = 20
            new_h = max(1, int(round(h * (20.0 / w))))
        resized_digit = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((28, 28), dtype=np.uint8)
        x_offset = (28 - new_w) // 2
        y_offset = (28 - new_h) // 2
        canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized_digit
    else:
        canvas = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)

    normalized = canvas.astype("float32") / 255.0

    if add_channel_dim:
        model_input = normalized.reshape(1, 28, 28, 1)
    else:
        model_input = normalized.reshape(1, 28, 28)

    return model_input, normalized
