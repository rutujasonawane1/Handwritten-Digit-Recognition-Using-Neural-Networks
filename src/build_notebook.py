"""Generate the refactored, locally-runnable MNIST_Digit_Classification.ipynb notebook."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "MNIST_Digit_Classification.ipynb"


def md(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


cells = [
    md("""# Handwritten Digit Recognition Using Neural Networks (MNIST Dataset)

This notebook implements an end-to-end **Handwritten Digit Classification (0–9)** workflow using **TensorFlow/Keras**, **NumPy**, **Pandas**, **Matplotlib**, **Seaborn**, **OpenCV**, and **Scikit-learn**.

It runs cleanly in **VS Code**, **Jupyter Notebook/Lab**, and **Google Colab** (no Colab-only imports).

### Key Improvements Over the Original Notebook
- Uses **`softmax`** output activation (instead of `sigmoid`) so class probabilities sum to `1.0`.
- Uses `keras.Input(shape=...)` (eliminating the `Flatten(input_shape=...)` warning).
- Tracks **`validation_split=0.1`**, uses **`EarlyStopping`**, and plots **Training vs. Validation Accuracy & Loss curves**.
- Uses **`Pandas`** for class distribution EDA and **`Scikit-learn`** for `classification_report` and confusion matrix.
- Compares an improved **MLP (Dense Neural Network)** against a **CNN (Convolutional Neural Network)**.
- Fixes OpenCV grayscale conversion (`COLOR_BGR2GRAY`) and centers external images to MNIST format."""),

    md("## Phase 1: Import Libraries & Setup"),
    code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)"""),

    md("## Phase 2: Data Collection & Exploration\nLoad the official MNIST dataset (`60,000` training images and `10,000` testing images, each `28×28` grayscale)."),
    code("""(X_train_raw, y_train), (X_test_raw, y_test) = keras.datasets.mnist.load_data()

print("X_train shape:", X_train_raw.shape, "| y_train shape:", y_train.shape)
print("X_test shape: ", X_test_raw.shape,  "| y_test shape: ", y_test.shape)
print("Pixel value range:", X_train_raw.min(), "to", X_train_raw.max())
print("Unique digit labels:", np.unique(y_train))"""),

    code("""# Pandas class distribution summary
train_counts = pd.Series(y_train).value_counts().sort_index()
test_counts = pd.Series(y_test).value_counts().sort_index()
dist_df = pd.DataFrame({
    "Digit": range(10),
    "Train_Count": train_counts.values,
    "Test_Count": test_counts.values,
    "Total_Count": train_counts.values + test_counts.values,
    "Train_Pct": (train_counts.values / len(y_train) * 100).round(2),
    "Test_Pct": (test_counts.values / len(y_test) * 100).round(2),
})
dist_df"""),

    code("""# Visualize 25 sample training digits
fig, axes = plt.subplots(5, 5, figsize=(7.5, 7.5))
fig.suptitle("Sample MNIST Handwritten Digits (28x28 Grayscale)", fontsize=13, fontweight="bold")
for idx, ax in enumerate(axes.flat):
    ax.imshow(X_train_raw[idx], cmap="gray")
    ax.set_title(f"Label: {y_train[idx]}", fontsize=9)
    ax.axis("off")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()"""),

    md("## Phase 3: Data Preprocessing\nNormalize pixel intensities from `[0, 255]` to `[0.0, 1.0]` as `float32`, and prepare channel-expanded arrays for the CNN."),
    code("""X_train = X_train_raw.astype("float32") / 255.0
X_test = X_test_raw.astype("float32") / 255.0

# CNN expects shape (N, 28, 28, 1)
X_train_cnn = np.expand_dims(X_train, axis=-1)
X_test_cnn = np.expand_dims(X_test, axis=-1)

print("MLP input shape:", X_train.shape, X_test.shape)
print("CNN input shape:", X_train_cnn.shape, X_test_cnn.shape)"""),

    md("## Phase 4: Model Development & Training\nWe build and train two architectures with **`softmax`** output layers and `EarlyStopping`:\n1. **MLP (Multi-Layer Perceptron)**: `Flatten -> Dense(128, relu) -> Dropout(0.2) -> Dense(64, relu) -> Dense(10, softmax)`\n2. **CNN (Convolutional Neural Network)**: `Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Flatten -> Dense(128, relu) -> Dropout(0.3) -> Dense(10, softmax)`"),
    code("""early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)

# 1. Build & train MLP
mlp_model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
], name="MNIST_MLP")

mlp_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
mlp_model.summary()

mlp_history = mlp_model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=128,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=2,
)"""),

    code("""# 2. Build & train CNN
cnn_model = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax"),
], name="MNIST_CNN")

cnn_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
cnn_model.summary()

cnn_history = cnn_model.fit(
    X_train_cnn, y_train,
    epochs=12,
    batch_size=128,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=2,
)"""),

    md("### Training & Validation Accuracy / Loss Curves"),
    code("""def plot_history(history, title):
    hist = history.history
    epochs = range(1, len(hist["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    ax1.plot(epochs, [v * 100 for v in hist["accuracy"]], "o-", label="Train")
    ax1.plot(epochs, [v * 100 for v in hist["val_accuracy"]], "s--", label="Validation")
    ax1.set_title("Accuracy (%)")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(epochs, hist["loss"], "o-", label="Train")
    ax2.plot(epochs, hist["val_loss"], "s--", label="Validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()

plot_history(mlp_history, "MLP Training & Validation Curves")
plot_history(cnn_history, "CNN Training & Validation Curves")"""),

    md("## Phase 5: Testing, Evaluation & Model Comparison"),
    code("""mlp_loss, mlp_acc = mlp_model.evaluate(X_test, y_test, verbose=0)
cnn_loss, cnn_acc = cnn_model.evaluate(X_test_cnn, y_test, verbose=0)

comparison_df = pd.DataFrame([
    {"Model": "MLP (Dense NN)", "Parameters": mlp_model.count_params(), "Test Accuracy (%)": round(mlp_acc * 100, 2), "Test Loss": round(mlp_loss, 4)},
    {"Model": "CNN (Conv NN)",  "Parameters": cnn_model.count_params(), "Test Accuracy (%)": round(cnn_acc * 100, 2), "Test Loss": round(cnn_loss, 4)},
])
comparison_df"""),

    code("""# Detailed evaluation for the best model (CNN)
y_pred_probs = cnn_model.predict(X_test_cnn, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification Report (CNN):")
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8.5, 6.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix — CNN ({cnn_acc * 100:.2f}% Test Accuracy)", fontweight="bold")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()"""),

    code("""# Visualize sample misclassified digits
wrong_idx = np.where(y_pred != y_test)[0]
print(f"Total misclassified digits: {len(wrong_idx)} / {len(y_test)}")

fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
fig.suptitle("Sample Misclassified Test Digits (CNN)", fontweight="bold")
for i, ax in enumerate(axes.flat):
    idx = wrong_idx[i]
    conf = y_pred_probs[idx, y_pred[idx]] * 100
    ax.imshow(X_test[idx], cmap="gray")
    ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred[idx]}\\n({conf:.1f}%)", fontsize=9, color="firebrick")
    ax.axis("off")
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.show()"""),

    md("## Phase 6: Prediction on Custom Handwritten Image (`3-digit.PNG`)\nPreprocess an external image with proper `COLOR_BGR2GRAY`, auto-inversion if the background is light, bounding-box cropping, and centering into a `28×28` canvas."),
    code("""def preprocess_external_digit(image_path: Path, add_channel_dim: bool = True):
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Auto-invert if background is light (e.g., black ink on white paper)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.mean(border) > 127:
        gray = cv2.bitwise_not(gray)

    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_TOZERO)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        crop = thresh[y:y+h, x:x+w]
        if h > w:
            new_h, new_w = 20, max(1, int(round(w * (20.0 / h))))
        else:
            new_w, new_h = 20, max(1, int(round(h * (20.0 / w))))
        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        canvas[(28 - new_h)//2:(28 - new_h)//2 + new_h, (28 - new_w)//2:(28 - new_w)//2 + new_w] = resized
    else:
        canvas = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)

    norm = canvas.astype("float32") / 255.0
    model_input = norm.reshape(1, 28, 28, 1) if add_channel_dim else norm.reshape(1, 28, 28)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), norm, model_input

sample_path = Path("../data/sample_images/3-digit.PNG")
if not sample_path.exists():
    sample_path = Path("data/sample_images/3-digit.PNG")

raw_rgb, img_28, model_in = preprocess_external_digit(sample_path, add_channel_dim=True)
probs = cnn_model.predict(model_in, verbose=0)[0]
pred_digit = int(np.argmax(probs))

print(f"Predicted Digit: {pred_digit} | Confidence: {probs[pred_digit]*100:.2f}% | Sum of probs: {probs.sum():.6f}")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.8))
ax1.imshow(raw_rgb); ax1.set_title("Original Image"); ax1.axis("off")
ax2.imshow(img_28, cmap="gray"); ax2.set_title("Preprocessed 28x28"); ax2.axis("off")
colors = ["#2ca02c" if i == pred_digit else "#4c72b0" for i in range(10)]
ax3.bar(range(10), probs * 100, color=colors)
ax3.set_xticks(range(10)); ax3.set_ylim(0, 105)
ax3.set_xlabel("Digit"); ax3.set_ylabel("Probability (%)"); ax3.set_title("Softmax Output")
plt.tight_layout()
plt.show()"""),

    md("## Save Trained Models\nPersist both models in modern `.keras` format for CLI and Streamlit deployment."),
    code("""models_dir = Path("../models") if Path("../models").exists() else Path("models")
models_dir.mkdir(parents=True, exist_ok=True)
mlp_model.save(models_dir / "mnist_mlp.keras")
cnn_model.save(models_dir / "mnist_cnn.keras")
cnn_model.save(models_dir / "mnist_model.keras")
print("Models saved to:", models_dir.resolve())"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Generated notebook: {NOTEBOOK_PATH}")
