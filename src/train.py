"""Train, evaluate, compare, and save MLP and CNN models for MNIST digit classification."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    get_class_distribution,
    load_mnist_data,
    preprocess_external_image,
)

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "sample_images" / "3-digit.PNG"

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_mlp_model() -> keras.Model:
    """Build an improved Multi-Layer Perceptron (MLP) with softmax output."""
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(64, activation="relu"),
            layers.Dense(10, activation="softmax"),
        ],
        name="MNIST_MLP",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_model() -> keras.Model:
    """Build a compact Convolutional Neural Network (CNN) with softmax output."""
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ],
        name="MNIST_CNN",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_sample_digits(x_train: np.ndarray, y_train: np.ndarray, out_path: Path) -> None:
    """Save a 5x5 grid of sample MNIST digits."""
    fig, axes = plt.subplots(5, 5, figsize=(8, 8))
    fig.suptitle("MNIST Sample Training Digits (28x28 Grayscale)", fontsize=14, fontweight="bold")
    for idx, ax in enumerate(axes.flat):
        ax.imshow(x_train[idx], cmap="gray")
        ax.set_title(f"Label: {y_train[idx]}", fontsize=10)
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_class_distribution(dist_df, out_path: Path) -> None:
    """Save a bar chart comparing train and test digit distributions."""
    x = np.arange(len(dist_df))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, dist_df["Train_Count"], width, label="Train (60,000)", color="#1f77b4")
    bars2 = ax.bar(x + width / 2, dist_df["Test_Count"], width, label="Test (10,000)", color="#ff7f0e")
    ax.set_title("MNIST Class Distribution (Digits 0-9)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels(dist_df["Digit"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{int(h)}", ha="center", va="bottom", fontsize=7)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{int(h)}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_curves(history: keras.callbacks.History, title: str, out_path: Path) -> None:
    """Save side-by-side training vs validation accuracy and loss curves."""
    hist = history.history
    epochs = range(1, len(hist["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax1.plot(epochs, [v * 100 for v in hist["accuracy"]], "o-", label="Training Accuracy", color="#1f77b4")
    ax1.plot(epochs, [v * 100 for v in hist["val_accuracy"]], "s--", label="Validation Accuracy", color="#2ca02c")
    ax1.set_title("Accuracy vs. Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(epochs, hist["loss"], "o-", label="Training Loss", color="#d62728")
    ax2.plot(epochs, hist["val_loss"], "s--", label="Validation Loss", color="#ff7f0e")
    ax2.set_title("Loss vs. Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Sparse Categorical Crossentropy")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_model_comparison(mlp_metrics: dict, cnn_metrics: dict, out_path: Path) -> None:
    """Save a visual comparison of MLP vs CNN test accuracy and test loss."""
    models = ["MLP (Dense NN)", "CNN (Conv NN)"]
    accs = [mlp_metrics["test_accuracy"] * 100, cnn_metrics["test_accuracy"] * 100]
    losses = [mlp_metrics["test_loss"], cnn_metrics["test_loss"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle("Model Comparison: MLP vs. CNN on MNIST Test Set", fontsize=14, fontweight="bold")

    bars1 = ax1.bar(models, accs, color=["#4c72b0", "#55a868"], width=0.55)
    ax1.set_ylim(94, 100)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Test Accuracy (Higher is Better)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.2f}%", ha="center", fontweight="bold")

    bars2 = ax2.bar(models, losses, color=["#c44e52", "#8172b3"], width=0.55)
    ax2.set_ylabel("Test Loss")
    ax2.set_title("Test Loss (Lower is Better)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.4f}", ha="center", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    """Save an annotated 10x10 confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True, ax=ax)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_misclassified_samples(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    out_path: Path,
) -> None:
    """Save a 3x5 grid of misclassified MNIST test examples."""
    wrong_idx = np.where(y_pred != y_test)[0]
    count = min(15, len(wrong_idx))
    fig, axes = plt.subplots(3, 5, figsize=(11, 7))
    fig.suptitle(
        f"Sample Misclassified Digits ({len(wrong_idx)} total errors out of {len(y_test)})",
        fontsize=14,
        fontweight="bold",
    )
    for i, ax in enumerate(axes.flat):
        if i < count:
            idx = wrong_idx[i]
            conf = probs[idx, y_pred[idx]] * 100
            ax.imshow(x_test[idx], cmap="gray")
            ax.set_title(f"True: {y_test[idx]} | Pred: {y_pred[idx]}\n({conf:.1f}%)", fontsize=9, color="#b22222")
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_external_prediction_plot(
    image_path: Path,
    model: keras.Model,
    add_channel_dim: bool,
    model_name: str,
    out_path: Path,
) -> dict:
    """Run inference on an external image and save a visual prediction summary."""
    raw_bgr = cv2.imread(str(image_path))
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    model_input, display_28 = preprocess_external_image(image_path, add_channel_dim=add_channel_dim)
    probs = model.predict(model_input, verbose=0)[0]
    pred_label = int(np.argmax(probs))
    confidence = float(probs[pred_label])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(
        f"External Image Prediction ({model_name}): Digit {pred_label} ({confidence * 100:.2f}% confidence)",
        fontsize=13,
        fontweight="bold",
    )

    ax1.imshow(raw_rgb)
    ax1.set_title(f"Original Image\n({image_path.name})")
    ax1.axis("off")

    ax2.imshow(display_28, cmap="gray")
    ax2.set_title("Preprocessed Input\n(28x28 Centered)")
    ax2.axis("off")

    colors = ["#2ca02c" if i == pred_label else "#4c72b0" for i in range(10)]
    ax3.bar(range(10), probs * 100, color=colors)
    ax3.set_xticks(range(10))
    ax3.set_ylim(0, 105)
    ax3.set_xlabel("Digit Class")
    ax3.set_ylabel("Probability (%)")
    ax3.set_title(f"Softmax Probabilities (Sum={probs.sum():.4f})")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "image": image_path.name,
        "predicted_digit": pred_label,
        "confidence": confidence,
        "probabilities_sum": float(probs.sum()),
        "probabilities": [float(p) for p in probs],
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    print(f"Train shape: {x_train.shape}, Labels: {y_train.shape}")
    print(f"Test shape:  {x_test.shape}, Labels: {y_test.shape}")

    dist_df = get_class_distribution(y_train, y_test)
    dist_df.to_csv(OUTPUTS_DIR / "class_distribution.csv", index=False)
    print("\nClass Distribution:\n", dist_df.to_string(index=False))

    save_sample_digits(x_train, y_train, OUTPUTS_DIR / "sample_digits.png")
    save_class_distribution(dist_df, OUTPUTS_DIR / "class_distribution.png")

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]

    # --- 1. Train MLP ---
    print("\n=== Training MLP (Dense Neural Network) ===")
    mlp = build_mlp_model()
    mlp.summary()
    t0 = time.perf_counter()
    mlp_hist = mlp.fit(
        x_train,
        y_train,
        epochs=15,
        batch_size=128,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=2,
    )
    mlp_time = time.perf_counter() - t0
    mlp_loss, mlp_acc = mlp.evaluate(x_test, y_test, verbose=0)
    mlp_probs = mlp.predict(x_test, verbose=0)
    mlp_preds = np.argmax(mlp_probs, axis=1)
    mlp_report = classification_report(y_test, mlp_preds, output_dict=True)
    mlp.save(MODELS_DIR / "mnist_mlp.keras")
    save_training_curves(
        mlp_hist,
        "MLP (Dense Neural Network) Training & Validation Curves",
        OUTPUTS_DIR / "training_curves_mlp.png",
    )
    print(f"MLP Test Accuracy: {mlp_acc * 100:.2f}% | Test Loss: {mlp_loss:.4f} | Time: {mlp_time:.1f}s")

    # --- 2. Train CNN ---
    print("\n=== Training CNN (Convolutional Neural Network) ===")
    x_train_cnn = np.expand_dims(x_train, axis=-1)
    x_test_cnn = np.expand_dims(x_test, axis=-1)
    cnn = build_cnn_model()
    cnn.summary()
    t1 = time.perf_counter()
    cnn_hist = cnn.fit(
        x_train_cnn,
        y_train,
        epochs=12,
        batch_size=128,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=2,
    )
    cnn_time = time.perf_counter() - t1
    cnn_loss, cnn_acc = cnn.evaluate(x_test_cnn, y_test, verbose=0)
    cnn_probs = cnn.predict(x_test_cnn, verbose=0)
    cnn_preds = np.argmax(cnn_probs, axis=1)
    cnn_report = classification_report(y_test, cnn_preds, output_dict=True)
    cnn.save(MODELS_DIR / "mnist_cnn.keras")
    save_training_curves(
        cnn_hist,
        "CNN (Convolutional Neural Network) Training & Validation Curves",
        OUTPUTS_DIR / "training_curves_cnn.png",
    )
    print(f"CNN Test Accuracy: {cnn_acc * 100:.2f}% | Test Loss: {cnn_loss:.4f} | Time: {cnn_time:.1f}s")

    # --- 3. Compare & select best model ---
    mlp_metrics = {
        "name": "MLP",
        "params": int(mlp.count_params()),
        "epochs_trained": len(mlp_hist.history["accuracy"]),
        "train_time_sec": round(mlp_time, 2),
        "final_train_accuracy": float(mlp_hist.history["accuracy"][-1]),
        "final_val_accuracy": float(mlp_hist.history["val_accuracy"][-1]),
        "test_accuracy": float(mlp_acc),
        "test_loss": float(mlp_loss),
        "errors": int(np.sum(mlp_preds != y_test)),
        "classification_report": mlp_report,
    }
    cnn_metrics = {
        "name": "CNN",
        "params": int(cnn.count_params()),
        "epochs_trained": len(cnn_hist.history["accuracy"]),
        "train_time_sec": round(cnn_time, 2),
        "final_train_accuracy": float(cnn_hist.history["accuracy"][-1]),
        "final_val_accuracy": float(cnn_hist.history["val_accuracy"][-1]),
        "test_accuracy": float(cnn_acc),
        "test_loss": float(cnn_loss),
        "errors": int(np.sum(cnn_preds != y_test)),
        "classification_report": cnn_report,
    }

    if cnn_acc >= mlp_acc:
        best_name, best_model, best_preds, best_probs, best_is_cnn = (
            "CNN",
            cnn,
            cnn_preds,
            cnn_probs,
            True,
        )
    else:
        best_name, best_model, best_preds, best_probs, best_is_cnn = (
            "MLP",
            mlp,
            mlp_preds,
            mlp_probs,
            False,
        )

    best_model.save(MODELS_DIR / "mnist_model.keras")
    save_model_comparison(mlp_metrics, cnn_metrics, OUTPUTS_DIR / "model_comparison.png")

    cm = confusion_matrix(y_test, best_preds)
    save_confusion_matrix(
        cm,
        f"Confusion Matrix — Best Model ({best_name}, {max(mlp_acc, cnn_acc) * 100:.2f}% Test Accuracy)",
        OUTPUTS_DIR / "confusion_matrix.png",
    )
    save_misclassified_samples(
        x_test,
        y_test,
        best_preds,
        best_probs,
        OUTPUTS_DIR / "misclassified_samples.png",
    )

    sample_pred_info = None
    if SAMPLE_IMAGE.exists():
        sample_pred_info = save_external_prediction_plot(
            SAMPLE_IMAGE,
            best_model,
            add_channel_dim=best_is_cnn,
            model_name=best_name,
            out_path=OUTPUTS_DIR / "prediction_3-digit.png",
        )
        print(
            f"\nSample image '{SAMPLE_IMAGE.name}' predicted as {sample_pred_info['predicted_digit']} "
            f"({sample_pred_info['confidence'] * 100:.2f}% confidence, prob sum={sample_pred_info['probabilities_sum']:.4f})"
        )

    summary = {
        "best_model": best_name,
        "dataset": {
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
            "image_shape": [28, 28],
            "num_classes": 10,
        },
        "mlp": mlp_metrics,
        "cnn": cnn_metrics,
        "sample_prediction": sample_pred_info,
        "confusion_matrix_best": cm.tolist(),
    }
    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved best model ({best_name}) to {MODELS_DIR / 'mnist_model.keras'}")
    print(f"Saved metrics and all plots to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
