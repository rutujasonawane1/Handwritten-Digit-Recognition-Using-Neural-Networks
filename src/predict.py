"""CLI script to predict a handwritten digit from an image file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import preprocess_external_image


def predict_image(image_path: Path, model_path: Path) -> tuple[int, float, np.ndarray]:
    """Load the saved Keras model and predict the digit in image_path."""
    model = keras.models.load_model(model_path)
    expects_channel = len(model.input_shape) == 4
    model_input, _ = preprocess_external_image(image_path, add_channel_dim=expects_channel)
    probs = model.predict(model_input, verbose=0)[0]
    pred_label = int(np.argmax(probs))
    confidence = float(probs[pred_label])
    return pred_label, confidence, probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a handwritten digit (0-9) from an image.")
    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to the input digit image (PNG/JPG/BMP).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "mnist_model.keras",
        help="Path to the trained Keras model file.",
    )
    args = parser.parse_args()

    if not args.image_path.exists():
        raise FileNotFoundError(f"Image not found: {args.image_path}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}. Run `python src/train.py` first.")

    pred_label, confidence, probs = predict_image(args.image_path, args.model)
    print(f"Image:            {args.image_path}")
    print(f"Model:            {args.model.name}")
    print(f"Predicted Digit:  {pred_label}")
    print(f"Confidence:       {confidence * 100:.2f}%")
    print(f"Probabilities Sum:{probs.sum():.6f}")
    print("\nPer-class Probabilities:")
    for digit, p in enumerate(probs):
        bar = "#" * int(round(p * 30))
        print(f"  {digit}: {p * 100:6.2f}%  {bar}")


if __name__ == "__main__":
    main()
