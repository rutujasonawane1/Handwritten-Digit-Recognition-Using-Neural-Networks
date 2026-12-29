"""Streamlit web app for interactive MNIST Handwritten Digit Recognition."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

from src.preprocess import load_mnist_data, preprocess_external_image

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "sample_images" / "3-digit.PNG"

st.set_page_config(
    page_title="MNIST Digit Recognition",
    page_icon="🔢",
    layout="wide",
)


@st.cache_resource
def load_trained_model(model_filename: str) -> keras.Model:
    return keras.models.load_model(MODELS_DIR / model_filename)


@st.cache_data
def load_test_samples():
    _, (x_test, y_test) = load_mnist_data()
    return x_test, y_test


@st.cache_data
def load_metrics() -> dict | None:
    metrics_path = OUTPUTS_DIR / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    st.title("🔢 Handwritten Digit Recognition (MNIST)")
    st.caption("Classify handwritten digits (0–9) using trained TensorFlow/Keras Neural Networks (CNN & MLP).")

    metrics = load_metrics()

    # Sidebar controls
    st.sidebar.header("Model Settings")
    model_choice = st.sidebar.radio(
        "Select Model",
        options=["CNN (Convolutional NN)", "MLP (Dense NN)"],
        index=0,
    )
    model_file = "mnist_cnn.keras" if model_choice.startswith("CNN") else "mnist_mlp.keras"

    if not (MODELS_DIR / model_file).exists():
        st.error(f"Trained model `{model_file}` not found. Run `python src/train.py` first.")
        return

    model = load_trained_model(model_file)
    expects_channel = len(model.input_shape) == 4

    if metrics:
        key = "cnn" if model_choice.startswith("CNN") else "mlp"
        st.sidebar.markdown("---")
        st.sidebar.subheader("Model Performance")
        st.sidebar.metric("Test Accuracy", f"{metrics[key]['test_accuracy'] * 100:.2f}%")
        st.sidebar.metric("Test Loss", f"{metrics[key]['test_loss']:.4f}")
        st.sidebar.metric("Misclassifications", f"{metrics[key]['errors']} / 10,000")
        st.sidebar.metric("Parameters", f"{metrics[key]['params']:,}")

    tab_predict, tab_analytics = st.tabs(["🎯 Predict a Digit", "📊 Model Evaluation"])

    with tab_predict:
        source = st.radio(
            "Choose Input Source",
            ["Upload Image", "Sample Image (3-digit.PNG)", "Random MNIST Test Digit"],
            horizontal=True,
        )

        input_img = None
        true_label = None
        preprocessed_28 = None
        model_input = None

        if source == "Upload Image":
            uploaded = st.file_uploader("Upload a handwritten digit image (PNG/JPG)", type=["png", "jpg", "jpeg", "bmp"])
            if uploaded is not None:
                pil_img = Image.open(uploaded)
                input_img = np.array(pil_img)
                model_input, preprocessed_28 = preprocess_external_image(
                    input_img,
                    add_channel_dim=expects_channel,
                )
        elif source == "Sample Image (3-digit.PNG)":
            if SAMPLE_IMAGE.exists():
                input_img = np.array(Image.open(SAMPLE_IMAGE))
                true_label = 3
                model_input, preprocessed_28 = preprocess_external_image(
                    SAMPLE_IMAGE,
                    add_channel_dim=expects_channel,
                )
            else:
                st.warning("Sample image `data/sample_images/3-digit.PNG` not found.")
        else:
            x_test, y_test = load_test_samples()
            if "rand_idx" not in st.session_state:
                st.session_state.rand_idx = 0
            if st.button("🎲 Pick Another Test Digit"):
                st.session_state.rand_idx = int(np.random.randint(0, len(x_test)))
            idx = st.session_state.rand_idx
            preprocessed_28 = x_test[idx]
            input_img = (preprocessed_28 * 255).astype(np.uint8)
            true_label = int(y_test[idx])
            model_input = (
                preprocessed_28.reshape(1, 28, 28, 1)
                if expects_channel
                else preprocessed_28.reshape(1, 28, 28)
            )

        if model_input is not None:
            probs = model.predict(model_input, verbose=0)[0]
            pred_digit = int(np.argmax(probs))
            confidence = float(probs[pred_digit]) * 100

            col1, col2, col3 = st.columns([1, 1, 1.8])
            with col1:
                st.subheader("Original Input")
                st.image(input_img, clamp=True, use_container_width=True)
            with col2:
                st.subheader("28×28 Model Input")
                st.image(preprocessed_28, clamp=True, use_container_width=True)
            with col3:
                st.subheader("Prediction Result")
                st.metric("Predicted Digit", str(pred_digit), delta=f"{confidence:.2f}% confidence")
                if true_label is not None:
                    status = "Correct ✅" if pred_digit == true_label else f"Incorrect (True: {true_label}) ❌"
                    st.write(f"**Ground Truth:** {true_label} — {status}")
                prob_df = pd.DataFrame({"Digit": [str(i) for i in range(10)], "Probability (%)": probs * 100})
                st.bar_chart(prob_df.set_index("Digit"))

    with tab_analytics:
        st.subheader("Evaluation Graphs & Comparison")
        chart_pairs = [
            ("model_comparison.png", "MLP vs CNN Comparison"),
            ("confusion_matrix.png", "Confusion Matrix (Best Model)"),
            ("training_curves_cnn.png", "CNN Training & Validation Curves"),
            ("training_curves_mlp.png", "MLP Training & Validation Curves"),
            ("class_distribution.png", "MNIST Class Distribution"),
            ("misclassified_samples.png", "Sample Misclassified Digits"),
        ]
        cols = st.columns(2)
        for i, (filename, caption) in enumerate(chart_pairs):
            path = OUTPUTS_DIR / filename
            if path.exists():
                with cols[i % 2]:
                    st.image(str(path), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
