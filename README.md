# Handwritten Digit Recognition Using Neural Networks (MNIST)

A complete, production-clean machine learning project that classifies handwritten digits (**0–9**) using **TensorFlow/Keras** on the MNIST dataset (`60,000` training images, `10,000` testing images, `28×28` grayscale).

Includes both a **Multi-Layer Perceptron (MLP)** and a **Convolutional Neural Network (CNN)** with softmax outputs, full evaluation metrics, visual screenshots, an interactive **Streamlit** app, refactored **Jupyter Notebook**, documentation (**Abstract, Synopsis, Project Report**), and a **PowerPoint Presentation**.

## Project Structure

```text
Project-1-/
├── data/
│   └── sample_images/
│       └── 3-digit.PNG
├── models/
│   ├── mnist_mlp.keras
│   ├── mnist_cnn.keras
│   └── mnist_model.keras        # Best model (CNN)
├── notebooks/
│   └── MNIST_Digit_Classification.ipynb
├── outputs/                     # Saved graphs, metrics & prediction screenshots
├── src/
│   ├── preprocess.py            # Dataset loading & custom image preprocessing
│   ├── train.py                 # Train, compare & evaluate MLP and CNN
│   └── predict.py               # CLI single-image inference
├── docs/
│   ├── Abstract.docx
│   ├── Synopsis.docx
│   ├── Project_Report.docx
│   └── MNIST_Presentation.pptx
├── archive/                     # Original uploaded files (kept intact)
├── app.py                       # Interactive Streamlit web application
├── requirements.txt
└── README.md
```

## Quick Start

1. **Create & activate a Python 3.12 virtual environment**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Train models & generate all evaluation artifacts**
   ```powershell
   python src/train.py
   ```

3. **Predict a single digit image via CLI**
   ```powershell
   python src/predict.py data/sample_images/3-digit.PNG
   ```

4. **Launch the interactive Streamlit app**
   ```powershell
   streamlit run app.py
   ```

5. **Run the Jupyter Notebook**
   Open `notebooks/MNIST_Digit_Classification.ipynb` in VS Code, JupyterLab, or Google Colab.

## Key Improvements Over Original Notebook
- Switched output layer from `sigmoid` to **`softmax`** so class probabilities sum to `1.0`.
- Added `validation_split=0.1`, `EarlyStopping`, and **training vs. validation accuracy/loss curves**.
- Added **`pandas`** class-distribution EDA and **`scikit-learn`** `classification_report`.
- Fixed OpenCV color conversion (`COLOR_BGR2GRAY`) and implemented MNIST-style bounding-box centering + auto-inversion for light-background images.
- Removed Colab-only dependencies (`cv2_imshow`, `drive.mount`) for local VS Code/Jupyter compatibility.
- Added a **CNN** model alongside the improved **MLP**, achieving ~99%+ test accuracy.
